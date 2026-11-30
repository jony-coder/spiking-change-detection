"""Optional spiking backend: a leaky integrate-and-fire (LIF) window encoder.

:class:`SpikingDetector` swaps the CNN of
:class:`~xcd.torch_detector.ContrastiveDetector` for a two-layer spiking
neural network (SNN) and keeps everything else: the same self-supervised
InfoNCE training per recording, the same change profile (cosine distance
between the embeddings of the windows left and right of a boundary) and the
same detector interface (:class:`xcd.detector.BaseDetector`).  Every xcd tool
that takes a detector (attribution, faithfulness tests, diagnostics,
``explain_change(detector=...)``) therefore works with it unchanged.

Encoder, for a window of ``w`` samples (one sample = one simulation step):

* **Input currents**: the standardised sample ``z_t`` and its first difference
  ``z_t - z_(t-1)``.  The delta channel is non-zero only when a signal moves,
  which suits change detection.
* **LIF layer 1**: ``v <- beta * v + W1 u_t``; a neuron spikes when ``v``
  crosses ``threshold`` and is reset by subtracting the threshold.
* **LIF layer 2**: driven only by layer-1 spikes, so it is event-driven: each
  spike adds one row of weights (an accumulate, no multiply).
* **Readout**: a linear map of the layer-2 firing rates over the window.

Spikes are a step function, so training uses a surrogate gradient in the
backward pass (the fast-sigmoid derivative ``1 / (1 + slope * |v|)^2``, as in
snnTorch and SuperSpike, Zenke & Ganguli 2018).  A small penalty keeps the mean
firing rate near ``target_rate`` so that layers neither fall silent nor
saturate.

Consequence for explanations: :meth:`grad` returns the surrogate gradient.
The true gradient of the score is zero almost everywhere (the score is
piecewise constant in the input), so Integrated Gradients completeness does not
hold exactly.  The benchmark reports the gap and compares IG with Occlusion,
which needs forward passes only.

No snnTorch dependency: the LIF dynamics and the surrogate are a few lines of
plain PyTorch.
"""

from __future__ import annotations

import numpy as np
from xcd.detector import _as_2d
from xcd.torch_detector import ContrastiveDetector, _torch

from .efficiency import energy_nj, n_parameters

__all__ = ["SpikingDetector"]

_SPIKE_FNS: dict = {}


def _spike_fn(slope: float):
    """Heaviside spike with a fast-sigmoid surrogate gradient (cached per slope)."""
    if slope not in _SPIKE_FNS:
        torch = _torch()

        class _Spike(torch.autograd.Function):
            @staticmethod
            def forward(ctx, v):
                ctx.save_for_backward(v)
                return (v > 0).to(v.dtype)

            @staticmethod
            def backward(ctx, g):
                (v,) = ctx.saved_tensors
                return g / (slope * v.abs() + 1.0) ** 2

        _SPIKE_FNS[slope] = _Spike.apply
    return _SPIKE_FNS[slope]


def _make_encoder(D: int, hidden: int, embed_dim: int, beta: float, threshold: float, slope: float):
    torch = _torch()
    nn = torch.nn
    spike = _spike_fn(slope)

    class LIFEncoder(nn.Module):
        """(batch, D, w) windows -> (batch, embed_dim) embeddings."""

        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(2 * D, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.readout = nn.Linear(hidden, embed_dim)
            self.rates = None  # (layer 1, layer 2) firing rates of the last call, (batch, hidden) each

        def forward(self, W):
            x = W.transpose(1, 2)  # (batch, w, D)
            dx = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
            cur1 = self.fc1(torch.cat([x, dx], dim=2))  # (batch, w, hidden)
            steps = cur1.shape[1]
            v1 = torch.zeros_like(cur1[:, 0])
            v2 = torch.zeros_like(v1)
            n1 = torch.zeros_like(v1)
            n2 = torch.zeros_like(v1)
            for t in range(steps):
                v1 = beta * v1 + cur1[:, t]
                s1 = spike(v1 - threshold)
                v1 = v1 - s1.detach() * threshold
                v2 = beta * v2 + self.fc2(s1)
                s2 = spike(v2 - threshold)
                v2 = v2 - s2.detach() * threshold
                n1 = n1 + s1
                n2 = n2 + s2
            r1, r2 = n1 / steps, n2 / steps
            self.rates = (r1, r2)
            return self.readout(r2)

    return LIFEncoder()


class SpikingDetector(ContrastiveDetector):
    """Change detector with a spiking (LIF) window encoder, trained with InfoNCE."""

    def __init__(
        self,
        window: int = 50,
        smoothing: int = 11,
        embed_dim: int = 32,
        hidden: int = 64,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 2e-3,
        temperature: float = 0.1,
        max_shift: int | None = None,
        noise: float = 0.05,
        beta: float = 0.9,
        threshold: float = 1.0,
        surrogate_slope: float = 25.0,
        target_rate: float = 0.1,
        rate_weight: float = 5.0,
        seed: int = 0,
    ):
        super().__init__(window=window, smoothing=smoothing, embed_dim=embed_dim, hidden=hidden,
                         epochs=epochs, batch_size=batch_size, lr=lr, temperature=temperature,
                         max_shift=max_shift, noise=noise, seed=seed)
        if not 0.0 < beta < 1.0:
            raise ValueError("beta (membrane decay) must be in (0, 1)")
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self.beta = float(beta)
        self.threshold = float(threshold)
        self.surrogate_slope = float(surrogate_slope)
        self.target_rate = float(target_rate)
        self.rate_weight = float(rate_weight)

    def _build(self, D: int):
        return _make_encoder(D, self.hidden, self.embed_dim, self.beta, self.threshold, self.surrogate_slope)

    def _rate_penalty(self, model):
        if self.rate_weight <= 0 or model.rates is None:
            return 0.0
        r1, r2 = model.rates
        return self.rate_weight * ((r1.mean() - self.target_rate) ** 2 + (r2.mean() - self.target_rate) ** 2)

    def _fit_model(self, Z: np.ndarray) -> None:
        """InfoNCE training as in xcd's ContrastiveDetector, plus the firing-rate penalty."""
        torch = _torch()
        F = torch.nn.functional
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        T, D = Z.shape
        w = self.window
        model = self._build(D)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        windows = torch.tensor(Z, dtype=torch.float32).unfold(0, w, 1)  # (T-w+1, D, w)
        n = windows.shape[0]
        model.train()
        self.loss_history_ = []
        for _ in range(self.epochs):
            order = rng.permutation(n)
            epoch_loss = 0.0
            for i in range(0, n, self.batch_size):
                a_idx = order[i: i + self.batch_size]
                if len(a_idx) < 2:
                    continue
                shift = rng.integers(-self.max_shift, self.max_shift + 1, size=len(a_idx))
                p_idx = np.clip(a_idx + shift, 0, n - 1)
                xa = windows[torch.as_tensor(a_idx, dtype=torch.long)]
                xp = windows[torch.as_tensor(p_idx, dtype=torch.long)]
                xa = xa + self.noise * torch.randn_like(xa)
                xp = xp + self.noise * torch.randn_like(xp)
                za = F.normalize(model(xa), dim=1)
                zp = F.normalize(model(xp), dim=1)
                logits = za @ zp.T / self.temperature
                target = torch.arange(len(a_idx))
                loss = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
                loss = loss + self._rate_penalty(model)
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * len(a_idx)
            self.loss_history_.append(epoch_loss / n)
        # float64 + eval mode for exact, deterministic scoring and surrogate gradients
        self.model_ = model.double().eval()
        for p in self.model_.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------ efficiency
    def firing_rates(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-window, per-neuron firing rates of both layers over all windows of ``Z``."""
        torch = _torch()
        Z = _as_2d(Z)
        with torch.no_grad():
            W = torch.tensor(Z, dtype=torch.float64).unfold(0, self.window, 1)
            self.model_(W)
            r1, r2 = self.model_.rates
        return r1.numpy(), r2.numpy()

    def operation_counts(self, Z: np.ndarray | None = None) -> dict:
        """Average operations to embed one window of ``Z`` (spike counts are data-dependent).

        * MACs: the input projection (real-valued currents, every step), one
          membrane update per neuron and step in each layer, and the readout.
        * ACs: one weight row per layer-1 spike into layer 2, the layer-2 bias
          every step, and counting layer-2 spikes for the rate.
        ``mac_if_dense`` is the same network with layer 2 computed densely, which
        separates the saving from sparsity from the saving from a smaller model.
        """
        if Z is None:
            raise ValueError("the spiking encoder's cost depends on the data: pass Z")
        r1, r2 = self.firing_rates(Z)
        D, H, E, w = self.n_channels_, self.hidden, self.embed_dim, self.window
        spikes1 = float(r1.sum(axis=1).mean()) * w  # layer-1 spikes per window
        spikes2 = float(r2.sum(axis=1).mean()) * w
        mac = float(w * 2 * D * H + 2 * H * w + H * E)
        ac = spikes1 * H + w * H + spikes2
        mac_dense = mac + w * H * H
        return {
            "mac": mac,
            "ac": ac,
            "energy_nj": energy_nj(mac, ac),
            "energy_nj_if_dense": energy_nj(mac_dense, w * H + spikes2),
            "mac_if_dense": mac_dense,
            "params": n_parameters(self),
            "spike_rate_l1": float(r1.mean()),
            "spike_rate_l2": float(r2.mean()),
            "silent_neurons_l2": float(np.mean(r2.mean(axis=0) == 0)),
        }
