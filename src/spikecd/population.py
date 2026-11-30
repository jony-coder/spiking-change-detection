"""Training-free spiking population detector: per-channel LIF neurons + calibrated scoring.

Each channel drives its own small population of leaky integrate-and-fire (LIF)
neurons, with no mixing across channels and no learned weights:

====  =============================  fires when the channel ...
 x+   ``gain * max(z_t, 0)``          is above its usual level
 x-   ``gain * max(-z_t, 0)``         is below its usual level
 dx+  ``gain * max(z_t - z_t-1, 0)``  rises quickly
 dx-  ``gain * max(z_t-1 - z_t, 0)``  falls quickly
====  =============================  ==================================

The ON/OFF split follows event (neuromorphic) sensors.  A window is embedded
as the firing rates of its ``4 x D`` neurons, and the change score is the one
of :class:`xcd.detector.WindowStatDetector`: each rate is divided by its
natural window-to-window variability (robust MAD, estimated per recording)
and the per-feature squared differences are combined with a smooth maximum,
so a change in a few channels is not averaged away.

Why this design: on the xcd synthetic benchmark, encoders trained per
recording with a self-supervised contrastive objective (CNN or spiking) found
only 15-20% of changes, and a randomly connected spiking reservoir 43%;
keeping channels separate and calibrating each feature is what made a spiking
encoder competitive with hand-designed window statistics.

Gradients.  Spikes are a step function, so the score is piecewise constant in
the input and its true gradient is zero almost everywhere.  :meth:`grad` uses
backpropagation through time with a fast-sigmoid surrogate (as in SuperSpike
and snnTorch), with the reset detached.  ``spike_mode="soft"`` replaces the
step by a sigmoid and keeps the reset in the graph, which makes the score
smooth and the gradient exact; the tests use it to verify the backward pass
against finite differences.

Everything is NumPy: no PyTorch needed.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from xcd.detector import WindowStatDetector, _as_2d

from .efficiency import energy_nj

__all__ = ["SpikingPopulationDetector", "POPULATION_NEURONS"]

POPULATION_NEURONS = ("x+", "x-", "dx+", "dx-")


class SpikingPopulationDetector(WindowStatDetector):
    """Change detector whose window features are firing rates of per-channel LIF populations."""

    def __init__(
        self,
        window: int = 50,
        smoothing: int = 11,
        gain: float = 0.5,
        decay: float = 0.9,
        threshold: float = 1.0,
        surrogate_slope: float = 5.0,
        spike_mode: str = "hard",
        aggregation: str = "lse",
        beta: float = 0.5,
        sigma_floor: float = 0.5,
        seed: int = 0,
    ):
        super().__init__(window=window, smoothing=smoothing, aggregation=aggregation, beta=beta,
                         whiten=False, sigma_pooling=0.0, seed=seed)
        if spike_mode not in ("hard", "soft"):
            raise ValueError("spike_mode must be 'hard' or 'soft'")
        if not 0.0 < decay < 1.0:
            raise ValueError("decay must be in (0, 1)")
        if gain <= 0 or threshold <= 0:
            raise ValueError("gain and threshold must be positive")
        self.gain = float(gain)
        self.decay = float(decay)
        self.threshold = float(threshold)
        self.surrogate_slope = float(surrogate_slope)
        self.spike_mode = spike_mode
        self.sigma_floor = float(sigma_floor)

    # ------------------------------------------------------------ neurons
    def _spike(self, v):
        """Spike output and d(spike)/dv (surrogate in hard mode, exact in soft mode)."""
        u = v - self.threshold
        k = self.surrogate_slope
        if self.spike_mode == "hard":
            return (u > 0).astype(float), 1.0 / (1.0 + k * np.abs(u)) ** 2
        s = 1.0 / (1.0 + np.exp(-k * u))
        return s, k * s * (1.0 - s)

    def _inputs(self, W: np.ndarray):
        dx = np.concatenate([np.zeros_like(W[:, :1]), np.diff(W, axis=1)], axis=1)
        u = np.stack([np.maximum(W, 0), np.maximum(-W, 0), np.maximum(dx, 0), np.maximum(-dx, 0)], axis=2)
        return u, dx  # u: (n, w, 4, D)

    def _simulate(self, W: np.ndarray, keep: bool):
        u, dx = self._inputs(W)
        n, w = u.shape[:2]
        cur = self.gain * u
        v = np.zeros((n,) + u.shape[2:])
        count = np.zeros_like(v)
        V = np.empty_like(cur) if keep else None
        dS = np.empty_like(cur) if keep else None
        for t in range(w):
            v = self.decay * v + cur[:, t]
            s, ds = self._spike(v)
            if keep:
                V[:, t] = v
                dS[:, t] = ds
            v = v - self.threshold * s
            count += s
        rates = count / w  # (n, 4, D)
        return rates, (dx, dS)

    def _phi(self, W):
        rates, cache = self._simulate(W, keep=True)
        n = rates.shape[0]
        return rates.reshape(n, -1), cache, None

    def _embed_backward(self, W, cache, _unused, g_e):
        """Backprop through time from d(score)/d(embedding) to d(score)/d(window)."""
        dx, dS = cache
        n, w, _, D = dS.shape
        g_rates = (g_e @ self.P_.T).reshape(n, 4, D)
        g_count = g_rates / w  # every step's spike adds 1/w to the rate
        detach_reset = self.spike_mode == "hard"
        g_I = np.empty_like(dS)
        g_vnext = np.zeros((n, 4, D))  # gradient w.r.t. the membrane before the next step's input
        for t in range(w - 1, -1, -1):
            g_vpost = self.decay * g_vnext
            g_s = g_count if detach_reset else g_count - self.threshold * g_vpost
            g_v = g_vpost + g_s * dS[:, t]
            g_I[:, t] = g_v
            g_vnext = g_v
        g_u = self.gain * g_I
        g_x = g_u[:, :, 0] * (W > 0) - g_u[:, :, 1] * (W < 0)
        g_dx = g_u[:, :, 2] * (dx > 0) - g_u[:, :, 3] * (dx < 0)
        g_x[:, 1:] += g_dx[:, 1:]
        g_x[:, :-1] -= g_dx[:, 1:]
        return g_x

    def _noise_scale(self, Z: np.ndarray):
        """MAD of window-to-window rate differences, floored at a share of their spread.

        Firing rates are discrete (multiples of 1/window), so the MAD of a rarely
        changing rate can be zero; the floor keeps such features from dominating.
        """
        w = self.window
        W = sliding_window_view(Z, w, axis=0).transpose(0, 2, 1)
        phi, _, _ = self._phi(W)
        diff = phi[w:] - phi[:-w]
        med = np.median(diff, axis=0)
        mad = 1.4826 * np.median(np.abs(diff - med), axis=0)
        sigma = np.maximum(mad, self.sigma_floor * diff.std(axis=0) + 1e-3)
        return sigma, diff, med

    # ---------------------------------------------------------- inspection
    def firing_rates(self, Z: np.ndarray) -> np.ndarray:
        """Rates of every window of ``Z``: shape (n_windows, 4, D), neurons in ``POPULATION_NEURONS`` order."""
        W = sliding_window_view(_as_2d(Z), self.window, axis=0).transpose(0, 2, 1)
        rates, _ = self._simulate(W, keep=False)
        return rates

    def spike_trains(self, Z: np.ndarray, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Spikes of every neuron when the population runs continuously over ``Z[start:stop]``.

        For visualisation: shape (time, 4, D), 0/1.  (Detection uses rates per window,
        with the membranes reset at the start of each window.)
        """
        Z = _as_2d(Z)[start:stop]
        u, _ = self._inputs(Z[None])
        cur = self.gain * u[0]
        v = np.zeros(cur.shape[1:])
        out = np.zeros_like(cur)
        for t in range(len(cur)):
            v = self.decay * v + cur[t]
            s, _ = self._spike(v)
            out[t] = s
            v = v - self.threshold * s
        return out

    def operation_counts(self, Z: np.ndarray | None = None) -> dict:
        """Average operations to embed one window of ``Z``.

        The input gain is folded into the threshold, so each neuron costs one
        multiply-accumulate per step (membrane decay plus input).  ACs: the
        per-channel difference, and one add per spike for the rate counter.
        The calibrated score is shared with window-stat and not counted.
        """
        if Z is None:
            raise ValueError("spike counts depend on the data: pass Z")
        r = self.firing_rates(Z)
        D, w = r.shape[2], self.window
        spikes = float(r.sum(axis=(1, 2)).mean()) * w
        mac = float(4 * D * w)
        ac = float(D * w) + spikes
        return {"mac": mac, "ac": ac, "energy_nj": energy_nj(mac, ac), "params": 0,
                "spike_rate_l1": float(r.mean()), "silent_neurons_l1": float(np.mean(r.mean(axis=0) == 0))}
