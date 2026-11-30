"""Matplotlib figures for the spikecd dashboard."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .efficiency import energy_nj  # noqa: E402
from .population import POPULATION_NEURONS, SpikingPopulationDetector  # noqa: E402

INK = "#1f2937"
ACCENT = "#2563eb"
MUTED = "#9ca3af"
WARN = "#dc2626"
NEURON_COLORS = ("#2563eb", "#7c3aed", "#059669", "#d97706")

__all__ = ["plot_spike_raster", "plot_rate_change", "plot_energy", "plot_attack", "cnn_energy_nj",
           "neuron_changes"]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)
    ax.title.set_color(INK)


def plot_spike_raster(det: SpikingPopulationDetector, Z: np.ndarray, tau: int, channel: int,
                      name: str = "", true_tau: int | None = None):
    """Signal of one channel and the spikes of its four neurons around the boundary."""
    w = det.window
    a, b = max(0, tau - 2 * w), min(len(Z), tau + 2 * w)
    spikes = det.spike_trains(Z, a, b)[:, :, channel]  # (time, 4)
    t = np.arange(a, b)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    ax0.plot(t, Z[a:b, channel], color=INK, lw=1)
    ax0.set_title(f"{name or f'channel {channel}'}: standardised signal", fontsize=9, loc="left")
    for k, color in enumerate(NEURON_COLORS):
        st = t[spikes[:, k] > 0.5]
        ax1.vlines(st, k + 0.6, k + 1.4, color=color, lw=1)
    ax1.set_yticks(range(1, 5), [f"{n} neuron" for n in POPULATION_NEURONS])
    ax1.set_ylim(0.4, 4.6)
    ax1.set_title("spikes (each tick = one spike)", fontsize=9, loc="left")
    for ax in (ax0, ax1):
        ax.axvline(tau, color=INK, ls="--", lw=0.8)
        ax.axvspan(tau - w, tau, color=MUTED, alpha=0.12)
        ax.axvspan(tau, tau + w, color=ACCENT, alpha=0.08)
        if true_tau is not None and a <= true_tau < b:
            ax.axvline(true_tau, color=WARN, ls=":", lw=1.2)
        _style(ax)
    ax1.set_xlabel("time (dashed = detected boundary, dotted red = true change; shaded = compared windows)",
                   fontsize=8)
    fig.tight_layout()
    return fig


def neuron_changes(det: SpikingPopulationDetector, Z: np.ndarray, tau: int) -> np.ndarray:
    """Calibrated change of every neuron's rate between the windows left and right of ``tau``: (4, D)."""
    w = det.window
    r = det.firing_rates(Z)  # (n_windows, 4, D); window i covers Z[i:i+w]
    left, right = r[tau - w], r[tau]
    sigma = det.sigma_.reshape(4, -1)
    return (right - left) / sigma


def plot_rate_change(det: SpikingPopulationDetector, Z: np.ndarray, tau: int, names, true_channels=None):
    """Heat map: how much each neuron's firing rate changed across the boundary (in noise units)."""
    c = neuron_changes(det, Z, tau)
    lim = max(np.abs(c).max(), 1e-9)
    D = c.shape[1]
    fig, ax = plt.subplots(figsize=(9, 2.3))
    im = ax.imshow(c, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_yticks(range(4), [f"{n}" for n in POPULATION_NEURONS])
    ax.set_xticks(range(D), names, rotation=90, fontsize=6)
    _style(ax)
    truth = set(int(j) for j in (true_channels if true_channels is not None else []))
    for lbl, j in zip(ax.get_xticklabels(), range(D), strict=True):
        if j in truth:
            lbl.set_color(WARN)
            lbl.set_fontweight("bold")
    ax.set_title("Rate change after vs before the boundary, in units of normal variability "
                 "(red labels = truly changed channels)", fontsize=9, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.tight_layout()
    return fig


def cnn_energy_nj(n_channels: int, window: int, hidden: int = 64, embed_dim: int = 32) -> float:
    """Estimated energy per window of xcd's CNN encoder at its default size."""
    D, H, E, w = n_channels, hidden, embed_dim, window
    return energy_nj(w * D * H * 5 + w * H * H * 5 + H * E, w * H)


def plot_energy(values: dict):
    """Horizontal bars of estimated energy per window (log scale)."""
    names = list(values)
    v = np.array([values[k] for k in names])
    fig, ax = plt.subplots(figsize=(9, 0.6 + 0.5 * len(names)))
    ax.barh(names, v, color=[ACCENT if "spiking" in n.lower() else MUTED for n in names])
    ax.set_xscale("log")
    for i, x in enumerate(v):
        ax.text(x * 1.1, i, f"{x:,.1f} nJ", va="center", fontsize=8, color=INK)
    ax.set_xlim(right=v.max() * 8)
    ax.invert_yaxis()
    ax.set_xlabel("estimated energy per window (nJ, log scale; 45 nm, Horowitz 2014)", fontsize=8)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_attack(det, Z: np.ndarray, delta: np.ndarray, tau: int, channel: int, name: str = "",
                true_tau: int | None = None):
    """Change profile before/after the perturbation, and the attacked channel."""
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
    ax0.plot(det.smoothed_profile(Z), color=ACCENT, lw=1.5, label="clean")
    ax0.plot(det.smoothed_profile(Z + delta), color=WARN, lw=1.2, label="attacked")
    ax0.set_title("Change profile: the peak is what the attacker tries to flatten", fontsize=9, loc="left")
    ax0.legend(fontsize=7, frameon=False)
    w = det.window
    a, b = max(0, tau - 2 * w), min(len(Z), tau + 2 * w)
    t = np.arange(a, b)
    ax1.plot(t, Z[a:b, channel], color=INK, lw=1, label="clean")
    ax1.plot(t, (Z + delta)[a:b, channel], color=WARN, lw=0.8, alpha=0.8, label="attacked")
    ax1.set_title(f"{name or f'channel {channel}'}: clean vs attacked", fontsize=9, loc="left")
    ax1.legend(fontsize=7, frameon=False)
    for ax in (ax0, ax1):
        ax.axvline(tau, color=INK, ls="--", lw=0.8)
        if true_tau is not None:
            ax.axvline(true_tau, color=WARN, ls=":", lw=1)
        _style(ax)
    ax1.set_xlabel("time", fontsize=8)
    fig.tight_layout()
    return fig
