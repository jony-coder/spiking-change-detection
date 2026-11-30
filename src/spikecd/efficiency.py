"""Operation counts and an energy estimate per window, for the learned encoders.

Energy uses the standard per-operation costs for 32-bit floating point in a
45 nm process (Horowitz, "Computing's energy problem", ISSCC 2014): a
multiply-accumulate (MAC) costs about 4.6 pJ (3.7 pJ multiply + 0.9 pJ add)
and an accumulate (AC, an add without a multiply) about 0.9 pJ.  Spike-driven
layers need only ACs: a binary spike selects a row of weights to add.

This is the usual first-order estimate in the SNN literature.  It ignores
memory access, which often dominates on real hardware, and it only pays off on
hardware that skips silent neurons (neuromorphic chips); on a CPU or GPU the
spiking encoder is not faster.  Report it as an estimate, not a measurement.
"""

from __future__ import annotations

__all__ = ["ENERGY_PJ", "energy_nj", "n_parameters", "cnn_operation_counts", "window_stat_operation_counts",
           "operation_counts"]

ENERGY_PJ = {"mac": 4.6, "ac": 0.9}


def energy_nj(mac: float, ac: float) -> float:
    """Estimated energy in nanojoules for ``mac`` MACs and ``ac`` ACs."""
    return (mac * ENERGY_PJ["mac"] + ac * ENERGY_PJ["ac"]) / 1000.0


def n_parameters(det) -> int:
    """Trainable parameters of a fitted learned detector."""
    return int(sum(p.numel() for p in det.model_.parameters()))


def cnn_operation_counts(det) -> dict:
    """Operations to embed one window with xcd's ``ContrastiveDetector`` CNN (data-independent).

    The two convolutions (kernel 5, same padding) and the linear head are MACs;
    average pooling is counted as ACs; GELU activations are not counted.
    """
    D, H, E, w = det.n_channels_, det.hidden, det.embed_dim, det.window
    mac = float(w * D * H * 5 + w * H * H * 5 + H * E)
    ac = float(w * H)
    return {"mac": mac, "ac": ac, "energy_nj": energy_nj(mac, ac), "params": n_parameters(det)}


def window_stat_operation_counts(det) -> dict:
    """Approximate operations for xcd's window statistics (mean, variance, roughness per channel).

    Per channel and window: the mean and the deviations are adds, squaring and
    summing deviations and first differences are MACs.  Logs are not counted.
    """
    D, w = det.n_channels_, det.window
    mac = float(2 * w * D)
    ac = float(3 * w * D)
    return {"mac": mac, "ac": ac, "energy_nj": energy_nj(mac, ac), "params": 0}


def operation_counts(det, Z=None) -> dict:
    """Per-window operation counts for a fitted detector (``{}`` if unknown)."""
    if hasattr(det, "firing_rates"):  # both spiking detectors: spike counts depend on Z
        return det.operation_counts(Z)
    name = type(det).__name__
    if name == "ContrastiveDetector":
        return cnn_operation_counts(det)
    if name == "WindowStatDetector":
        return window_stat_operation_counts(det)
    return {}
