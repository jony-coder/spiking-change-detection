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

__all__ = ["ENERGY_PJ", "energy_nj", "n_parameters", "cnn_operation_counts", "operation_counts"]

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


def operation_counts(det, Z=None) -> dict:
    """Per-window operation counts for a fitted learned detector; ``{}`` for others."""
    if hasattr(det, "firing_rates"):  # SpikingDetector
        return det.operation_counts(Z)
    if type(det).__name__ == "ContrastiveDetector":
        return cnn_operation_counts(det)
    return {}
