"""Adversarial robustness of change detection and of its explanations.

Threat model (evasion): an attacker adds a small perturbation ``delta`` to the
standardised recording, with ``|delta| <= eps`` for every sample and channel
(L-infinity budget, in units of each channel's standard deviation), only on the
samples that influence the score at the boundary, and wants the detector to
miss a real change.  The detector and its standardisation are fixed.

Three attacks with the same budget:

* :func:`pgd_evasion` - white-box projected gradient descent on ``det.grad``.
  For the spiking detector this is the *surrogate* gradient.
* :func:`spsa_evasion` - gradient-free (SPSA, Spall 1992): estimates the
  gradient from score differences only.  This matters for an honest
  comparison: a network with step-function spikes can look robust to gradient
  attacks simply because its gradients carry little information (gradient
  masking; Athalye, Carlini & Wagner, 2018).
* :func:`random_perturbation` - random signs at the full budget, the control.

:func:`attack_outcome` reports whether the change is still detected, and
:func:`topk_overlap` measures how much an explanation's top-k channels move.
"""

from __future__ import annotations

import numpy as np
from xcd.detector import BaseDetector

__all__ = [
    "ATTACKS",
    "span_mask",
    "pgd_evasion",
    "spsa_evasion",
    "random_perturbation",
    "run_attack",
    "attack_outcome",
    "topk_overlap",
]

ATTACKS = ("random", "pgd", "spsa")


def span_mask(det: BaseDetector, Z: np.ndarray, tau: int) -> np.ndarray:
    """1 on the samples that can influence ``det.score(Z, tau)``, else 0."""
    a, b = det.receptive_span(tau, len(Z))
    m = np.zeros_like(Z, dtype=float)
    m[max(a, 0): min(b, len(Z))] = 1.0
    return m


def _step(eps: float, steps: int, step_size: float | None) -> float:
    if eps <= 0:
        raise ValueError("eps must be positive")
    return step_size if step_size is not None else 2.5 * eps / steps


def pgd_evasion(det: BaseDetector, Z: np.ndarray, tau: int, eps: float, steps: int = 20,
                step_size: float | None = None) -> np.ndarray:
    """Signed-gradient PGD that lowers the score at ``tau``; returns the best ``delta`` found."""
    m = span_mask(det, Z, tau)
    alpha = _step(eps, steps, step_size)
    delta = np.zeros_like(Z, dtype=float)
    best, best_s = delta.copy(), det.score(Z, tau)
    for _ in range(steps):
        g = det.grad(Z + delta, tau)
        delta = np.clip(delta - alpha * np.sign(g) * m, -eps, eps)
        s = det.score(Z + delta, tau)
        if s < best_s:
            best, best_s = delta.copy(), s
    return best


def spsa_evasion(det: BaseDetector, Z: np.ndarray, tau: int, eps: float, steps: int = 20,
                 n_samples: int = 16, c: float | None = None, step_size: float | None = None,
                 seed: int = 0) -> np.ndarray:
    """Gradient-free attack: SPSA gradient estimate from ``det.score`` only.

    ``c`` is the probe size (default ``eps``); it must be large enough to change
    the output of a network with discrete spikes.
    """
    rng = np.random.default_rng(seed)
    m = span_mask(det, Z, tau)
    alpha = _step(eps, steps, step_size)
    c = eps if c is None else float(c)
    delta = np.zeros_like(Z, dtype=float)
    best, best_s = delta.copy(), det.score(Z, tau)
    for _ in range(steps):
        g = np.zeros_like(Z, dtype=float)
        for _ in range(n_samples):
            u = rng.choice([-1.0, 1.0], size=Z.shape) * m
            diff = det.score(Z + delta + c * u, tau) - det.score(Z + delta - c * u, tau)
            g += diff / (2 * c) * u
        delta = np.clip(delta - alpha * np.sign(g) * m, -eps, eps)
        s = det.score(Z + delta, tau)
        if s < best_s:
            best, best_s = delta.copy(), s
    return best


def random_perturbation(det: BaseDetector, Z: np.ndarray, tau: int, eps: float, seed: int = 0) -> np.ndarray:
    """Random +/- eps on the influencing samples (same budget as the attacks)."""
    rng = np.random.default_rng(seed)
    return rng.choice([-eps, eps], size=Z.shape) * span_mask(det, Z, tau)


def run_attack(kind: str, det: BaseDetector, Z: np.ndarray, tau: int, eps: float, seed: int = 0,
               **kwargs) -> np.ndarray:
    """Dispatch by name: ``random``, ``pgd`` or ``spsa``."""
    if kind == "random":
        return random_perturbation(det, Z, tau, eps, seed=seed)
    if kind == "pgd":
        return pgd_evasion(det, Z, tau, eps, **kwargs)
    if kind == "spsa":
        return spsa_evasion(det, Z, tau, eps, seed=seed, **kwargs)
    raise ValueError(f"unknown attack {kind!r}; choose from {ATTACKS}")


def attack_outcome(det: BaseDetector, Z: np.ndarray, delta: np.ndarray, tau: int, true_tau: int,
                   tol: int) -> dict:
    """Effect of ``delta`` on the score at ``tau`` and on detection of the true change."""
    s0 = det.score(Z, tau)
    s1 = det.score(Z + delta, tau)
    tau_after = det.select_boundary(Z + delta)
    return {
        "score_clean": s0,
        "score_attacked": s1,
        "relative_score_drop": float((s0 - s1) / abs(s0)) if abs(s0) > 1e-12 else float("nan"),
        "tau_after": tau_after,
        "detected_after": bool(abs(tau_after - true_tau) <= tol),
        "linf": float(np.abs(delta).max()),
    }


def topk_overlap(ranking_a, ranking_b, k: int) -> float:
    """Share of the top-k channels that two rankings have in common."""
    if k <= 0:
        return float("nan")
    return len(set(int(c) for c in ranking_a[:k]) & set(int(c) for c in ranking_b[:k])) / k
