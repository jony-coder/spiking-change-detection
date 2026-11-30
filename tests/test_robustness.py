"""Tests for the adversarial robustness module (window-statistics detector, no PyTorch)."""

import numpy as np
import pytest
from xcd import make_detector, make_synthetic_case

from spikecd.robustness import (
    ATTACKS,
    attack_outcome,
    pgd_evasion,
    random_perturbation,
    run_attack,
    span_mask,
    spsa_evasion,
    topk_overlap,
)


@pytest.fixture(scope="module")
def setup():
    case = make_synthetic_case(change_type="variance", seed=1)
    det = make_detector("window_stat").fit(case.X)
    Z = det.standardize(case.X)
    return case, det, Z, det.select_boundary(Z)


@pytest.mark.parametrize("kind", ATTACKS)
def test_attacks_respect_budget_and_span(setup, kind):
    _, det, Z, tau = setup
    eps = 0.25
    delta = run_attack(kind, det, Z, tau, eps, steps=5) if kind != "random" else run_attack(kind, det, Z, tau, eps)
    assert np.abs(delta).max() <= eps + 1e-12
    outside = span_mask(det, Z, tau) == 0
    assert np.all(delta[outside] == 0)


def test_span_mask_covers_receptive_span(setup):
    _, det, Z, tau = setup
    a, b = det.receptive_span(tau, len(Z))
    m = span_mask(det, Z, tau)
    assert m[a:b].all() and m[:a].sum() == 0 and m[b:].sum() == 0


def test_pgd_lowers_score_more_than_random(setup):
    _, det, Z, tau = setup
    s0 = det.score(Z, tau)
    s_pgd = det.score(Z + pgd_evasion(det, Z, tau, 0.25), tau)
    s_rnd = det.score(Z + random_perturbation(det, Z, tau, 0.25), tau)
    assert s_pgd < s0 and s_pgd < s_rnd


def test_spsa_lowers_score_without_gradients(setup, monkeypatch):
    _, det, Z, tau = setup
    s0 = det.score(Z, tau)

    def no_grad(*args, **kwargs):
        raise AssertionError("SPSA must not call grad()")

    monkeypatch.setattr(det, "grad", no_grad)
    delta = spsa_evasion(det, Z, tau, 0.25, steps=10, n_samples=8)
    assert det.score(Z + delta, tau) < s0


def test_stronger_budget_hurts_more(setup):
    _, det, Z, tau = setup
    drops = [1 - det.score(Z + pgd_evasion(det, Z, tau, e), tau) / det.score(Z, tau) for e in (0.05, 0.5)]
    assert drops[1] > drops[0]


def test_attack_outcome_fields(setup):
    case, det, Z, tau = setup
    zero = np.zeros_like(Z)
    o = attack_outcome(det, Z, zero, tau, case.tau, tol=25)
    assert o["relative_score_drop"] == pytest.approx(0.0)
    assert o["tau_after"] == tau and o["linf"] == 0.0
    big = pgd_evasion(det, Z, tau, 1.0)
    o2 = attack_outcome(det, Z, big, tau, case.tau, tol=25)
    assert o2["relative_score_drop"] > 0.5


def test_topk_overlap():
    assert topk_overlap([0, 1, 2, 3], [2, 1, 0, 9], 3) == 1.0
    assert topk_overlap([0, 1, 2], [3, 4, 5], 3) == 0.0
    assert topk_overlap([0, 1], [1, 7], 2) == 0.5


def test_bad_inputs(setup):
    _, det, Z, tau = setup
    with pytest.raises(ValueError):
        run_attack("nope", det, Z, tau, 0.1)
    with pytest.raises(ValueError):
        pgd_evasion(det, Z, tau, 0.0)
