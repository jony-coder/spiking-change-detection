"""Tests for the training-free spiking population detector (NumPy only)."""

import numpy as np
import pytest
from xcd import CHANGE_TYPES, attribute, explain_change, make_synthetic_case

from spikecd import POPULATION_NEURONS, SpikingPopulationDetector
from spikecd.efficiency import operation_counts
from spikecd.robustness import pgd_evasion, spsa_evasion


@pytest.fixture(scope="module")
def soft():
    case = make_synthetic_case(n_channels=6, length=300, seed=0)
    det = SpikingPopulationDetector(window=30, spike_mode="soft").fit(case.X)
    return case, det, det.standardize(case.X)


@pytest.fixture(scope="module")
def hard():
    case = make_synthetic_case(n_channels=6, length=300, seed=0)
    det = SpikingPopulationDetector(window=30).fit(case.X)
    return case, det, det.standardize(case.X)


def test_rates_are_spike_counts(hard):
    _, det, Z = hard
    r = det.firing_rates(Z)
    assert r.shape == (len(Z) - det.window + 1, len(POPULATION_NEURONS), Z.shape[1])
    assert np.all((r >= 0) & (r <= 1))
    assert np.allclose(r * det.window, np.round(r * det.window))


def test_on_off_neurons_follow_the_signal():
    det = SpikingPopulationDetector(window=20, gain=1.0)
    up = np.linspace(0, 3, 20)[None, :, None]  # positive and rising
    rates, _ = det._simulate(up, keep=False)
    x_pos, x_neg, dx_pos, dx_neg = rates[0, :, 0]
    assert x_pos > 0 and x_neg == 0 and dx_neg == 0
    rates2, _ = det._simulate(-up, keep=False)
    assert rates2[0, 1, 0] == x_pos and rates2[0, 0, 0] == 0


def test_soft_mode_gradient_matches_finite_differences(soft):
    _, det, Z = soft
    tau = det.select_boundary(Z)
    G = det.grad(Z, tau)
    rng = np.random.default_rng(0)
    a, b = det.receptive_span(tau, len(Z))
    for _ in range(12):
        i, j, h = rng.integers(a, b), rng.integers(Z.shape[1]), 1e-6
        Zp, Zm = Z.copy(), Z.copy()
        Zp[i, j] += h
        Zm[i, j] -= h
        fd = (det.score(Zp, tau) - det.score(Zm, tau)) / (2 * h)
        assert fd == pytest.approx(G[i, j], rel=2e-2, abs=1e-6)


def test_soft_mode_ig_completeness(soft):
    _, det, Z = soft
    tau = det.select_boundary(Z)
    assert attribute(det, Z, tau, method="ig", baseline="zeros", steps=128).completeness_gap < 1e-3


def test_hard_mode_is_piecewise_constant_with_local_surrogate(hard):
    _, det, Z = hard
    tau = det.select_boundary(Z)
    Zp = Z.copy()
    Zp[tau, 0] += 1e-9
    assert det.score(Zp, tau) == det.score(Z, tau)
    G = det.grad(Z, tau)
    a, b = det.receptive_span(tau, len(Z))
    assert np.isfinite(G).all() and np.abs(G[a:b]).sum() > 0
    assert np.abs(G[:a]).sum() == 0 and np.abs(G[b:]).sum() == 0


def test_score_matches_smoothed_profile(hard):
    _, det, Z = hard
    tau = det.select_boundary(Z)
    assert det.score(Z, tau) == pytest.approx(det.smoothed_profile(Z)[tau], rel=1e-9)


def test_noise_scale_is_floored(hard):
    _, det, _ = hard
    assert np.all(det.sigma_ > 1e-3)


def test_operation_counts(hard):
    _, det, Z = hard
    ops = operation_counts(det, Z)
    D, w = Z.shape[1], det.window
    assert ops["mac"] == 4 * D * w and ops["params"] == 0
    assert D * w <= ops["ac"] <= D * w + 4 * D * w
    assert 0 <= ops["spike_rate_l1"] <= 1
    with pytest.raises(ValueError):
        det.operation_counts()


@pytest.mark.parametrize("change_type", CHANGE_TYPES)
def test_detects_clear_changes(change_type):
    hits = []
    for seed in range(200, 204):
        case = make_synthetic_case(change_type=change_type, strength=2.0, seed=seed)
        det = SpikingPopulationDetector().fit(case.X)
        hits.append(abs(det.select_boundary(det.standardize(case.X)) - case.tau) <= 25)
    assert np.mean(hits) >= 0.5


def test_works_with_xcd_pipeline_and_attacks():
    case = make_synthetic_case(seed=3)
    det = SpikingPopulationDetector()
    exp = explain_change(case.X, detector=det, n_random=5, budget=3)
    assert exp.summary()["detector"] == "SpikingPopulationDetector"
    Z, tau = exp.Z, exp.tau
    for delta in (pgd_evasion(det, Z, tau, 0.25, steps=3), spsa_evasion(det, Z, tau, 0.25, steps=2, n_samples=2)):
        assert np.abs(delta).max() <= 0.25 + 1e-12
        assert det.score(Z + delta, tau) <= det.score(Z, tau)


def test_bad_parameters():
    with pytest.raises(ValueError):
        SpikingPopulationDetector(spike_mode="nope")
    with pytest.raises(ValueError):
        SpikingPopulationDetector(decay=1.0)
    with pytest.raises(ValueError):
        SpikingPopulationDetector(gain=0)


def test_spike_trains_and_dashboard_figures():
    import matplotlib.pyplot as plt

    from spikecd import plots

    case = make_synthetic_case(change_type="variance", seed=100)
    det = SpikingPopulationDetector()
    exp = explain_change(case.X, detector=det, n_random=5, budget=3, method="occlusion")
    Z, tau = exp.Z, exp.tau
    spikes = det.spike_trains(Z, tau - 50, tau + 50)
    assert spikes.shape == (100, 4, Z.shape[1]) and set(np.unique(spikes)) <= {0.0, 1.0}
    change = plots.neuron_changes(det, Z, tau)
    assert change.shape == (4, Z.shape[1])
    # the most-changed neuron belongs to a truly changed channel on this clear example
    assert int(np.argmax(np.abs(change).max(axis=0))) in set(case.affected.tolist())
    delta = pgd_evasion(det, Z, tau, 0.1, steps=2)
    figs = [
        plots.plot_spike_raster(det, Z, tau, int(case.affected[0]), "ch", case.tau),
        plots.plot_rate_change(det, Z, tau, exp.channel_names, case.affected),
        plots.plot_energy({"spiking population": 19.8, "CNN": plots.cnn_energy_nj(Z.shape[1], 50)}),
        plots.plot_attack(det, Z, delta, tau, int(case.affected[0]), "ch", case.tau),
    ]
    assert plots.cnn_energy_nj(20, 50) == pytest.approx(6194.7, rel=1e-3)
    for f in figs:
        plt.close(f)
