"""Tests for the spiking (LIF) backend (skipped when torch is missing)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from xcd import attribute, make_detector, make_synthetic_case  # noqa: E402

from spikecd.efficiency import cnn_operation_counts, operation_counts  # noqa: E402
from spikecd.robustness import pgd_evasion, spsa_evasion  # noqa: E402
from spikecd.spiking import SpikingDetector, _spike_fn  # noqa: E402


@pytest.fixture(scope="module")
def fitted():
    case = make_synthetic_case(n_channels=6, length=300, seed=0)
    det = SpikingDetector(window=30, epochs=3, hidden=16, embed_dim=8, seed=0).fit(case.X)
    return case, det, det.standardize(case.X)


def test_training_runs_and_logs_loss(fitted):
    _, det, _ = fitted
    assert len(det.loss_history_) == 3 and np.isfinite(det.loss_history_).all()


def test_training_is_deterministic():
    case = make_synthetic_case(n_channels=4, length=200, seed=2)
    a = SpikingDetector(window=20, epochs=1, hidden=8, embed_dim=4, seed=3).fit(case.X)
    b = SpikingDetector(window=20, epochs=1, hidden=8, embed_dim=4, seed=3).fit(case.X)
    assert a.loss_history_ == b.loss_history_


def test_spikes_are_binary_with_surrogate_gradient():
    spike = _spike_fn(25.0)
    v = torch.tensor([-1.0, -0.01, 0.01, 2.0], dtype=torch.float64, requires_grad=True)
    s = spike(v)
    assert s.tolist() == [0.0, 0.0, 1.0, 1.0]
    (g,) = torch.autograd.grad(s.sum(), v)
    expected = 1.0 / (25.0 * v.detach().abs() + 1.0) ** 2
    assert torch.allclose(g, expected)


def test_firing_rates_in_unit_interval(fitted):
    _, det, Z = fitted
    r1, r2 = det.firing_rates(Z)
    n_windows = len(Z) - det.window + 1
    assert r1.shape == (n_windows, det.hidden) and r2.shape == (n_windows, det.hidden)
    for r in (r1, r2):
        assert np.all((r >= 0) & (r <= 1))
        # rates are spike counts over the window
        assert np.allclose(r * det.window, np.round(r * det.window))


def test_score_matches_smoothed_profile(fitted):
    _, det, Z = fitted
    tau = det.select_boundary(Z)
    assert det.score(Z, tau) == pytest.approx(det.smoothed_profile(Z)[tau], rel=1e-6)


def test_surrogate_gradient_is_finite_and_local(fitted):
    _, det, Z = fitted
    tau = det.select_boundary(Z)
    G = det.grad(Z, tau)
    assert G.shape == Z.shape and np.isfinite(G).all()
    a, b = det.receptive_span(tau, len(Z))
    assert np.abs(G[a:b]).sum() > 0
    assert np.abs(G[:a]).sum() == 0 and np.abs(G[b:]).sum() == 0


def test_score_is_piecewise_constant(fitted):
    """Tiny perturbations flip no spikes, so the true gradient is zero almost everywhere."""
    _, det, Z = fitted
    tau = det.select_boundary(Z)
    Zp = Z.copy()
    Zp[tau, 0] += 1e-9
    assert det.score(Zp, tau) == det.score(Z, tau)


def test_operation_counts(fitted):
    _, det, Z = fitted
    ops = det.operation_counts(Z)
    D, H, E, w = Z.shape[1], det.hidden, det.embed_dim, det.window
    assert ops["mac"] == w * 2 * D * H + 2 * H * w + H * E
    assert ops["mac_if_dense"] == ops["mac"] + w * H * H
    assert 0 <= ops["spike_rate_l1"] <= 1 and 0 <= ops["spike_rate_l2"] <= 1
    assert ops["ac"] >= w * H  # the layer-2 bias is added every step
    assert ops["energy_nj"] > 0 and ops["energy_nj"] < ops["energy_nj_if_dense"]
    assert ops["params"] == 2 * D * H + H + H * H + H + H * E + E
    with pytest.raises(ValueError):
        det.operation_counts()


def test_cnn_operation_counts():
    case = make_synthetic_case(n_channels=6, length=300, seed=0)
    det = make_detector("contrastive", window=30, epochs=1, hidden=16, embed_dim=8).fit(case.X)
    ops = cnn_operation_counts(det)
    assert operation_counts(det) == ops
    assert ops["mac"] == 30 * 6 * 16 * 5 + 30 * 16 * 16 * 5 + 16 * 8
    assert ops["params"] == 6 * 16 * 5 + 16 + 16 * 16 * 5 + 16 + 16 * 8 + 8


def test_attribution_and_occlusion_run(fitted):
    _, det, Z = fitted
    tau = det.select_boundary(Z)
    for method in ("ig", "occlusion"):
        a = attribute(det, Z, tau, method=method, steps=16)
        assert sorted(a.ranking.tolist()) == list(range(Z.shape[1]))
        assert np.isfinite(a.channel_scores).all()


def test_attacks_run_on_spiking(fitted):
    _, det, Z = fitted
    tau = det.select_boundary(Z)
    for delta in (pgd_evasion(det, Z, tau, 0.25, steps=3), spsa_evasion(det, Z, tau, 0.25, steps=2, n_samples=2)):
        assert np.abs(delta).max() <= 0.25 + 1e-12
        assert det.score(Z + delta, tau) <= det.score(Z, tau) + 1e-12


def test_works_with_xcd_pipeline():
    from xcd import explain_change

    case = make_synthetic_case(n_channels=6, length=300, seed=1)
    det = SpikingDetector(window=30, epochs=2, hidden=16, embed_dim=8)
    exp = explain_change(case.X, window=30, n_random=5, budget=2, detector=det, method="occlusion")
    assert exp.summary()["detector"] == "SpikingDetector"
    assert len(det.loss_history_) == 2


def test_lazy_import_from_package():
    import spikecd

    assert spikecd.SpikingDetector is SpikingDetector


def test_bad_parameters():
    with pytest.raises(ValueError):
        SpikingDetector(beta=1.0)
    with pytest.raises(ValueError):
        SpikingDetector(threshold=0.0)
