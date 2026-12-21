import sys
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parent.parent / "Code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from BCI_MI_Robust_Stationary_CSP import (
    METHODS,
    _geometric_mom_location,
    _huber_location,
    class_covariances,
    contaminated_training_covariances,
    features_from_csp,
    filter_subspace_overlap,
    fit_robust_csp,
    regularization_grid,
    stationarity_penalty,
    trial_covariances,
)


def _synthetic_dataset(seed=6062026):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(48, 59, 300))
    raw[24:, 4:11, :] *= 1.45
    r = trial_covariances(raw)
    labels = np.r_[-np.ones(24, dtype=np.int8), np.ones(24, dtype=np.int8)]
    train = np.r_[0:20, 24:44]
    outside = np.r_[20:24, 44:48]
    return r, labels, train, outside


def test_trial_covariances_properties():
    r, _, _, _ = _synthetic_dataset()
    assert r.shape == (48, 59, 59)
    assert np.isfinite(r).all()
    assert np.allclose(np.trace(r, axis1=1, axis2=2), 1.0, atol=1e-12)
    assert np.max(np.abs(r.sum(axis=1))) < 1e-10
    assert np.allclose(r, r.transpose(0, 2, 1), atol=1e-12)


def test_all_methods_fit_features_and_label_isolation():
    r, labels, train, outside = _synthetic_dataset()
    altered = labels.copy()
    altered[outside] *= -1

    for method in METHODS:
        for alpha in regularization_grid(method):
            w, meta = fit_robust_csp(r, labels, train, method, alpha)
            feats = features_from_csp(r, w)
            assert w.shape == (59, 4)
            assert feats.shape == (48, 4)
            assert np.isfinite(w).all()
            assert np.isfinite(feats).all()
            assert np.max(np.abs(w.sum(axis=0))) < 1e-8
            assert meta["n_features"] == 4

            w_altered, _ = fit_robust_csp(r, altered, train, method, alpha)
            assert np.allclose(w, w_altered, atol=1e-9)


def test_zero_alpha_matches_unpenalized_csp():
    r, labels, train, _ = _synthetic_dataset()
    w_classical, _ = fit_robust_csp(r, labels, train, "CLASSICAL_CSP_CONTROL")
    w_stat0, _ = fit_robust_csp(r, labels, train, "STATIONARY_PENALTY_CSP", 0.0)
    assert filter_subspace_overlap(w_classical, w_stat0) > 1.0 - 1e-8

    w_huber, _ = fit_robust_csp(r, labels, train, "HUBER_TRIAL_CSP")
    w_huber_stat0, _ = fit_robust_csp(r, labels, train, "HUBER_STATIONARY_CSP", 0.0)
    assert filter_subspace_overlap(w_huber, w_huber_stat0) > 1.0 - 1e-8


def test_huber_location_psd_and_outlier_resistance():
    r, _, train, _ = _synthetic_dataset()
    clean = r[train[:20]]
    corrupted = clean.copy()
    direction = np.eye(59)[0] - 1.0 / 59.0
    direction /= np.linalg.norm(direction)
    corrupted[0] = np.outer(direction, direction)

    h0 = _huber_location(clean)
    h1 = _huber_location(corrupted)
    mean_shift = np.linalg.norm(corrupted.mean(axis=0) - clean.mean(axis=0))
    huber_shift = np.linalg.norm(h1 - h0)

    assert np.linalg.eigvalsh(h1)[0] > -1e-10
    assert huber_shift < mean_shift
    assert np.isclose(np.trace(h1), 1.0)
    assert np.array_equal(h1, _huber_location(corrupted))
    assert np.allclose(_huber_location(np.repeat(h0[None], 5, axis=0)), h0)
    assert np.max(np.abs(h1.sum(axis=0))) < 1e-9


def test_geometric_mom_properties_and_determinism():
    r, _, train, _ = _synthetic_dataset()
    mu = r[train[:20]].mean(axis=0)
    five = np.stack([mu.copy() for _ in range(4)] + [np.eye(59) / 59.0])
    ids5 = np.arange(5)

    gm = _geometric_mom_location(five, ids5)
    assert np.linalg.eigvalsh(gm)[0] > -1e-10
    assert abs(float(np.trace(gm)) - 1.0) < 1e-8
    assert np.linalg.norm(gm - mu) < np.linalg.norm(five.mean(axis=0) - mu)

    identical = np.stack([mu.copy() for _ in range(5)])
    assert np.allclose(_geometric_mom_location(identical, ids5), mu, atol=1e-12)

    ordered_ids = np.sort(train[:20])
    first = _geometric_mom_location(r[ordered_ids], ordered_ids)
    second = _geometric_mom_location(r[ordered_ids], ordered_ids)
    assert np.array_equal(first, second)
    assert np.linalg.eigvalsh(first)[0] > -1e-10
    assert np.max(np.abs(first.sum(axis=0))) < 1e-9
    assert abs(float(np.trace(first)) - 1.0) < 1e-8


def test_stationarity_penalty_psd_and_trace_scaling():
    r, labels, train, _ = _synthetic_dataset()
    parts = class_covariances(r, labels, train)
    penalty = stationarity_penalty(r, parts)
    assert penalty.shape == (58, 58)
    assert np.linalg.eigvalsh(penalty)[0] > -1e-10
    ref_trace = float(np.trace(parts[1][1] + parts[-1][1]))
    assert np.isclose(float(np.trace(penalty)), ref_trace, rtol=1e-9)


def test_contaminated_training_covariances_isolates_test_set():
    r, _, train, outside = _synthetic_dataset()
    changed, altered_idx = contaminated_training_covariances(r, train, seed=99)
    assert np.array_equal(r[outside], changed[outside])
    assert set(altered_idx.tolist()) <= set(train.tolist())
    assert len(altered_idx) == round(len(train) * 0.10)
    unchanged = np.setdiff1d(np.arange(len(r)), altered_idx)
    assert np.array_equal(r[unchanged], changed[unchanged])
    assert not np.array_equal(r[altered_idx], changed[altered_idx])
    assert np.allclose(np.trace(changed, axis1=1, axis2=2), 1.0, atol=1e-12)
    assert np.max(np.abs(changed.sum(axis=1))) < 1e-9


def test_invalid_inputs_raise():
    r, labels, train, _ = _synthetic_dataset()
    with pytest.raises(KeyError):
        fit_robust_csp(r, labels, train, "UNKNOWN_METHOD")
    with pytest.raises(ValueError):
        fit_robust_csp(r, labels, train, "CLASSICAL_CSP_CONTROL", alpha=0.1)
    with pytest.raises(ValueError):
        contaminated_training_covariances(r, train, seed=1, strength=1.5)
    with pytest.raises(ValueError):
        contaminated_training_covariances(r, train, seed=1, fraction=-0.1)
    with pytest.raises(ValueError):
        fit_robust_csp(r, labels, train, "STATIONARY_PENALTY_CSP", alpha=0.5)
