import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1] / "Code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from BCI_MI_Transfer_Multitask_CSP import (
    DONOR,
    TASK,
    METHODS,
    LAM_GRID,
    _align_donor,
    _subspace_penalty,
    class_cov,
    features_from_csp,
    fit_transfer_csp,
    regularization_grid,
    subspace_overlap,
    trial_covariances,
)


@pytest.fixture(scope="module")
def recordings():
    rng = np.random.default_rng(7072026)
    raw = rng.normal(size=(54, 59, 300))
    raw[27:, 10:18, :] *= 1.35
    target = trial_covariances(raw)
    donor = trial_covariances(raw[::-1].copy())
    y = np.r_[-np.ones(27, int), np.ones(27, int)]
    donor_y = y[::-1].copy()
    train = np.r_[0:20, 27:47]
    test = np.r_[20:27, 47:54]
    return target, y, train, test, donor, donor_y


def test_task_matching():
    assert DONOR == {"a": "f", "f": "a", "b": "g", "g": "b"}
    assert TASK["a"] == TASK["f"] == "LEFT_VS_FOOT"
    assert TASK["b"] == TASK["g"] == "LEFT_VS_RIGHT"
    assert all(
        DONOR[donor] == target and target != donor for target, donor in DONOR.items()
    )


def test_trial_covariances(recordings):
    target, _, _, _, donor, _ = recordings
    for r in (target, donor):
        assert r.shape == (54, 59, 59)
        assert np.isfinite(r).all()
        np.testing.assert_allclose(r, r.transpose(0, 2, 1), atol=1e-12)
        np.testing.assert_allclose(np.trace(r, axis1=1, axis2=2), 1.0, atol=1e-12)
        np.testing.assert_allclose(r.sum(axis=1), 0.0, atol=1e-10)


def test_target_only_ignores_donor(recordings):
    r, y, train, _, donor, donor_y = recordings
    w, _ = fit_transfer_csp(r, y, train, None, None, "TARGET_ONLY_CSP", 0.0)
    for labels in (donor_y, np.random.default_rng(1).permutation(donor_y)):
        v, _ = fit_transfer_csp(r, y, train, donor, labels, "TARGET_ONLY_CSP", 0.0)
        np.testing.assert_array_equal(w, v)


def test_zero_shot_ignores_target(recordings):
    r, y, train, _, donor, donor_y = recordings
    w, info = fit_transfer_csp(
        None, None, None, donor, donor_y, "DONOR_ZERO_SHOT_CSP", 1.0
    )
    v, _ = fit_transfer_csp(r, -y, train, donor, donor_y, "DONOR_ZERO_SHOT_CSP", 1.0)
    np.testing.assert_array_equal(w, v)
    assert not info["uses_target_labels"]
    assert info["target_train_size"] == 0


def test_all_methods_and_label_isolation(recordings):
    r, y, train, test, donor, donor_y = recordings
    changed = y.copy()
    changed[test] *= -1
    for method in METHODS:
        for lam in regularization_grid(method):
            w, _ = fit_transfer_csp(r, y, train, donor, donor_y, method, lam)
            v, _ = fit_transfer_csp(r, changed, train, donor, donor_y, method, lam)
            features = features_from_csp(r, w)
            assert w.shape == (59, 4)
            assert features.shape == (54, 4)
            assert np.isfinite(w).all() and np.isfinite(features).all()
            np.testing.assert_allclose(w.sum(axis=0), 0.0, atol=1e-8)
            np.testing.assert_array_equal(w, v)


def test_zero_lambda_matches_target_only(recordings):
    r, y, train, _, donor, donor_y = recordings
    w, _ = fit_transfer_csp(r, y, train, None, None, "TARGET_ONLY_CSP", 0.0)
    for method in (
        "PAIRWISE_COV_SHRINK_CSP",
        "PAIRWISE_EA_CSP",
        "PAIRWISE_SUBSPACE_REG_CSP",
    ):
        assert regularization_grid(method) == LAM_GRID
        v, _ = fit_transfer_csp(r, y, train, donor, donor_y, method, 0.0)
        assert subspace_overlap(w, v) > 1.0 - 1e-8
        np.testing.assert_allclose(
            features_from_csp(r, w), features_from_csp(r, v), atol=1e-8
        )


def test_alignment_training_only(recordings):
    r, y, train, test, donor, donor_y = recordings
    changed = r.copy()
    changed[test] = trial_covariances(
        np.random.default_rng(2).normal(size=(len(test), 59, 300))
    )
    w, _ = fit_transfer_csp(r, y, train, donor, donor_y, "PAIRWISE_EA_CSP", 0.5)
    v, _ = fit_transfer_csp(changed, y, train, donor, donor_y, "PAIRWISE_EA_CSP", 0.5)
    np.testing.assert_array_equal(w, v)
    covariances = class_cov(donor, donor_y, np.arange(len(donor)))
    aligned = _align_donor(covariances, donor, r, train)
    for covariance in aligned.values():
        assert np.linalg.eigvalsh(covariance).min() >= -1e-9
        np.testing.assert_allclose(np.trace(covariance), 1.0, atol=1e-9)
        np.testing.assert_allclose(covariance.sum(axis=0), 0.0, atol=1e-9)


def test_subspace_penalty(recordings):
    r, y, train, _, donor, donor_y = recordings
    target_cov = class_cov(r, y, train)
    donor_cov = class_cov(donor, donor_y, np.arange(len(donor)))
    penalty = _subspace_penalty(donor_cov, target_cov)
    assert penalty.shape == (58, 58)
    assert np.linalg.eigvalsh(penalty).min() >= -1e-9
    np.testing.assert_allclose(penalty, penalty.T, atol=1e-12)
    np.testing.assert_allclose(
        np.trace(penalty), np.trace(target_cov[-1] + target_cov[1]), atol=1e-10
    )


def test_invalid_inputs(recordings):
    r, y, train, _, donor, donor_y = recordings
    with pytest.raises(KeyError):
        fit_transfer_csp(r, y, train, donor, donor_y, "unknown", 0.0)
    with pytest.raises(ValueError):
        fit_transfer_csp(r, y, train, donor, donor_y, "PAIRWISE_EA_CSP", 0.1)
    with pytest.raises(ValueError):
        fit_transfer_csp(r, y, train[:10], donor, donor_y, "TARGET_ONLY_CSP", 0.0)
