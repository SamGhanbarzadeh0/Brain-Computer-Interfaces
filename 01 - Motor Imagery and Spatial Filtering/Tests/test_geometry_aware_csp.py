import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from BCI_MI_Geometry_Aware_CSP import (
    METHODS,
    Q,
    _class_covs,
    _huber_logcov,
    _means_logcov,
    contaminated_training_covariances,
    features_from_csp,
    filter_subspace_overlap,
    fit_geometry_csp,
    regularization_grid,
    trial_covariances,
)


@pytest.fixture(scope="module")
def trials():
    rng = np.random.default_rng(8082026)
    x = rng.normal(size=(52, 59, 300))
    x[26:, 4:9] *= 1.3
    y = np.repeat([-1, 1], 26)
    return trial_covariances(x), y, np.r_[0:20, 26:46], np.r_[20:26, 46:52]


def test_trial_covariances(trials):
    r, _, _, _ = trials
    assert r.shape == (52, 59, 59)
    assert np.isfinite(r).all()
    np.testing.assert_allclose(np.trace(r, axis1=1, axis2=2), 1.0)
    np.testing.assert_allclose(r, r.transpose(0, 2, 1), atol=1e-12)
    np.testing.assert_allclose(r.sum(axis=1), 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "method,alpha", [(m, a) for m in METHODS for a in regularization_grid(m)]
)
def test_filters_and_held_out_labels(trials, method, alpha):
    r, y, tr, te = trials
    w, _ = fit_geometry_csp(r, y, tr, method, alpha)
    f = features_from_csp(r, w)
    assert w.shape == (59, 4)
    assert f.shape == (52, 4)
    assert np.isfinite(w).all() and np.isfinite(f).all()
    np.testing.assert_allclose(w.sum(axis=0), 0.0, atol=1e-10)
    flipped = y.copy()
    flipped[te] *= -1
    other, _ = fit_geometry_csp(r, flipped, tr, method, alpha)
    np.testing.assert_array_equal(w, other)


def test_zero_shrinkage(trials):
    r, y, tr, _ = trials
    reference, _ = fit_geometry_csp(r, y, tr, "CLASSICAL_CSP_CONTROL")
    for method in ("GEODESIC_SHRINK_CSP", "ISOTROPIC_SHRINK_CSP"):
        w, _ = fit_geometry_csp(r, y, tr, method, 0.0)
        np.testing.assert_array_equal(reference, w)
        assert filter_subspace_overlap(reference, w) == pytest.approx(1.0)


@pytest.mark.parametrize("method", METHODS[1:5])
def test_positive_definite_class_covariances(trials, method):
    r, y, tr, _ = trials
    covs = _class_covs(r, y, tr, method)
    again = _class_covs(r, y, tr, method)
    for c in (-1, 1):
        assert covs[c].shape == (58, 58)
        assert np.linalg.eigvalsh(covs[c]).min() > 0.0
        assert np.trace(covs[c]) == pytest.approx(1.0)
        np.testing.assert_array_equal(covs[c], again[c])


def test_huber_outlier(trials):
    r, _, tr, _ = trials
    clean = r[tr[:20]]
    bad = clean.copy()
    v = Q[:, 0]
    bad[0] = np.outer(v, v)
    huber_shift = np.linalg.norm(_huber_logcov(clean) - _huber_logcov(bad))
    mean_shift = np.linalg.norm(_means_logcov(clean) - _means_logcov(bad))
    assert huber_shift < mean_shift


def test_training_contamination(trials):
    r, _, tr, te = trials
    bad, chosen = contaminated_training_covariances(r, tr, 55)
    np.testing.assert_array_equal(bad[te], r[te])
    assert set(chosen) <= set(tr)
    assert len(chosen) == 4
    unchanged = np.setdiff1d(np.arange(len(r)), chosen)
    np.testing.assert_array_equal(bad[unchanged], r[unchanged])
    assert np.any(bad[chosen] != r[chosen])
    np.testing.assert_allclose(np.trace(bad, axis1=1, axis2=2), 1.0)
    np.testing.assert_allclose(bad.sum(axis=1), 0.0, atol=1e-12)


def test_invalid_inputs(trials):
    r, y, tr, _ = trials
    with pytest.raises(KeyError):
        fit_geometry_csp(r, y, tr, "unknown")
    with pytest.raises(ValueError):
        fit_geometry_csp(r, y, tr, "GEODESIC_SHRINK_CSP", 0.2)
    with pytest.raises(ValueError):
        fit_geometry_csp(r, y, tr[:8], METHODS[0])
    for fraction, strength in ((-0.1, 0.5), (1.1, 0.5), (0.1, -0.5), (0.1, 1.5)):
        with pytest.raises(ValueError):
            contaminated_training_covariances(r, tr, 55, fraction, strength)
