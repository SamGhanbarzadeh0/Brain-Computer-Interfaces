import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pytest

ROOT = Path(os.getenv("BCI_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "Code"))

from BCI_MI_Regularized_CSP import (
    CAR_Q,
    CSP_PAIRS,
    METHODS,
    PARAMETERS,
    RCSPA_BETA,
    RCSPA_GAMMA,
    RCSPA_GRID,
    RANK_RTOL,
    WTRCSP_WEIGHT_FLOOR,
    _csp_two_ends,
    csp_features_reduced,
    fit_rcspa,
    fit_regularized_csp,
    predict_rcspa,
    source_weight_from_filters,
    subspace_overlap,
)


def example_covariances():
    rng = np.random.default_rng(2099)
    n, d = 48, 58
    x = rng.normal(size=(n, d, 110))
    y = np.r_[np.full(n // 2, -1), np.full(n // 2, 1)].astype(np.int8)
    x[n // 2:, :5, :] *= 1.7
    cov = np.einsum("nct,ndt->ncd", x, x) / x.shape[-1]
    cov /= np.trace(cov, axis1=1, axis2=2)[:, None, None]
    train = np.r_[np.arange(0, 17), np.arange(24, 41)]
    return cov, y, train


def test_car_basis():
    assert CAR_Q.shape == (59, 58)
    np.testing.assert_allclose(CAR_Q.T @ CAR_Q, np.eye(58), atol=1e-12)
    assert np.max(np.abs(CAR_Q.T @ np.ones(59))) < 1e-12


def test_zero_regularization_matches_csp():
    cov, y, train = example_covariances()
    reference, _ = fit_regularized_csp(cov, y, train, "CSP_REFERENCE")
    settings = (
        ("TRCSP_LOTTE2011", {"alpha": 0.0}),
        ("WTRCSP_LOTTE2011", {"alpha": 0.0}),
        ("R_CSP_LU2010", {"beta": 0.0, "gamma": 0.0}),
    )
    for method, params in settings:
        filters, _ = fit_regularized_csp(cov, y, train, method, params)
        assert subspace_overlap(reference, filters) > 0.99999999
        difference = csp_features_reduced(cov, reference) - csp_features_reduced(cov, filters)
        assert np.max(np.abs(difference)) < 1e-9
    assert any(p["alpha"] == 0 for p in PARAMETERS["TRCSP_LOTTE2011"])
    assert any(p["alpha"] == 0 for p in PARAMETERS["WTRCSP_LOTTE2011"])


def test_regularized_features_and_training_isolation():
    cov, y, train = example_covariances()
    donor = {"R": cov[train].copy(), "y": y[train].copy()}
    donor_w, _ = fit_regularized_csp(cov, y, train, "CSP_REFERENCE")
    settings = (
        ("R_CSP_LU2010", {"beta": 0.3, "gamma": 0.12}, (donor,), ()),
        ("TRCSP_LOTTE2011", {"alpha": 0.2}, (), ()),
        ("WTRCSP_LOTTE2011", {"alpha": 0.2}, (), (donor_w,)),
        ("TRIAL_SHRINK_CSP", {}, (), ()),
    )
    changed = cov.copy()
    changed[np.setdiff1d(np.arange(len(y)), train)] *= 0.33
    for method, params, donors, donor_filters in settings:
        filters, _ = fit_regularized_csp(cov, y, train, method, params, donors, donor_filters)
        features = csp_features_reduced(cov, filters)
        assert features.shape == (len(y), 2 * CSP_PAIRS)
        assert np.isfinite(features).all()
        new_filters, _ = fit_regularized_csp(
            changed, y, train, method, params, donors, donor_filters
        )
        assert subspace_overlap(filters, new_filters) > 0.99999999


def test_zero_donor_channel_weight():
    assert WTRCSP_WEIGHT_FLOOR == 1e-8
    filters = np.ones((59, 4))
    filters[4, :] = 0
    weights = source_weight_from_filters([filters])
    assert np.isfinite(weights).all()
    assert (weights > 0).all()
    assert weights[4] > weights[0]
    np.testing.assert_allclose(weights.mean(), 1.0)


def test_rank_tolerance():
    assert RANK_RTOL == 1e-12
    cov = np.eye(58)
    cov[0, 0] = 1e-13
    with pytest.raises(np.linalg.LinAlgError):
        _csp_two_ends(cov, cov, CSP_PAIRS)


def test_rcspa_grid_and_predictions():
    pairs = {(p["beta"], p["gamma"]) for p in RCSPA_GRID}
    assert len(RCSPA_GRID) == len(pairs) == 30
    assert {p["beta"] for p in RCSPA_GRID} == set(RCSPA_BETA)
    assert {p["gamma"] for p in RCSPA_GRID} == set(RCSPA_GAMMA)
    cov, y, train = example_covariances()
    donor = {"R": cov[train].copy(), "y": y[train].copy()}
    ensemble = fit_rcspa(cov, y, train, (donor,), grid=RCSPA_GRID)
    labels, scores = predict_rcspa(ensemble, cov)
    assert ensemble["n_members"] == len(RCSPA_GRID)
    assert labels.shape == scores.shape == (len(y),)
    assert np.isin(labels, [-1, 1]).all()
    assert np.isfinite(scores).all()


def test_saved_outer_metrics():
    path = ROOT / "Results" / "N03" / "N03_BCI_MI_Outer_Fold_Metrics.csv"
    if not path.exists():
        pytest.skip("Notebook 03 results have not been generated.")
    folds = pd.read_csv(path)
    assert set(folds.method) == {"CSP_REFERENCE", *METHODS}
    assert not folds.duplicated(["method", "subject", "classifier", "outer_fold"]).any()
    assert folds.groupby(["method", "subject", "classifier"]).size().eq(5).all()
    assert folds.n_train.eq(160).all() and folds.n_test.eq(40).all()
    assert folds.balanced_accuracy.between(0.0, 1.0).all()
