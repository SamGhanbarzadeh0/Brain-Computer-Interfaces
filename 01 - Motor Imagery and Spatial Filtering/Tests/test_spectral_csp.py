import sys
from pathlib import Path

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "Code"))

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from BCI_MI_Spectral_CSP import (
    BANDS, FIR_T, LAGS, METHODS, Q, CSSSP_FIXED_C,
    band_features, compute_diagnostic_metrics, cssp_covariance,
    cssp_features, csssp_features, fir_lag_covariance,
    fixed_filter_epochs, project_cov, sbcsp_features,
)


@pytest.fixture(scope="module")
def trials():
    rng = np.random.default_rng(4030)
    raw = rng.normal(size=(32, 59, 400)).astype(np.float32)
    raw[16:, :6, :] *= 1.8
    y = np.repeat([-1, 1], 16).astype(np.int8)
    train = np.r_[0:12, 16:28]
    held = np.r_[12:16, 28:32]
    with threadpool_limits(limits=1, user_api="blas"):
        broad = fixed_filter_epochs(raw, (8, 30))
        covs = [project_cov(fixed_filter_epochs(raw, band)) for band in BANDS]
        fir = fir_lag_covariance(broad, FIR_T)
    return raw, broad, covs, fir, y, train, held


def test_car_basis():
    assert Q.shape == (59, 58)
    np.testing.assert_allclose(Q.T @ Q, np.eye(58), atol=1e-12)
    np.testing.assert_allclose(Q.T @ np.ones(59), 0, atol=1e-12)


def test_filter_epochs(trials):
    raw, broad, *_ = trials
    assert broad.shape == (32, 59, 300)
    assert np.isfinite(broad).all()
    with pytest.raises(ValueError):
        fixed_filter_epochs(raw[:, :58], (8, 30))
    bad = raw.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        fixed_filter_epochs(bad, (8, 30))


@pytest.mark.parametrize("shrink", [False, True])
def test_band_pairing(trials, shrink):
    _, _, covs, _, y, train, _ = trials
    with threadpool_limits(limits=1, user_api="blas"):
        features, meta = band_features(covs, y, train, shrink=shrink)
    assert features.shape[0] == 32
    assert 4 <= features.shape[1] <= 8
    assert np.isfinite(features).all()
    assert len(meta["seed_indices"]) == 4
    selected = set(meta["indices"])
    assert all(4 * (j // 4) + 3 - j % 4 in selected for j in selected)
    assert meta["selected_dimension"] == features.shape[1]
    for item in meta["fit_metadata"]:
        assert 0 <= item["shrink_positive"] <= 1
        assert 0 <= item["shrink_negative"] <= 1


def test_cross_fitted_band_scores(trials):
    _, _, covs, _, y, train, _ = trials
    with threadpool_limits(limits=1, user_api="blas"):
        features, meta = sbcsp_features(covs, y, train, meta_folds=3)
    assert features.shape == (32, len(BANDS))
    assert np.isfinite(features).all()
    assert meta["cross_fit_folds"] == 3


def test_delay_covariance(trials):
    _, broad, _, _, y, train, _ = trials
    assert LAGS == tuple(range(1, 16))
    with threadpool_limits(limits=1, user_api="blas"):
        covariance = cssp_covariance(broad, 15)
        features, meta = cssp_features(broad, y, train, delay=15)
    assert covariance.shape == (32, 116, 116)
    np.testing.assert_allclose(np.trace(covariance, axis1=1, axis2=2), 1)
    assert features.shape == (32, 4)
    assert np.isfinite(features).all()
    assert meta["dimension"] == 116
    assert meta["covariance_estimator"] == "training_trial_frobenius_shrinkage"


def test_fir_features(trials):
    _, _, _, fir, y, train, _ = trials
    assert fir.shape == (32, 8, 8, 58, 58)
    assert np.isfinite(fir).all()
    with threadpool_limits(limits=1, user_api="blas"):
        features, meta = csssp_features(fir, y, train, penalty=CSSSP_FIXED_C, maxiter=8)
    assert features.shape == (32, 4)
    assert np.isfinite(features).all()
    assert meta["tap_order"] == 8
    assert meta["zero_lag_available"]
    assert len(meta["fir_taps"]) == 2
    for taps, info in zip(meta["fir_taps"], meta["optimizers"]):
        assert len(taps) == 8 and taps[0] == 1.0
        if info["baseline_fallback"]:
            np.testing.assert_array_equal(taps[1:], np.zeros(7))
        else:
            assert info["accepted_optimized"]
            assert info["objective"] < info["baseline_objective"] - 1e-8


@pytest.mark.parametrize("method", METHODS)
def test_held_out_labels_do_not_change_features(trials, method):
    _, broad, covs, fir, y, train, held = trials
    changed = y.copy()
    changed[held] *= -1

    def transform(labels):
        if method == "FBCSP_MIBIF":
            return band_features(covs, labels, train)[0]
        if method == "FB_TRIAL_SHRINK_MIBIF":
            return band_features(covs, labels, train, shrink=True)[0]
        if method == "SBCSP_META":
            return sbcsp_features(covs, labels, train)[0]
        if method == "CSSP_DELAY":
            return cssp_features(broad, labels, train)[0]
        return csssp_features(fir, labels, train, maxiter=8)[0]

    with threadpool_limits(limits=1, user_api="blas"):
        original = transform(y)
        altered = transform(changed)
    assert np.max(np.abs(original - altered)) < 1e-7


def test_score_metrics_are_fold_means():
    rows = []
    for outer in range(5):
        for trial in range(40):
            label = -1 if trial < 20 else 1
            rows.append(dict(
                subject="a", method=METHODS[0], classifier="SHRINK_LDA",
                outer_fold=outer, trial_id=outer * 40 + trial,
                y_true=label, y_pred=label, score=outer * 10 + label,
            ))
    subject, folds, _, _ = compute_diagnostic_metrics(pd.DataFrame(rows))
    np.testing.assert_allclose(folds.roc_auc, 1)
    assert subject.roc_auc.iloc[0] == 1
    assert subject.average_precision.iloc[0] == 1


def test_saved_results():
    directory = root / "Results" / "N04"
    sizes = {
        "Outer_Fold_Metrics": 5250, "Outer_Predictions": 210000,
        "Inner_Model_Selection": 5250, "Subject_Metrics": 1050,
        "Diagnostic_Fold_Metrics": 5250, "Human_Classifier_Summary": 150,
        "Synthetic_Classifier_Summary": 150, "Paired_N02_Comparison": 600,
        "LowCalibration": 2600, "Spectral_Selections": 175,
        "Training_Label_Shuffle": 1000,
    }
    paths = {name: directory / f"N04_BCI_MI_{name}.csv" for name in sizes}
    if not all(path.is_file() for path in paths.values()):
        pytest.skip("Notebook 04 results are not all available.")
    for name, path in paths.items():
        assert len(pd.read_csv(path)) == sizes[name]
    predictions = pd.read_csv(paths["Outer_Predictions"])
    assert not predictions.duplicated(["subject", "method", "classifier", "trial_id"]).any()
    keys = ["subject", "method", "classifier", "outer_fold"]
    assert predictions.groupby(keys).size().eq(40).all()
    folds = pd.read_csv(paths["Diagnostic_Fold_Metrics"])
    subjects = pd.read_csv(paths["Subject_Metrics"])
    index = ["subject", "method", "classifier"]
    columns = ["roc_auc", "average_precision", "score_coverage"]
    means = folds.groupby(index)[columns].agg(lambda x: np.mean(x.to_numpy()))
    np.testing.assert_allclose(
        subjects.set_index(index)[columns].sort_index(),
        means.sort_index(),
        equal_nan=True, atol=1e-12,
    )
