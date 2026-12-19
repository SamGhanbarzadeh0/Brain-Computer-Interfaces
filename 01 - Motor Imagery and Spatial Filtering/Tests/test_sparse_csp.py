import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "Code"))

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from BCI_MI_Sparse_CSP import (
    Q, METHODS, K_GRID, GROUP_LAMBDA_GRID, SCSP_LAMBDA_GRID,
    trial_covariances, subset_covariances, fit_sparse_csp,
    fit_random_k_csp, features_from_csp, regularization_grid, jaccard,
    _class_cov, _csp_ends, _scsp_obj_grad, _scsp_l1l2_scores,
    compute_diagnostic_metrics,
)


@pytest.fixture(scope="module")
def trials():
    rng = np.random.default_rng(7505)
    raw = rng.normal(size=(56, 59, 300)).astype(np.float32)
    raw[28:, 5:11, :] *= 1.6
    full = raw - raw.mean(axis=1, keepdims=True)
    r = trial_covariances(full)
    y = np.r_[-np.ones(28, np.int8), np.ones(28, np.int8)]
    train = np.r_[0:22, 28:50]
    held = np.r_[22:28, 50:56]
    channels = np.array([0, 3, 5, 6, 8, 10, 12, 20, 24, 32, 41, 45, 51, 58])
    changed = raw.copy()
    deleted = np.setdiff1d(np.arange(59), channels)
    changed[:, deleted] += rng.normal(size=changed[:, deleted].shape) * 10.0
    r_other = trial_covariances(changed - changed.mean(axis=1, keepdims=True))
    return raw, r, r_other, y, train, held, channels


def test_car_basis():
    assert Q.shape == (59, 58)
    np.testing.assert_allclose(Q.T @ Q, np.eye(58), rtol=0, atol=1e-12)
    np.testing.assert_allclose(Q.T @ np.ones(59), 0, rtol=0, atol=1e-12)


def test_physical_subset_car(trials):
    raw, r, _, _, _, _, channels = trials
    q = raw[:, channels].astype(np.float64)
    q = q - raw[:, channels].mean(axis=1, keepdims=True, dtype=np.float64)
    q = q - q.mean(axis=-1, keepdims=True)
    direct = np.matmul(q, q.transpose(0, 2, 1)) / q.shape[-1]
    direct = direct / np.trace(direct, axis1=1, axis2=2)[:, None, None]
    covariance = subset_covariances(r, channels)
    assert np.max(np.abs(covariance - direct)) < 2e-6


def test_excluded_channels_do_not_affect_subset(trials):
    _, r, r_other, _, _, _, channels = trials
    assert np.max(np.abs(
        subset_covariances(r_other, channels) - subset_covariances(r, channels)
    )) < 2e-6


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", K_GRID)
def test_sensor_budget_and_training_isolation(trials, method, k):
    _, r, _, y, train, held, _ = trials
    changed = y.copy()
    changed[held] *= -1
    with threadpool_limits(limits=1, user_api="blas"):
        w, meta = fit_sparse_csp(r, y, train, method, k)
        features = features_from_csp(r, w, meta["selected_channels"])
        w2, meta2 = fit_sparse_csp(r, changed, train, method, k)
        features2 = features_from_csp(r, w2, meta2["selected_channels"])
    selected = np.asarray(meta["selected_channels"])
    outside = np.setdiff1d(np.arange(59), selected)
    assert meta["realized_k"] == k
    assert len(selected) == k and len(np.unique(selected)) == k
    assert meta["selected_channels"] == meta2["selected_channels"]
    assert features.shape == (56, 4)
    assert np.isfinite(features).all()
    assert np.max(np.abs(w.sum(axis=0))) < 1e-8
    np.testing.assert_array_equal(w[outside], 0)
    assert np.max(np.abs(w - w2)) < 1e-8
    assert np.max(np.abs(features - features2)) < 1e-8


def test_scsp_gradient():
    rng = np.random.default_rng(7505)
    z = rng.normal(size=7)
    cm = rng.normal(size=(7, 7))
    cm = cm.T @ cm / 40.0
    spatial = rng.normal(size=(59, 7))
    penalty = 0.12
    _, grad = _scsp_obj_grad(z, cm, spatial, penalty)
    step = 2e-6
    for j in range(len(z)):
        ej = np.zeros(len(z))
        ej[j] = step
        fp = _scsp_obj_grad(z + ej, cm, spatial, penalty)[0]
        fm = _scsp_obj_grad(z - ej, cm, spatial, penalty)[0]
        assert abs((fp - fm) / (2 * step) - grad[j]) < 1e-6


def test_zero_penalty_recovers_csp(trials):
    _, r, _, y, train, _, _ = trials
    with threadpool_limits(limits=1, user_api="blas"):
        a, b = _class_cov(r, y, train)
        scores, meta = _scsp_l1l2_scores(a, b, 0.0)
        w, _ = _csp_ends(a, b, pairs=1)
    expected = np.abs(w / np.linalg.norm(w, axis=0, keepdims=True)).sum(axis=1)
    assert np.isfinite(scores).all()
    assert meta["scsp_lambda"] == 0.0
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-10)


def test_regularization_grids():
    assert regularization_grid("GROUP_IRLS_CSP_TOPK") == GROUP_LAMBDA_GRID
    assert regularization_grid("SCSP_L1L2_TOPK") == SCSP_LAMBDA_GRID
    assert len(GROUP_LAMBDA_GRID) > 1 and len(SCSP_LAMBDA_GRID) > 1
    for method in METHODS[:3]:
        assert regularization_grid(method) == (0.0,)


def test_random_channels(trials):
    _, r, _, y, train, _, _ = trials
    with threadpool_limits(limits=1, user_api="blas"):
        w, meta = fit_random_k_csp(r, y, train, 16, 20261120)
        w2, meta2 = fit_random_k_csp(r, y, train, 16, 20261120)
        features = features_from_csp(r, w, meta["selected_channels"])
    assert meta["realized_k"] == 16
    selected = meta["selected_channels"]
    assert len(set(selected)) == 16 and selected == meta2["selected_channels"]
    np.testing.assert_array_equal(w, w2)
    np.testing.assert_array_equal(w[np.setdiff1d(np.arange(59), selected)], 0)
    assert np.max(np.abs(w.sum(axis=0))) < 1e-8
    assert features.shape == (56, 4) and np.isfinite(features).all()


def test_jaccard():
    assert jaccard([1, 2, 3], [2, 3, 4]) == 0.5
    assert jaccard([1], [2]) == 0.0
    assert jaccard([1, 2], [2, 1]) == 1.0
    assert jaccard([], []) == 1.0


def test_score_metrics_are_fold_means():
    rows = []
    for outer in range(5):
        for trial in range(40):
            label = -1 if trial < 20 else 1
            rows.append(dict(
                subject="a", method=METHODS[0], classifier="SHRINK_LDA",
                outer_fold=outer, trial_id=outer * 40 + trial,
                y_true=label, y_pred=label,
                score=np.nan if outer == 4 else outer * 10 + label,
            ))
    folds, subjects, _, _ = compute_diagnostic_metrics(pd.DataFrame(rows))
    np.testing.assert_allclose(folds.roc_auc.iloc[:4], 1)
    assert np.isnan(folds.roc_auc.iloc[4])
    assert subjects.roc_auc.iloc[0] == 1
    assert subjects.average_precision.iloc[0] == 1
    assert abs(subjects.score_coverage.iloc[0] - 0.8) < 1e-12


def test_saved_results():
    directory = root / "Results" / "N05"
    sizes = {
        "Outer_Fold_Metrics": 5250, "Outer_Predictions": 210000,
        "Inner_Model_Selection": 5250, "Fold_Diagnostics": 5250,
        "Subject_Diagnostics": 1050, "Human_All30_Summary": 150,
        "Synthetic_All30_Summary": 150, "Paired_N02_Comparison": 1050,
        "Selected_Sensors": 175, "Subspace_Selection_Stability": 350,
        "LowCalibration": 2600, "Label_Shuffle": 500,
        "Random_Channel_Control": 500,
    }
    paths = {name: directory / f"N05_BCI_MI_{name}.csv" for name in sizes}
    if not all(path.is_file() for path in paths.values()):
        pytest.skip("Notebook 05 results are not all available.")
    for name in paths:
        assert len(pd.read_csv(paths[name])) == sizes[name]
    predictions = pd.read_csv(paths["Outer_Predictions"])
    assert not predictions.duplicated(["subject", "method", "classifier", "trial_id"]).any()
    keys = ["subject", "method", "classifier", "outer_fold"]
    assert predictions.groupby(keys).size().eq(40).all()
    folds = pd.read_csv(paths["Fold_Diagnostics"])
    subjects = pd.read_csv(paths["Subject_Diagnostics"])
    columns = ["roc_auc", "average_precision", "score_coverage"]
    index = ["subject", "method", "classifier"]
    means = folds.groupby(index)[columns].mean()
    np.testing.assert_allclose(
        subjects.set_index(index)[columns].sort_index(), means.sort_index(),
        equal_nan=True, atol=1e-12, rtol=0,
    )
    sensors = pd.read_csv(paths["Selected_Sensors"])
    assert sensors.selected_k.isin(K_GRID).all()
    assert all(len(set(json.loads(ids))) == k
               for ids, k in zip(sensors.sensor_ids, sensors.selected_k))
