import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(os.getenv("BCI_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "Code"))

from BCI_MI_CSP_Baseline import (
    CAR_Q,
    BASE_SEED,
    fit_csp,
    csp_features,
    spatial_patterns,
    covariances_once,
    model_prediction,
    subspace_overlap,
    seed_for,
    load_splits,
    load_flags,
)


def example_epochs():
    rng = np.random.default_rng(7701)
    labels = np.tile([-1, 1], 100).astype(np.int8)
    epochs = rng.standard_normal((200, 59, 300)).astype(np.float32)
    epochs[labels == 1, 0] *= 4
    epochs[labels == -1, 1] *= 4
    epochs -= epochs.mean(axis=1, keepdims=True)
    return covariances_once(epochs)[0], labels


def test_csp_and_patterns():
    covariance, labels = example_epochs()
    train = np.arange(160)
    test = np.arange(160, 200)
    filters, rank = fit_csp(covariance, labels, train, 2, return_rank=True)
    features = csp_features(covariance, filters)
    pred, _ = model_prediction(features, labels, train, test)
    assert not np.intersect1d(train, test).size
    assert balanced_accuracy_score(labels[test], pred) > 0.7
    assert rank == 58
    assert CAR_Q.shape == (59, 58)
    np.testing.assert_allclose(CAR_Q.T @ CAR_Q, np.eye(58), atol=1e-12)
    np.testing.assert_allclose(CAR_Q.T @ np.ones(59), 0, atol=1e-12)
    np.testing.assert_allclose(features, csp_features(covariance, -filters))
    patterns = spatial_patterns(covariance, labels, train, filters)
    np.testing.assert_allclose(filters.T @ patterns, np.eye(4), atol=1e-10)
    assert np.isclose(subspace_overlap(filters, filters), 1.0)
    assert 0 <= subspace_overlap(filters, patterns) <= 1
    flipped = labels.copy()
    flipped[test] *= -1
    np.testing.assert_array_equal(filters, fit_csp(covariance, flipped, train, 2))


def test_rank_deficiency():
    covariance = np.zeros((200, 59, 59))
    covariance[:, 0, 0] = 1
    with pytest.raises(np.linalg.LinAlgError):
        fit_csp(covariance, np.tile([-1, 1], 100), np.arange(160))


def test_seeds():
    assert BASE_SEED == 20261120
    for subject in "abcdefg":
        for fold in range(5):
            expected = (
                20261120 + 10007 * ("abcdefg".index(subject) + 1) + 137 * fold + 41 * 20 + 2
            )
            assert seed_for(subject, fold, 20, 2) == expected
            assert seed_for(subject, fold, 20, 2, 0) == expected
            seeds = {
                seed_for(subject, fold, 730, variant, inner)
                for variant in (0, 1)
                for inner in range(4)
            }
            assert len(seeds) == 8


def test_saved_splits_and_calibration():
    path = ROOT / "Results" / "N02" / "N02_BCI_MI_Calibration_Subsets.json"
    if not path.exists():
        pytest.skip("Run Notebook 02 first.")
    splits = load_splits(ROOT)
    flags = load_flags(ROOT)
    registry = json.loads(path.read_text())
    for subject, folds in registry["subjects"].items():
        labels = (
            flags.query("subject == @subject and sampling_hz == 100")
            .sort_values("trial_id")
            .label_code.to_numpy()
        )
        for fold, sizes in folds.items():
            train = np.asarray(
                splits["subjects"][subject]["outer"][int(fold)]["train_indices"]
            )
            neg = np.sort(train[labels[train] == -1])
            pos = np.sort(train[labels[train] == 1])
            for size, records in sizes.items():
                k = int(size)
                for row in records:
                    if k == 80:
                        expected = np.sort(train)
                    else:
                        rng = np.random.default_rng(
                            seed_for(subject, int(fold), k, row["repeat"])
                        )
                        expected = np.sort(
                            np.r_[
                                rng.choice(neg, k, replace=False),
                                rng.choice(pos, k, replace=False),
                            ]
                        )
                    np.testing.assert_array_equal(row["train_indices"], expected)
