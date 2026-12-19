import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.neighbors import NearestCentroid

ROOT = Path(os.getenv("BCI_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "Code"))

from BCI_MI_Classifier_Registry import (
    CLASSIFIERS,
    PRIMARY,
    EXTRA_MODULES,
    DiagonalPooledLDA,
    _signed_centroid_distance,
    fit_xy,
    predict_xy,
    score_xy,
    output_metrics,
)


def test_registry():
    assert len(CLASSIFIERS) == len(set(CLASSIFIERS)) == 30
    assert len(PRIMARY) == 8
    assert set(PRIMARY) <= set(CLASSIFIERS)


def test_diagonal_lda():
    x = np.array([[-2, 0], [-1, 1], [1, 0], [2, 1]], dtype=float)
    y = np.array([-1, -1, 1, 1])
    model = DiagonalPooledLDA().fit(x, y)
    np.testing.assert_array_equal(model.predict(x), y)
    with pytest.raises(ValueError):
        DiagonalPooledLDA().fit(x, np.zeros(4))


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_centroid_distance(metric):
    x = np.array([[-2, 0], [-1, 1], [1, 0], [2, 1]], dtype=float)
    y = np.array([-1, -1, 1, 1])
    model = NearestCentroid(metric=metric).fit(x, y)
    differences = x[:, None, :] - model.centroids_[None, :, :]
    distances = np.sum(
        differences**2 if metric == "euclidean" else np.abs(differences), axis=-1
    )
    np.testing.assert_allclose(
        _signed_centroid_distance(model, x), distances[:, 0] - distances[:, 1]
    )


@pytest.mark.filterwarnings(
    "error:X does not have valid feature names, but LGBMClassifier was fitted with feature names:UserWarning"
)
@pytest.mark.parametrize("name", CLASSIFIERS)
@pytest.mark.parametrize("variant", [0, 1])
def test_classifier_predictions(name, variant):
    if name in EXTRA_MODULES and importlib.util.find_spec(EXTRA_MODULES[name]) is None:
        pytest.skip(f"Install {EXTRA_MODULES[name]} to test {name}.")
    rng = np.random.default_rng(314)
    y = np.tile([-1, 1], 60).astype(np.int8)
    x = rng.normal(size=(120, 4))
    x[:, 0] += y
    model, shifted = fit_xy(name, variant, x[:80], y[:80], 20261120)
    pred = predict_xy(model, shifted, x[80:])
    scores = score_xy(model, shifted, x[80:])
    assert pred.shape == scores.shape == (40,)
    assert set(pred) <= {-1, 1}
    assert np.isfinite(scores).all()
    metrics = output_metrics(y[80:], pred, scores)
    assert sum(metrics[key] for key in ("tn", "fp", "fn", "tp")) == 40
    assert 0 <= metrics["balanced_accuracy"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
