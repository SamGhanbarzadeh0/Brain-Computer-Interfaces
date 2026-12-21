import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.getenv("BCI_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "Code"))

from BCI_MI_Data_Prep import (
    EXPECTED_CLASSES,
    N_CHANNELS,
    N_SAMPLES_EPOCH,
    N_TRIALS,
    SEED,
    SUBJECTS,
    build_blockwise_splits,
    build_stratified_splits,
    epoch_quality,
    extract_epochs,
    purge_indices,
)

RESULTS = ROOT / "Results" / "N00"


def example_records():
    labels = np.tile([-1, 1], N_TRIALS // 2)
    return {
        subject: {
            "labels": labels,
            "classes": EXPECTED_CLASSES[subject],
            "positions_1based": 1 + 800 * np.arange(N_TRIALS),
        }
        for subject in SUBJECTS
    }


def test_epoch_index_and_axis_order():
    counts = np.arange(60, dtype=np.int16).reshape(20, 3)
    epochs = extract_epochs(counts, [1, 9], window_samples=4)
    assert epochs.shape == (2, 3, 4)
    assert epochs.dtype == np.float32
    np.testing.assert_array_equal(epochs[0], counts[:4].T)
    np.testing.assert_array_equal(epochs[1], counts[8:12].T)


def test_epoch_bounds():
    counts = np.zeros((20, 3), dtype=np.int16)
    for position in (0, 18):
        try:
            extract_epochs(counts, [position], window_samples=4)
        except ValueError:
            continue
        raise AssertionError("Epoch outside recording was accepted.")


def test_quality_counts():
    epochs = np.tile(np.arange(4, dtype=np.float32), (3, 2, 1))
    epochs[0, 0] = 3.0
    epochs[1, 1, 2] = 32767.0
    epochs[2, 0, 1] = np.nan
    nonfinite, flat, extremes, _ = epoch_quality(epochs)
    np.testing.assert_array_equal(nonfinite, [0, 0, 1])
    np.testing.assert_array_equal(flat, [1, 0, 0])
    np.testing.assert_array_equal(extremes, [0, 1, 0])


def test_purge_indices_boundaries():
    all_trials = np.arange(N_TRIALS)
    for fold in range(5):
        test = np.arange(40 * fold, 40 * (fold + 1))
        train = purge_indices(all_trials, test)
        assert len(train) == (159 if fold in (0, 4) else 158)
        assert np.abs(train[:, None] - test[None, :]).min() >= 2


def check_stratified(splits, records):
    assert splits["seed"] == SEED
    assert splits["outer_folds"] == 5
    assert splits["inner_folds"] == 4
    for subject in SUBJECTS:
        labels = records[subject]["labels"]
        folds = splits["subjects"][subject]["outer"]
        assert len(folds) == 5
        covered = []
        for fold in folds:
            train = set(fold["train_indices"])
            test = set(fold["test_indices"])
            assert len(train) == 160 and len(test) == 40
            assert train.isdisjoint(test)
            assert np.count_nonzero(labels[list(test)] == -1) == 20
            covered.extend(test)
            assert len(fold["inner"]) == 4
            for inner in fold["inner"]:
                fit = set(inner["train_indices"])
                val = set(inner["validation_indices"])
                assert len(fit) == 120 and len(val) == 40
                assert fit.isdisjoint(val)
                assert fit | val == train
                assert np.count_nonzero(labels[list(val)] == -1) == 20
        assert sorted(covered) == list(range(N_TRIALS))


def check_blockwise(splits):
    assert splits["embargo_trials_each_side"] == 1
    assert splits["outer_folds"] == 5
    assert splits["inner_folds"] == 4
    for subject in SUBJECTS:
        folds = splits["subjects"][subject]["outer"]
        assert len(folds) == 5
        for fold_id, fold in enumerate(folds):
            test = np.asarray(fold["test_indices"])
            train = np.asarray(fold["train_indices"])
            expected_test = np.arange(40 * fold_id, 40 * (fold_id + 1))
            np.testing.assert_array_equal(test, expected_test)
            np.testing.assert_array_equal(train, purge_indices(np.arange(200), test))
            assert len(train) == (159 if fold_id in (0, 4) else 158)
            assert len(fold["inner"]) == 4
            for inner in fold["inner"]:
                j = inner["original_block_id"]
                expected_val = np.intersect1d(np.arange(40 * j, 40 * (j + 1)), train)
                np.testing.assert_array_equal(inner["validation_indices"], expected_val)
                np.testing.assert_array_equal(
                    inner["train_indices"], purge_indices(train, expected_val)
                )


def test_split_builders():
    records = example_records()
    stratified = build_stratified_splits(records)
    blockwise, counts = build_blockwise_splits(records)
    check_stratified(stratified, records)
    check_blockwise(blockwise)
    assert len(counts) == 35


def test_saved_data():
    if not (RESULTS / "Cached Epochs").is_dir():
        import pytest
        pytest.skip("Run Notebook 00 to create the calibration caches.")
    records = {}
    for subject in SUBJECTS:
        path = RESULTS / "Cached Epochs" / f"N00_BCI_MI_Subject_{subject}_Epochs_Unfiltered_100Hz.npz"
        with np.load(path, allow_pickle=False) as data:
            epochs = data["X"]
            assert epochs.shape == (N_TRIALS, N_CHANNELS, N_SAMPLES_EPOCH)
            assert epochs.dtype == np.float32
            nonfinite, flat, extremes, _ = epoch_quality(epochs)
            assert not (nonfinite.any() or flat.any() or extremes.any())
            assert tuple(data["task_names"]) == EXPECTED_CLASSES[subject]
            assert data["fs"].tolist() == [100]
            labels = data["y"]
            np.testing.assert_array_equal(np.unique(labels, return_counts=True)[1], [100, 100])
            records[subject] = {
                "labels": labels,
                "classes": EXPECTED_CLASSES[subject],
                "positions_1based": data["marker_matlab_1based"],
            }
    stratified = json.loads((RESULTS / "N00_BCI_MI_Nested_CV_Splits.json").read_text())
    blockwise = json.loads((RESULTS / "N00_BCI_MI_Blockwise_CV_Splits.json").read_text())
    assert stratified == build_stratified_splits(records)
    assert blockwise == build_blockwise_splits(records)[0]
    check_stratified(stratified, records)
    check_blockwise(blockwise)
    qc = pd.read_csv(RESULTS / "N00_BCI_MI_Trial_QC.csv")
    assert len(qc) == 1400
    assert not qc["qc_flag"].any()
