import numpy as np
import pandas as pd
from scipy.io import loadmat, whosmat
from sklearn.model_selection import StratifiedKFold


SEED = 20261120
SUBJECTS = ("a", "b", "c", "d", "e", "f", "g")
ARTIFICIAL_SUBJECTS = {"c", "d", "e"}
EXPECTED_CLASSES = {
    "a": ("left", "foot"),
    "b": ("left", "right"),
    "c": ("left", "right"),
    "d": ("left", "right"),
    "e": ("left", "right"),
    "f": ("left", "foot"),
    "g": ("left", "right"),
}

FS_100HZ = 100
FS_1000HZ = 1000
N_CHANNELS = 59
N_TRIALS = 200
EPOCH_DURATION_S = 4.0
N_SAMPLES_EPOCH = int(round(FS_100HZ * EPOCH_DURATION_S))
UV_PER_COUNT = 0.1
V_PER_COUNT = 1e-7

OUTER_FOLDS = 5
INNER_FOLDS = 4
BLOCK_SIZE_TRIALS = 40
EMBARGO_TRIALS = 1


def find_subject_mat(folder, subject, rate_hz):
    candidates = [
        folder / f"BCICIV_calib_ds1{subject}_{rate_hz}Hz.mat",
        folder / f"BCICIV_calib_ds1{subject}.mat",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Missing {rate_hz} Hz calibration file for subject {subject} in {folder}"
    )


def load_subject_100hz(folder, subject):
    mat_path = find_subject_mat(folder, subject, FS_100HZ)
    mat = loadmat(
        mat_path,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["cnt", "mrk", "nfo"],
    )
    cnt = np.asarray(mat["cnt"])
    mrk = mat["mrk"]
    nfo = mat["nfo"]

    fs_hz = float(nfo.fs)
    channels = [str(ch).strip() for ch in np.asarray(nfo.clab).ravel().tolist()]
    classes = tuple(
        str(name).strip().lower() for name in np.asarray(nfo.classes).ravel().tolist()
    )
    positions_1based = np.asarray(mrk.pos).reshape(-1).astype(np.int64)
    labels = np.asarray(mrk.y).reshape(-1).astype(np.int64)

    if cnt.ndim != 2 or cnt.shape[1] != N_CHANNELS or fs_hz != FS_100HZ:
        raise ValueError(f"Unexpected shape or sampling rate for subject {subject}")
    if classes != EXPECTED_CLASSES[subject]:
        raise ValueError(f"Unexpected task pair {classes} for subject {subject}")
    if len(positions_1based) != N_TRIALS or len(labels) != N_TRIALS:
        raise ValueError(f"Expected {N_TRIALS} trials for subject {subject}")

    if cnt.dtype != np.int16:
        raise ValueError(f"Expected int16 counts for subject {subject}")
    if len(channels) != N_CHANNELS or len(set(channels)) != N_CHANNELS:
        raise ValueError(f"Unexpected channel labels for subject {subject}")
    if np.count_nonzero(labels == -1) != 100 or np.count_nonzero(labels == 1) != 100:
        raise ValueError(f"Expected balanced binary labels for subject {subject}")
    if np.any(np.diff(positions_1based) < N_SAMPLES_EPOCH):
        raise ValueError(f"Overlapping or unordered epochs for subject {subject}")

    return {
        "subject": subject,
        "path": mat_path,
        "cnt": cnt,
        "positions_1based": positions_1based,
        "labels": labels,
        "fs_hz": int(fs_hz),
        "channel_names": channels,
        "classes": classes,
    }



def extract_epochs(counts, positions_1based, window_samples=N_SAMPLES_EPOCH):
    """Return raw-count epochs in trial, channel, time order."""
    starts = np.asarray(positions_1based, dtype=np.int64) - 1
    if starts.size == 0 or starts.min() < 0 or starts.max() + window_samples > len(counts):
        raise ValueError("An epoch extends outside the recording.")
    offsets = starts[:, None] + np.arange(window_samples)
    return counts[offsets, :].transpose(0, 2, 1).astype(np.float32)


def epoch_quality(epochs):
    """Count nonfinite samples, flat channels and int16 endpoints per trial."""
    nonfinite = (~np.isfinite(epochs)).sum(axis=(1, 2))
    ptp = np.ptp(epochs, axis=2)
    flat_channels = (ptp == 0).sum(axis=1)
    limits = np.iinfo(np.int16)
    extremes = ((epochs == limits.min) | (epochs == limits.max)).sum(axis=(1, 2))
    return nonfinite, flat_channels, extremes, ptp.max(axis=1)


def inspect_1000hz(folder, subject):
    path = find_subject_mat(folder, subject, FS_1000HZ)
    shapes = {name: shape for name, shape, _ in whosmat(path)}
    meta = loadmat(
        path, variable_names=["mrk", "nfo"], squeeze_me=True, struct_as_record=False
    )
    sampling_hz = int(meta["nfo"].fs)
    labels = np.asarray(meta["mrk"].y).reshape(-1)
    positions = np.asarray(meta["mrk"].pos).reshape(-1)
    samples, channels = shapes["cnt"]
    if sampling_hz != FS_1000HZ or channels != N_CHANNELS:
        raise ValueError(f"Unexpected 1000 Hz recording for subject {subject}")
    if len(positions) != N_TRIALS or len(labels) != N_TRIALS:
        raise ValueError(f"Unexpected trial count for subject {subject}")
    if positions.min() < 1 or positions.max() - 1 + FS_1000HZ * EPOCH_DURATION_S > samples:
        raise ValueError(f"Epoch outside the 1000 Hz recording for subject {subject}")
    return {
        "subject": subject,
        "file_name": path.name,
        "recording_samples": samples,
        "channels": channels,
        "sampling_hz": sampling_hz,
        "trials": len(labels),
        "last_epoch_within_bounds": True,
    }


def build_stratified_splits(records):
    payload = {
        "seed": SEED,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "basis": "within_subject_stratified_trial_level",
        "subjects": {},
    }
    for sub in SUBJECTS:
        labels = records[sub]["labels"]
        trial_indices = np.arange(len(labels))
        outer_cv = StratifiedKFold(
            n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED
        )
        outer_folds = []
        for outer_idx, (train_idx, test_idx) in enumerate(
            outer_cv.split(trial_indices, labels)
        ):
            inner_cv = StratifiedKFold(
                n_splits=INNER_FOLDS, shuffle=True, random_state=SEED + outer_idx + 1
            )
            inner_folds = []
            for inner_idx, (relative_train, relative_val) in enumerate(
                inner_cv.split(train_idx, labels[train_idx])
            ):
                inner_folds.append(
                    {
                        "inner_fold": inner_idx,
                        "train_indices": train_idx[relative_train].tolist(),
                        "validation_indices": train_idx[relative_val].tolist(),
                    }
                )
            outer_folds.append(
                {
                    "outer_fold": outer_idx,
                    "train_indices": train_idx.tolist(),
                    "test_indices": test_idx.tolist(),
                    "inner": inner_folds,
                }
            )
        payload["subjects"][sub] = {
            "task_pair": list(records[sub]["classes"]),
            "outer": outer_folds,
        }
    return payload


def purge_indices(allowed_indices, held_out, embargo=EMBARGO_TRIALS):
    blocked = set()
    for idx in held_out:
        start = max(0, int(idx) - embargo)
        stop = min(N_TRIALS, int(idx) + embargo + 1)
        blocked.update(range(start, stop))
    kept = sorted(set(map(int, allowed_indices)) - blocked)
    return np.asarray(kept, dtype=int)


def build_blockwise_splits(records):
    payload = {
        "basis": "within_subject_chronological_purged_block_nested_cv",
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "block_size_trials": BLOCK_SIZE_TRIALS,
        "embargo_trials_each_side": EMBARGO_TRIALS,
        "subjects": {},
    }
    summary_records = []
    all_trials = np.arange(N_TRIALS, dtype=int)
    blocks = [
        np.arange(j * BLOCK_SIZE_TRIALS, (j + 1) * BLOCK_SIZE_TRIALS, dtype=int)
        for j in range(OUTER_FOLDS)
    ]

    for sub in SUBJECTS:
        labels = records[sub]["labels"]
        pos0 = records[sub]["positions_1based"] - 1
        outer_folds = []

        for outer_idx, test_idx in enumerate(blocks):
            train_idx = purge_indices(all_trials, test_idx, embargo=EMBARGO_TRIALS)
            excluded = sorted(set(range(N_TRIALS)) - set(test_idx) - set(train_idx))

            inner_folds = []
            for block_id in range(OUTER_FOLDS):
                if block_id == outer_idx:
                    continue
                val_idx = np.intersect1d(blocks[block_id], train_idx)
                fit_idx = purge_indices(train_idx, val_idx, embargo=EMBARGO_TRIALS)
                inner_folds.append(
                    {
                        "inner_fold": len(inner_folds),
                        "original_block_id": int(block_id),
                        "train_indices": fit_idx.tolist(),
                        "validation_indices": val_idx.tolist(),
                    }
                )

            outer_folds.append(
                {
                    "outer_fold": outer_idx,
                    "test_block_id": outer_idx,
                    "test_indices": test_idx.tolist(),
                    "train_indices": train_idx.tolist(),
                    "excluded_embargo_indices": excluded,
                    "inner": inner_folds,
                }
            )
            summary_records.append(
                {
                    "subject": sub,
                    "outer_fold": outer_idx,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "n_purged": int(len(excluded)),
                    "test_class_minus_1": int((labels[test_idx] == -1).sum()),
                    "test_class_plus_1": int((labels[test_idx] == 1).sum()),
                    "test_start_sample_0based": int(pos0[test_idx[0]]),
                    "test_end_sample_0based": int(pos0[test_idx[-1]]),
                }
            )

        payload["subjects"][sub] = {
            "task_pair": list(records[sub]["classes"]),
            "marker_first_0based": int(pos0[0]),
            "marker_last_0based": int(pos0[-1]),
            "outer": outer_folds,
        }

    return payload, pd.DataFrame(summary_records)
