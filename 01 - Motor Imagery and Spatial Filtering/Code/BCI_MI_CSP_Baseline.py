import json
import gc
import warnings
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from scipy.linalg import null_space
from scipy.signal import resample_poly
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
)
from BCI_MI_Data_Prep import (
    SUBJECTS,
    ARTIFICIAL_SUBJECTS,
    EXPECTED_CLASSES,
    N_CHANNELS,
    N_TRIALS,
    EPOCH_DURATION_S,
    SEED,
    find_subject_mat,
)
from BCI_MI_Preprocessing import (
    HUMAN_SUBJECTS,
    BANDPASS_HZ,
    BANDPASS_ORDER,
    PREPOST_PAD_S,
    load_subject_recording,
    validate_context_margins,
    make_bandpass_sos,
    extract_padded_context,
    preprocess_context,
)
from BCI_MI_Classifier_Registry import (
    CLASSIFIERS,
    PRIMARY,
    fit_xy,
    predict_xy,
    score_xy,
    output_metrics,
)

HUMAN = tuple(sorted(HUMAN_SUBJECTS))
SYNTHETIC = tuple(sorted(ARTIFICIAL_SUBJECTS))
ANALYSIS_FS = 100
WINDOW = (0.5, 3.5)
PAIR_GRID = (1, 2, 3)
CAL_K = (10, 20, 40, 60, 80)
CAL_REPEATS = 3
CSP_RANK_RTOL = 1e-12
N_SHUFFLES = 20
BASE_SEED = 20261120


def load_splits(root):
    """Read and validate the nested cross-validation splits."""
    path = root / "Results" / "N00" / "N00_BCI_MI_Nested_CV_Splits.json"
    with path.open(encoding="utf-8") as stream:
        splits = json.load(stream)
    if (splits["outer_folds"], splits["inner_folds"], splits["seed"]) != (5, 4, SEED):
        raise ValueError("Unexpected nested CV settings.")
    if set(splits["subjects"]) != set(SUBJECTS):
        raise ValueError("Unexpected subjects in the split file.")
    for subject in SUBJECTS:
        entry = splits["subjects"][subject]
        if tuple(entry["task_pair"]) != EXPECTED_CLASSES[subject]:
            raise ValueError(f"Task pair mismatch: {subject}")
        coverage = []
        for outer in entry["outer"]:
            train = set(outer["train_indices"])
            test = set(outer["test_indices"])
            if len(train) != 160 or len(test) != 40 or train & test:
                raise ValueError(f"Invalid outer split: {subject}")
            coverage.extend(test)
            if len(outer["inner"]) != 4:
                raise ValueError("Expected four inner folds.")
            for inner in outer["inner"]:
                inner_train = set(inner["train_indices"])
                validation = set(inner["validation_indices"])
                if (
                    len(inner_train) != 120
                    or len(validation) != 40
                    or inner_train & validation
                    or inner_train | validation != train
                ):
                    raise ValueError(f"Invalid inner split: {subject}")
        if sorted(coverage) != list(range(N_TRIALS)):
            raise ValueError(f"Invalid held-out coverage: {subject}")
    return splits


def load_flags(root):
    """Read the trial-level artifact flags from Notebook 01."""
    flags = pd.read_csv(root / "Results" / "N01" / "N01_BCI_MI_Trial_Artifact_QC.csv")
    if (
        flags.duplicated(["subject", "sampling_hz", "trial_id"]).any()
        or not flags.trial_retained.all()
    ):
        raise ValueError("Invalid artifact screening table.")
    return flags


def epoch_file(root, subject, source_rate):
    return (
        root
        / "Results"
        / "N01"
        / "Cached Epochs"
        / f"N01_BCI_MI_Subject_{subject}_8-30Hz_CAR_{source_rate}Hz.npz"
    )


def check_epoch_metadata(data, path, subject, source_rate):
    required = {
        "X", "y", "fs", "unit", "car_applied", "filter_hz",
        "filter_order", "context_pad_seconds", "task_names",
        "channel_names", "marker_matlab_1based",
    }
    missing = sorted(required.difference(data.files))
    if missing:
        raise ValueError(
            f"{path.name} is missing {', '.join(missing)}. "
            "Use the epochs from Notebook 01."
        )
    if (
        int(data["fs"][0]) != source_rate
        or str(data["unit"][0]) != "uV"
        or not bool(data["car_applied"][0])
        or not np.array_equal(data["filter_hz"], BANDPASS_HZ)
        or int(data["filter_order"][0]) != BANDPASS_ORDER
        or float(data["context_pad_seconds"][0]) != PREPOST_PAD_S
    ):
        raise ValueError(
            f"Unexpected preprocessing in {path.name}. "
            "Use the 8–30 Hz, order-2, 1 s context epochs from Notebook 01."
        )
    if (
        tuple(data["task_names"]) != EXPECTED_CLASSES[subject]
        or len(data["channel_names"]) != N_CHANNELS
    ):
        raise ValueError(f"Unexpected channels or classes: {subject}")
    if len(data["marker_matlab_1based"]) != N_TRIALS:
        raise ValueError(f"Unexpected number of markers: {subject}")


def check_epoch_caches(root, rates):
    """Check that each recording has cached or raw input."""
    recordings = [(subject, rate) for rate in rates for subject in SUBJECTS]
    for subject, rate in tqdm(recordings, desc="EEG input files", unit="file"):
        if not epoch_file(root, subject, rate).is_file():
            find_subject_mat(root / "Data" / f"{rate} Hz", subject, rate)


def epochs_from_recording(root, subject, source_rate):
    """Apply Notebook 01's bandpass and CAR to the original recording."""
    record = load_subject_recording(
        root / "Data" / f"{source_rate} Hz", subject, source_rate
    )
    cnt = record["cnt"]
    markers = record["positions_1based"]
    validate_context_margins(markers, len(cnt), source_rate, subject)
    sos = make_bandpass_sos(source_rate)
    n_samples = int(EPOCH_DURATION_S * source_rate)
    X = np.empty((N_TRIALS, N_CHANNELS, n_samples), dtype=np.float32)
    for i, marker in enumerate(markers):
        context = extract_padded_context(cnt, int(marker - 1), source_rate)
        X[i] = preprocess_context(context, source_rate, sos)
    y = np.asarray(record["labels"], dtype=np.int8)
    return X, y


def load_subject(root, flags, subject, source_rate):
    """Use filtered epochs, or reproduce them from the original EEG."""
    path = epoch_file(root, subject, source_rate)
    try:
        with np.load(path, allow_pickle=False) as data:
            check_epoch_metadata(data, path, subject, source_rate)
            X = np.array(data["X"], dtype=np.float32, copy=True)
            y = np.array(data["y"], dtype=np.int8, copy=True)
            if X.shape != (
                N_TRIALS,
                N_CHANNELS,
                int(EPOCH_DURATION_S * source_rate),
            ) or y.shape != (N_TRIALS,):
                raise ValueError(f"Unexpected epoch shape: {subject}")
    except (OSError, ValueError, KeyError, BadZipFile, EOFError):
        tqdm.write(f"Subject {subject}, {source_rate} Hz: filtering raw EEG.")
        X, y = epochs_from_recording(root, subject, source_rate)
    if not np.isfinite(X).all() or (y == -1).sum() != 100 or (y == 1).sum() != 100:
        raise ValueError(f"Invalid epochs or labels: {subject}")
    rows = flags[
        (flags.subject == subject) & (flags.sampling_hz == source_rate)
    ].sort_values("trial_id")
    if not np.array_equal(
        rows.trial_id.to_numpy(), np.arange(N_TRIALS)
    ) or not np.array_equal(y, rows.label_code.to_numpy(dtype=np.int8)):
        raise ValueError(f"Trial labels differ from screening table: {subject}")
    qc_flags = rows.qc_flag_screening_only.to_numpy(dtype=bool)
    if source_rate == 1000:
        X = resample_poly(X, up=1, down=10, axis=-1).astype(np.float32, copy=False)
    left = int(round(WINDOW[0] * ANALYSIS_FS))
    right = int(round(WINDOW[1] * ANALYSIS_FS))
    return X[:, :, left:right].copy(), y, qc_flags


def seed_for(subject, fold, extra=0, rep=0, inner_fold=0):
    """Deterministic seed for subject, fold and repetition."""
    if int(inner_fold) not in (0, 1, 2, 3):
        raise ValueError("Inner-fold index must be 0 through 3.")
    return int(
        BASE_SEED
        + 10007 * ("abcdefg".index(subject) + 1)
        + 137 * int(fold)
        + 41 * int(extra)
        + int(rep)
        + 7 * int(inner_fold)
    )


def covariances_once(X):
    """Compute trace-normalized trial covariances and channel log-variances."""
    if not (X.ndim == 3 and X.shape[1:] == (59, 300)):
        raise ValueError("Expected trials with 59 channels and 300 samples.")
    xc = np.asarray(X, dtype=np.float64) - np.mean(
        X, axis=-1, keepdims=True, dtype=np.float64
    )
    sig = (xc @ np.swapaxes(xc, -1, -2)) / float(xc.shape[-1])
    sig = 0.5 * (sig + np.swapaxes(sig, -1, -2))
    trace = np.trace(sig, axis1=1, axis2=2)
    if not (np.all(np.isfinite(trace)) and np.all(trace > 1e-20)):
        raise ValueError("Trial covariance must have a finite positive trace.")
    R = sig / trace[:, None, None]
    logvar = np.log(np.maximum(np.diagonal(sig, axis1=1, axis2=2), 1e-12)).astype(
        np.float64
    )
    return R, logvar


# Common average reference removes one spatial dimension.
CAR_Q = np.asarray(null_space(np.ones((1, 59), dtype=np.float64)), dtype=np.float64)


def _training_covariance(R, y, train):
    ytr = y[train]
    A = np.mean(np.asarray(R[train[ytr == 1]], np.float64), axis=0)
    B = np.mean(np.asarray(R[train[ytr == -1]], np.float64), axis=0)
    return 0.5 * (A + A.T), 0.5 * (B + B.T)


def fit_csp(R, y, train_idx, n_pairs=2, return_rank=False):
    """Fit CSP in the 58-dimensional CAR subspace using training trials."""
    train = np.asarray(train_idx, dtype=int)
    if not (1 <= n_pairs <= 3 and len(np.unique(train)) == len(train)):
        raise ValueError("Expected one to three CSP pairs and unique training indices.")
    ytr = y[train]
    if not ((ytr == -1).sum() >= 5 and (ytr == 1).sum() >= 5):
        raise ValueError("CSP requires at least five training trials per class.")
    A, B = _training_covariance(R, y, train)
    Ar = CAR_Q.T @ A @ CAR_Q
    Br = CAR_Q.T @ B @ CAR_Q
    common = 0.5 * (Ar + Br + Ar.T + Br.T)
    ev, U = np.linalg.eigh(common)
    if not (np.isfinite(ev).all() and ev[-1] > 0):
        raise ValueError("Invalid CSP covariance.")
    if ev[0] <= CSP_RANK_RTOL * ev[-1]:
        raise np.linalg.LinAlgError(
            "58D CAR covariance is not positive definite at the specified tolerance."
        )
    white = U / np.sqrt(ev)[None, :]
    transformed = white.T @ Ar @ white
    transformed = 0.5 * (transformed + transformed.T)
    _, V = np.linalg.eigh(transformed)
    order = np.r_[np.arange(n_pairs), np.arange(58 - n_pairs, 58)]
    W = CAR_Q @ white @ V[:, order]
    maxima = np.argmax(np.abs(W), axis=0)
    signs = np.sign(W[maxima, np.arange(W.shape[1])])
    signs[signs == 0] = 1
    W *= signs[None, :]
    if not (W.shape == (59, 2 * n_pairs) and np.isfinite(W).all()):
        raise ValueError("Invalid CSP filters.")
    return (W, 58) if return_rank else W


def spatial_patterns(R, y, training_idx, W):
    """Compute sensor-space patterns from training covariance."""
    train = np.asarray(training_idx, dtype=int)
    A, B = _training_covariance(R, y, train)
    Sigma = 0.5 * (A + B + A.T + B.T)
    gram = W.T @ Sigma @ W
    gram = 0.5 * (gram + gram.T)
    P = np.linalg.solve(gram, (Sigma @ W).T).T
    if not (P.shape == W.shape and np.isfinite(P).all()):
        raise ValueError("Invalid spatial patterns.")
    return P


def csp_features(R, W):
    """Compute log-relative variances in the selected CSP directions."""
    if not (R.ndim == 3 and W.shape[0] == 59):
        raise ValueError("Covariances and filters must use 59 channels.")
    v = np.einsum("ci,ncd,di->ni", W, R, W, optimize=True)
    v = np.maximum(v, 1e-14)
    out = np.log(v / v.sum(axis=1, keepdims=True))
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite CSP features.")
    return out


def lda_model():
    """Return the shrinkage LDA used in the baseline."""
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def model_prediction(features, y, train_idx, test_idx):
    """Fit LDA on training trials and predict the held-out trials."""
    train = np.asarray(train_idx, dtype=int)
    test = np.asarray(test_idx, dtype=int)
    fit = lda_model().fit(features[train], y[train])
    if tuple(fit.classes_) != (-1, 1):
        raise ValueError("Expected class labels -1 and +1.")
    pred = fit.predict(features[test]).astype(np.int8)
    score = np.asarray(fit.decision_function(features[test]), dtype=float)
    return pred, score


def fold_metric(ytest, pred, score):
    """Summarize classification performance for one held-out fold."""
    cm = confusion_matrix(ytest, pred, labels=[-1, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(ytest, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(ytest, pred)),
        "roc_auc": (
            float(roc_auc_score(ytest, score)) if len(np.unique(ytest)) == 2 else None
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_test": int(len(ytest)),
    }


def orthonormal_basis(W):
    """Return an orthonormal basis for the filter columns."""
    return np.linalg.qr(W, mode="reduced")[0]


def subspace_overlap(W1, W2):
    """Normalized overlap of the two column spaces."""
    if W1.shape != W2.shape:
        raise ValueError("Subspaces must have matching dimensions.")
    Q1 = orthonormal_basis(W1)
    Q2 = orthonormal_basis(W2)
    out = float(np.linalg.norm(Q1.T @ Q2, ord="fro") ** 2 / W1.shape[1])
    return float(np.clip(out, 0.0, 1.0))


def run_nested_for_rate(root, splits, flag_table, source_rate):
    """Compare CSP and log-variance with nested cross-validation."""
    rows = []
    pred_rows = []
    model_rows = []
    for subject in tqdm(
        SUBJECTS, desc=f"CSP baseline ({source_rate} Hz)", unit="subject"
    ):
        X, y, flags = load_subject(root, flag_table, subject, source_rate)
        R, logvar = covariances_once(X)
        for outer in splits["subjects"][subject]["outer"]:
            outer_fold = int(outer["outer_fold"])
            train = np.asarray(outer["train_indices"], int)
            test = np.asarray(outer["test_indices"], int)
            if not (np.bincount((y[train] == 1).astype(int)).tolist() == [80, 80]):
                raise ValueError("Expected 80 training trials per class.")
            if not (np.bincount((y[test] == 1).astype(int)).tolist() == [20, 20]):
                raise ValueError("Expected 20 test trials per class.")
            inner_scores = {}
            for pairs in PAIR_GRID:
                scores = []
                for inner in outer["inner"]:
                    inner_train = np.asarray(inner["train_indices"], int)
                    validation = np.asarray(inner["validation_indices"], int)
                    W = fit_csp(R, y, inner_train, pairs)
                    csp_values = csp_features(R, W)
                    pred, dec = model_prediction(csp_values, y, inner_train, validation)
                    scores.append(float(balanced_accuracy_score(y[validation], pred)))
                inner_scores[int(pairs)] = float(np.mean(scores))
            chosen = sorted(PAIR_GRID, key=lambda n: (-inner_scores[n], n))[0]
            W, effective_rank = fit_csp(R, y, train, chosen, return_rank=True)
            csp_values = csp_features(R, W)
            model_rows.append(
                {
                    "subject": subject,
                    "source_rate_hz": source_rate,
                    "outer_fold": outer_fold,
                    "n_pairs_chosen": int(chosen),
                    "csp_effective_rank": int(effective_rank),
                    "inner_mean_bacc_pairs_1": inner_scores[1],
                    "inner_mean_bacc_pairs_2": inner_scores[2],
                    "inner_mean_bacc_pairs_3": inner_scores[3],
                    "n_train": len(train),
                    "n_test": len(test),
                }
            )
            for method, features in [("CSP_LDA", csp_values), ("LOGVAR_LDA", logvar)]:
                pred, dec = model_prediction(features, y, train, test)
                metric = fold_metric(y[test], pred, dec)
                rows.append(
                    {
                        "subject": subject,
                        "recording_type": "human" if subject in HUMAN else "synthetic",
                        "source_rate_hz": source_rate,
                        "analysis_rate_hz": ANALYSIS_FS,
                        "outer_fold": outer_fold,
                        "method": method,
                        "n_pairs": int(chosen) if method == "CSP_LDA" else None,
                        "n_train": len(train),
                        **metric,
                    }
                )
                for j, trial in enumerate(test):
                    pred_rows.append(
                        {
                            "subject": subject,
                            "recording_type": (
                                "human" if subject in HUMAN else "synthetic"
                            ),
                            "source_rate_hz": source_rate,
                            "outer_fold": outer_fold,
                            "method": method,
                            "trial_id": int(trial),
                            "y_true": int(y[trial]),
                            "y_pred": int(pred[j]),
                            "decision_score": float(dec[j]),
                            "artifact_flag": bool(flags[trial]),
                        }
                    )
        del X, R, logvar, y, flags
        gc.collect()
    folds = (
        pd.DataFrame(rows)
        .sort_values(["source_rate_hz", "subject", "outer_fold", "method"])
        .reset_index(drop=True)
    )
    predictions = (
        pd.DataFrame(pred_rows)
        .sort_values(["source_rate_hz", "subject", "outer_fold", "method", "trial_id"])
        .reset_index(drop=True)
    )
    models = (
        pd.DataFrame(model_rows)
        .sort_values(["source_rate_hz", "subject", "outer_fold"])
        .reset_index(drop=True)
    )
    if predictions.duplicated(
        ["subject", "source_rate_hz", "method", "trial_id"]
    ).any():
        raise ValueError("A held-out trial occurs more than once.")
    return folds, predictions, models


def artifact_sensitivity(root, splits, flag_table, models_100, predictions_100):
    """Compare the baseline with and without flagged trials."""
    artifact_rows = []
    for subject in tqdm(HUMAN, desc="Artifact sensitivity", unit="subject"):
        X, y, flags = load_subject(root, flag_table, subject, 100)
        R, _ = covariances_once(X)
        for outer in splits["subjects"][subject]["outer"]:
            outer_fold = int(outer["outer_fold"])
            train = np.asarray(outer["train_indices"], int)
            test = np.asarray(outer["test_indices"], int)
            chosen = int(
                models_100.loc[
                    (models_100.subject == subject)
                    & (models_100.outer_fold == outer_fold),
                    "n_pairs_chosen",
                ].iloc[0]
            )
            tr_clean = train[~flags[train]]
            te_clean = test[~flags[test]]
            if not ((y[tr_clean] == -1).sum() >= 10 and (y[tr_clean] == 1).sum() >= 10):
                raise ValueError("Too few unflagged training trials per class.")
            W = fit_csp(R, y, tr_clean, chosen)
            csp_values = csp_features(R, W)
            pred, dec = model_prediction(csp_values, y, tr_clean, test)
            metric = fold_metric(y[test], pred, dec)
            artifact_rows.append(
                {
                    "subject": subject,
                    "outer_fold": outer_fold,
                    "method": "CSP_LDA",
                    "comparison": "exclude_flagged_training_only",
                    "n_training_removed": int(flags[train].sum()),
                    "n_test_removed": 0,
                    "n_evaluated": len(test),
                    "balanced_accuracy": metric["balanced_accuracy"],
                }
            )
            orig = (
                predictions_100[
                    (predictions_100.subject == subject)
                    & (predictions_100.outer_fold == outer_fold)
                    & (predictions_100.method == "CSP_LDA")
                ]
                .set_index("trial_id")
                .loc[test]
            )
            if not (np.array_equal(orig.y_true.to_numpy(dtype=np.int8), y[test])):
                raise ValueError("Saved predictions do not match the test labels.")
            if len(te_clean) > 0 and len(np.unique(y[te_clean])) == 2:
                old_pred = orig.loc[te_clean, "y_pred"].to_numpy(dtype=np.int8)
                artifact_rows.append(
                    {
                        "subject": subject,
                        "outer_fold": outer_fold,
                        "method": "CSP_LDA",
                        "comparison": "original_model_unflagged_test_subset",
                        "n_training_removed": 0,
                        "n_test_removed": int(flags[test].sum()),
                        "n_evaluated": len(te_clean),
                        "balanced_accuracy": float(
                            balanced_accuracy_score(y[te_clean], old_pred)
                        ),
                    }
                )
            else:
                artifact_rows.append(
                    {
                        "subject": subject,
                        "outer_fold": outer_fold,
                        "method": "CSP_LDA",
                        "comparison": "original_model_unflagged_test_subset",
                        "n_training_removed": 0,
                        "n_test_removed": int(flags[test].sum()),
                        "n_evaluated": len(te_clean),
                        "balanced_accuracy": None,
                    }
                )
        del X, R
        gc.collect()
    artifact_results = (
        pd.DataFrame(artifact_rows)
        .sort_values(["subject", "outer_fold", "comparison"])
        .reset_index(drop=True)
    )
    return artifact_results


def calibration_curves(root, splits, flag_table):
    """Measure accuracy and subspace overlap at each calibration size."""
    calibration_rows = []
    calibration_registry = {
        "source_rate_for_subset_selection_hz": 100,
        "purpose": "Class-balanced outer-training subsets for matched CSP comparisons",
        "base_seed": BASE_SEED,
        "class_counts_per_subset": list(CAL_K),
        "repeats_below_80": CAL_REPEATS,
        "subjects": {},
    }
    for subject in tqdm(HUMAN, desc="Calibration sensitivity", unit="subject"):
        X, y, _ = load_subject(root, flag_table, subject, 100)
        R, _ = covariances_once(X)
        calibration_registry["subjects"][subject] = {}
        for outer in splits["subjects"][subject]["outer"]:
            outer_fold = int(outer["outer_fold"])
            train = np.asarray(outer["train_indices"], int)
            test = np.asarray(outer["test_indices"], int)
            neg = np.sort(train[y[train] == -1])
            pos = np.sort(train[y[train] == 1])
            if not (len(neg) == 80 and len(pos) == 80):
                raise ValueError("Expected 80 training trials per class.")
            W_full = fit_csp(R, y, train, n_pairs=2)
            P_full = spatial_patterns(R, y, train, W_full)
            calibration_registry["subjects"][subject][str(outer_fold)] = {}
            for k in CAL_K:
                calibration_registry["subjects"][subject][str(outer_fold)][str(k)] = []
                for rep in range(1 if k == 80 else CAL_REPEATS):
                    if k == 80:
                        subset = np.sort(train)
                    else:
                        rng = np.random.default_rng(
                            seed_for(subject, outer_fold, k, rep)
                        )
                        subset = np.sort(
                            np.r_[
                                rng.choice(neg, k, replace=False),
                                rng.choice(pos, k, replace=False),
                            ]
                        )
                    calibration_registry["subjects"][subject][str(outer_fold)][
                        str(k)
                    ].append({"repeat": rep, "train_indices": [int(i) for i in subset]})
                    W = fit_csp(R, y, subset, n_pairs=2)
                    feat = csp_features(R, W)
                    pred, score = model_prediction(feat, y, subset, test)
                    filter_agreement = subspace_overlap(W, W_full)
                    pattern_agreement = subspace_overlap(
                        spatial_patterns(R, y, subset, W), P_full
                    )
                    calibration_rows.append(
                        {
                            "subject": subject,
                            "outer_fold": outer_fold,
                            "k_per_class": k,
                            "n_train_total": 2 * k,
                            "repeat": rep,
                            "n_test": len(test),
                            "balanced_accuracy": float(
                                balanced_accuracy_score(y[test], pred)
                            ),
                            "subspace_overlap_to_full_train": filter_agreement,
                            "filter_subspace_overlap_to_full_train": filter_agreement,
                            "pattern_subspace_overlap_to_full_train": pattern_agreement,
                            "overlap_is_trivial_identity": bool(k == 80),
                            "subset_seed": (
                                None
                                if k == 80
                                else seed_for(subject, outer_fold, k, rep)
                            ),
                        }
                    )
        del X, R
        gc.collect()
    calibration = (
        pd.DataFrame(calibration_rows)
        .sort_values(["subject", "outer_fold", "k_per_class", "repeat"])
        .reset_index(drop=True)
    )
    return calibration, calibration_registry


def training_label_shuffle(root, splits, flag_table):
    """Estimate chance performance by shuffling only training labels."""
    null_rows = []
    for subject in tqdm(HUMAN, desc="Training-label shuffle", unit="subject"):
        X, y, _ = load_subject(root, flag_table, subject, 100)
        R, _ = covariances_once(X)
        for outer in splits["subjects"][subject]["outer"]:
            outer_fold = int(outer["outer_fold"])
            train = np.asarray(outer["train_indices"], int)
            test = np.asarray(outer["test_indices"], int)
            for perm in range(N_SHUFFLES):
                rg = np.random.default_rng(seed_for(subject, outer_fold, 900, perm))
                shuffled_labels = y.copy()
                shuffled_labels[train] = rg.permutation(y[train])
                W = fit_csp(R, shuffled_labels, train, n_pairs=2)
                csp_values = csp_features(R, W)
                model = lda_model().fit(csp_values[train], shuffled_labels[train])
                pred = np.asarray(model.predict(csp_values[test]), dtype=np.int8)
                null_rows.append(
                    {
                        "subject": subject,
                        "outer_fold": outer_fold,
                        "permutation": perm,
                        "balanced_accuracy": float(
                            balanced_accuracy_score(y[test], pred)
                        ),
                        "label_shuffle_scope": "outer_train_only",
                    }
                )
        del X, R
        gc.collect()
    shuffle_results = (
        pd.DataFrame(null_rows)
        .sort_values(["subject", "outer_fold", "permutation"])
        .reset_index(drop=True)
    )
    return shuffle_results


def summarize_baseline(folds, rates):
    """Summarize subject scores and compare the paired sampling rates."""
    subject_summary = folds.groupby(
        ["subject", "recording_type", "source_rate_hz", "method"], as_index=False
    ).agg(
        mean_outer_bacc=("balanced_accuracy", "mean"),
        std_outer_bacc=("balanced_accuracy", "std"),
        mean_outer_accuracy=("accuracy", "mean"),
        mean_outer_auc=("roc_auc", "mean"),
        n_folds=("outer_fold", "count"),
    )
    paired_summary = pd.DataFrame(
        columns=[
            "subject",
            "method",
            "bacc_100Hz",
            "bacc_1000Hz",
            "delta_1000_minus_100",
        ]
    )
    if 1000 in rates:
        rate_100 = subject_summary[subject_summary.source_rate_hz == 100]
        rate_1000 = subject_summary[subject_summary.source_rate_hz == 1000]
        paired = rate_100[["subject", "method", "mean_outer_bacc"]].merge(
            rate_1000[["subject", "method", "mean_outer_bacc"]],
            on=["subject", "method"],
            suffixes=("_100Hz", "_1000Hz"),
            validate="one_to_one",
        )
        paired_summary = paired.rename(
            columns={
                "mean_outer_bacc_100Hz": "bacc_100Hz",
                "mean_outer_bacc_1000Hz": "bacc_1000Hz",
            }
        )
        paired_summary["delta_1000_minus_100"] = (
            paired_summary.bacc_1000Hz - paired_summary.bacc_100Hz
        )
    return subject_summary, paired_summary


def _json_safe_optional_float(value):
    if value is None:
        return None
    v = float(value)
    return v if np.isfinite(v) else None


def prepare_fold_features(root, splits, flag_table, subject, rate):
    """Fit two CSP pairs separately within each training fold."""
    X, y, _ = load_subject(root, flag_table, subject, rate)
    R, _ = covariances_once(X)
    data = {
        k: []
        for k in (
            "outer_X_train",
            "outer_X_test",
            "outer_y_train",
            "outer_y_test",
            "outer_train_ids",
            "outer_test_ids",
            "inner_X_train",
            "inner_X_val",
            "inner_y_train",
            "inner_y_val",
        )
    }
    for fold in splits["subjects"][subject]["outer"]:
        train = np.asarray(fold["train_indices"], int)
        test = np.asarray(fold["test_indices"], int)
        W = fit_csp(R, y, train, n_pairs=2)
        allfeat = csp_features(R, W)
        data["outer_X_train"].append(allfeat[train])
        data["outer_X_test"].append(allfeat[test])
        data["outer_y_train"].append(y[train])
        data["outer_y_test"].append(y[test])
        data["outer_train_ids"].append(train)
        data["outer_test_ids"].append(test)
        inner_xtr = []
        inner_xva = []
        inner_ytr = []
        inner_yva = []
        for inner in fold["inner"]:
            inner_train = np.asarray(inner["train_indices"], int)
            validation = np.asarray(inner["validation_indices"], int)
            if np.intersect1d(inner_train, validation).size:
                raise ValueError("Inner training and validation overlap.")
            if np.intersect1d(test, np.r_[inner_train, validation]).size:
                raise ValueError("Outer test trials appear in inner folds.")
            wi = fit_csp(R, y, inner_train, n_pairs=2)
            fi = csp_features(R, wi)
            inner_xtr.append(fi[inner_train])
            inner_xva.append(fi[validation])
            inner_ytr.append(y[inner_train])
            inner_yva.append(y[validation])
        data["inner_X_train"].append(inner_xtr)
        data["inner_X_val"].append(inner_xva)
        data["inner_y_train"].append(inner_ytr)
        data["inner_y_val"].append(inner_yva)
    data = {k: np.asarray(v) for k, v in data.items()}
    if not np.isfinite(data["outer_X_train"]).all():
        raise ValueError("Nonfinite outer-training features.")
    for fold in range(5):
        if np.intersect1d(
            data["outer_train_ids"][fold], data["outer_test_ids"][fold]
        ).size:
            raise ValueError("Outer training and test trials overlap.")
    return data


def evaluate_classifier(subject, rate, name, features):
    """Select a classifier variant on inner folds and evaluate on outer folds."""
    rows = []
    predictions = []
    inner_rows = []
    for outer_fold in range(5):
        means = []
        for variant in (0, 1):
            scores = []
            for inner_fold in range(4):
                seed = seed_for(
                    subject,
                    outer_fold,
                    730 + CLASSIFIERS.index(name),
                    variant,
                    inner_fold,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    est, shift = fit_xy(
                        name,
                        variant,
                        features["inner_X_train"][outer_fold, inner_fold],
                        features["inner_y_train"][outer_fold, inner_fold],
                        seed,
                    )
                    pred = predict_xy(
                        est, shift, features["inner_X_val"][outer_fold, inner_fold]
                    )
                scores.append(
                    float(
                        balanced_accuracy_score(
                            features["inner_y_val"][outer_fold, inner_fold], pred
                        )
                    )
                )
            mean = float(np.mean(scores))
            means.append(mean)
            inner_rows.append(
                dict(
                    subject=subject,
                    recording_type="human" if subject in HUMAN else "synthetic",
                    source_rate_hz=rate,
                    outer_fold=outer_fold,
                    method=name,
                    variant=variant,
                    inner_mean_bacc=mean,
                )
            )
        chosen = int(np.argmax(means))  # ties -> simpler preset variant 0
        seed = seed_for(subject, outer_fold, 730 + CLASSIFIERS.index(name), chosen)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            est, shift = fit_xy(
                name,
                chosen,
                features["outer_X_train"][outer_fold],
                features["outer_y_train"][outer_fold],
                seed,
            )
            predictions_for_fold = predict_xy(
                est, shift, features["outer_X_test"][outer_fold]
            )
            score = score_xy(est, shift, features["outer_X_test"][outer_fold])
        metrics = output_metrics(
            features["outer_y_test"][outer_fold], predictions_for_fold, score
        )
        metrics["roc_auc"] = _json_safe_optional_float(metrics["roc_auc"])
        rows.append(
            dict(
                subject=subject,
                recording_type="human" if subject in HUMAN else "synthetic",
                source_rate_hz=rate,
                outer_fold=outer_fold,
                method=name,
                tier="primary" if name in PRIMARY else "exploratory",
                fixed_csp_pairs=2,
                n_train=160,
                n_test=40,
                chosen_variant=chosen,
                inner_bacc_variant0=means[0],
                inner_bacc_variant1=means[1],
                **metrics,
            )
        )
        for j, trial_id in enumerate(features["outer_test_ids"][outer_fold]):
            predictions.append(
                dict(
                    subject=subject,
                    source_rate_hz=rate,
                    method=name,
                    outer_fold=outer_fold,
                    trial_id=int(trial_id),
                    y_true=int(features["outer_y_test"][outer_fold, j]),
                    y_pred=int(predictions_for_fold[j]),
                    score=float(score[j]) if np.isfinite(score[j]) else None,
                )
            )
    if sorted(q["trial_id"] for q in predictions) != list(range(200)):
        raise ValueError("Incomplete held-out trial coverage.")
    return {
        "subject": subject,
        "rate": rate,
        "method": name,
        "fold_metrics": rows,
        "predictions": predictions,
        "inner_selection": inner_rows,
    }


def benchmark_subject(root, splits, flag_table, subject, rate, classifiers=CLASSIFIERS):
    """Evaluate classifiers on fixed CSP features for one subject and rate."""
    features = prepare_fold_features(root, splits, flag_table, subject, rate)
    rows, predictions, selection = [], [], []
    for name in tqdm(
        classifiers, desc=f"{subject}, {rate} Hz", unit="model", leave=False
    ):
        result = evaluate_classifier(subject, rate, name, features)
        rows.extend(result["fold_metrics"])
        predictions.extend(result["predictions"])
        selection.extend(result["inner_selection"])
    return pd.DataFrame(rows), pd.DataFrame(predictions), pd.DataFrame(selection)


def summarize_benchmark(folds):
    """Average held-out fold scores by participant and classifier."""
    return folds.groupby(
        ["subject", "recording_type", "source_rate_hz", "method", "tier"],
        as_index=False,
    ).agg(
        mean_outer_bacc=("balanced_accuracy", "mean"),
        mean_outer_auc=(
            "roc_auc",
            lambda values: (
                values.mean() if len(values) == 5 and values.notna().all() else np.nan
            ),
        ),
        std_outer_bacc=("balanced_accuracy", "std"),
        n_folds=("outer_fold", "count"),
    )


def diagnostic_metrics(predictions, fold_metrics, subject_summary):
    """Calculate fold and participant metrics from held-out predictions."""
    subject_metrics = []
    fold_details = []
    groups = predictions.groupby(["source_rate_hz", "subject", "method"], sort=False)
    for (rate, subject, model), df in tqdm(
        groups, total=groups.ngroups, desc="Held-out metrics", unit="model"
    ):
        df = df.sort_values("trial_id")
        if not (
            len(df) == 200 and np.array_equal(df.trial_id.to_numpy(), np.arange(200))
        ):
            raise ValueError("Expected all 200 held-out trials once per classifier.")
        labels = df.y_true.to_numpy(dtype=int)
        predicted_labels = df.y_pred.to_numpy(dtype=int)
        if np.sum(labels == -1) != 100 or np.sum(labels == 1) != 100:
            raise ValueError("Expected 100 held-out trials per class.")
        tn, fp, fn, tp = map(
            int, confusion_matrix(labels, predicted_labels, labels=[-1, 1]).ravel()
        )
        n_total = tn + fp + fn + tp
        if n_total != 200:
            raise ValueError("Predictions must use labels -1 and +1.")
        fold_roc = []
        fold_ap = []
        for fold, small in df.groupby("outer_fold", sort=True):
            if len(small) != 40:
                raise ValueError("Expected 40 held-out trials per outer fold.")
            test_labels = small.y_true.to_numpy(dtype=int)
            pred = small.y_pred.to_numpy(dtype=int)
            scores = small.score.to_numpy(dtype=float)
            fold_tn, fold_fp, fold_fn, fold_tp = map(
                int, confusion_matrix(test_labels, pred, labels=[-1, 1]).ravel()
            )
            is_valid = bool(np.isfinite(scores).all())
            fold_auc = (
                float(roc_auc_score(test_labels == 1, scores)) if is_valid else np.nan
            )
            fold_average_precision = (
                float(average_precision_score(test_labels == 1, scores))
                if is_valid
                else np.nan
            )
            if is_valid:
                fold_roc.append(fold_auc)
                fold_ap.append(fold_average_precision)
            stored = fold_metrics.loc[
                (fold_metrics.source_rate_hz == rate)
                & (fold_metrics.subject == subject)
                & (fold_metrics.method == model)
                & (fold_metrics.outer_fold == fold)
            ]
            if len(stored) != 1:
                raise ValueError("Missing or duplicate fold metrics.")
            if not (
                (fold_tn, fold_fp, fold_fn, fold_tp)
                == tuple(int(stored.iloc[0][k]) for k in ("tn", "fp", "fn", "tp"))
            ):
                raise ValueError("Stored confusion counts differ from predictions.")
            if not (
                np.isclose(
                    accuracy_score(test_labels, pred),
                    float(stored.iloc[0].accuracy),
                    atol=1e-12,
                )
            ):
                raise ValueError("Saved scores do not match the held-out predictions.")
            if not (
                np.isclose(
                    balanced_accuracy_score(test_labels, pred),
                    float(stored.iloc[0].balanced_accuracy),
                    atol=1e-12,
                )
            ):
                raise ValueError("Saved scores do not match the held-out predictions.")
            if is_valid:
                if not (
                    np.isclose(fold_auc, float(stored.iloc[0].roc_auc), atol=1e-10)
                ):
                    raise ValueError(
                        "Saved scores do not match the held-out predictions."
                    )
            fold_details.append(
                dict(
                    rate_hz=int(rate),
                    subject=subject,
                    method=model,
                    outer_fold=int(fold),
                    recording_type="human" if subject in HUMAN else "synthetic",
                    n_test=len(small),
                    tn=fold_tn,
                    fp=fold_fp,
                    fn=fold_fn,
                    tp=fold_tp,
                    accuracy=float(accuracy_score(test_labels, pred)),
                    balanced_accuracy=float(balanced_accuracy_score(test_labels, pred)),
                    sensitivity=float(
                        recall_score(test_labels, pred, pos_label=1, zero_division=0)
                    ),
                    specificity=float(fold_tn / (fold_tn + fold_fp)),
                    precision=float(
                        precision_score(test_labels, pred, pos_label=1, zero_division=0)
                    ),
                    f1=float(f1_score(test_labels, pred, pos_label=1, zero_division=0)),
                    mcc=float(matthews_corrcoef(test_labels, pred)),
                    kappa=float(cohen_kappa_score(test_labels, pred)),
                    roc_auc=fold_auc,
                    average_precision=fold_average_precision,
                    has_continuous_scores=is_valid,
                )
            )
        if df.outer_fold.nunique() != 5:
            raise ValueError("Expected five outer folds.")
        bacc = float(balanced_accuracy_score(labels, predicted_labels))
        if not (
            np.isclose(
                bacc,
                subject_summary.loc[
                    (subject_summary.subject == subject)
                    & (subject_summary.method == model)
                    & (subject_summary.source_rate_hz == rate),
                    "mean_outer_bacc",
                ].item(),
                atol=1e-12,
            )
        ):
            raise ValueError("Saved scores do not match the held-out predictions.")
        subject_metrics.append(
            dict(
                rate_hz=int(rate),
                subject=subject,
                method=model,
                recording_type="human" if subject in HUMAN else "synthetic",
                tier="PRIMARY" if model in PRIMARY else "EXPLORATORY",
                n_trials=n_total,
                n_negative=100,
                n_positive=100,
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
                accuracy=float(accuracy_score(labels, predicted_labels)),
                balanced_accuracy=bacc,
                sensitivity=float(
                    recall_score(labels, predicted_labels, pos_label=1, zero_division=0)
                ),
                specificity=float(tn / (tn + fp)),
                precision=float(
                    precision_score(
                        labels, predicted_labels, pos_label=1, zero_division=0
                    )
                ),
                negative_predictive_value=(
                    float(tn / (tn + fn)) if tn + fn > 0 else np.nan
                ),
                f1=float(
                    f1_score(labels, predicted_labels, pos_label=1, zero_division=0)
                ),
                macro_f1=float(
                    f1_score(
                        labels,
                        predicted_labels,
                        labels=[-1, 1],
                        average="macro",
                        zero_division=0,
                    )
                ),
                mcc=float(matthews_corrcoef(labels, predicted_labels)),
                cohen_kappa=float(cohen_kappa_score(labels, predicted_labels)),
                false_positive_rate=float(fp / (tn + fp)),
                false_negative_rate=float(fn / (fn + tp)),
                false_discovery_rate=float(fp / (tp + fp)) if tp + fp > 0 else np.nan,
                roc_auc=float(np.mean(fold_roc)) if len(fold_roc) == 5 else np.nan,
                average_precision=(
                    float(np.mean(fold_ap)) if len(fold_ap) == 5 else np.nan
                ),
                n_auc_folds=len(fold_roc),
                n_outer_folds=5,
            )
        )
    subject_metrics = (
        pd.DataFrame(subject_metrics)
        .sort_values(["rate_hz", "method", "subject"])
        .reset_index(drop=True)
    )
    fold_details = (
        pd.DataFrame(fold_details)
        .sort_values(["rate_hz", "method", "subject", "outer_fold"])
        .reset_index(drop=True)
    )
    human_summary = (
        subject_metrics.query("recording_type == 'human'")
        .groupby(["rate_hz", "method"], as_index=False)
        .agg(
            n_subjects=("subject", "nunique"),
            accuracy=("accuracy", "mean"),
            balanced_accuracy=("balanced_accuracy", "mean"),
            between_subject_sd_bacc=("balanced_accuracy", "std"),
            sensitivity=("sensitivity", "mean"),
            specificity=("specificity", "mean"),
            precision=("precision", "mean"),
            negative_predictive_value=("negative_predictive_value", "mean"),
            f1=("f1", "mean"),
            macro_f1=("macro_f1", "mean"),
            mcc=("mcc", "mean"),
            cohen_kappa=("cohen_kappa", "mean"),
            roc_auc=("roc_auc", "mean"),
            average_precision=("average_precision", "mean"),
            n_complete_auc_subjects=("n_auc_folds", lambda x: int((x == 5).sum())),
        )
    )
    synthetic_summary = (
        subject_metrics.query("recording_type == 'synthetic'")
        .groupby(["rate_hz", "method"], as_index=False)
        .agg(
            n_subjects=("subject", "nunique"),
            balanced_accuracy=("balanced_accuracy", "mean"),
            f1=("f1", "mean"),
            mcc=("mcc", "mean"),
            roc_auc=("roc_auc", "mean"),
            average_precision=("average_precision", "mean"),
        )
    )
    human_summary["tier"] = np.where(
        human_summary.method.isin(PRIMARY), "PRIMARY", "EXPLORATORY"
    )
    return subject_metrics, fold_details, human_summary, synthetic_summary


def diagnostic_views(subject_metrics, human_summary, synthetic_summary, rates):
    """Combine human and artificial summaries for each sampling rate."""
    subjects = HUMAN + SYNTHETIC
    views = {}
    for rate in rates:
        human = human_summary[human_summary.rate_hz == rate].copy()
        synth = synthetic_summary[synthetic_summary.rate_hz == rate].copy()
        view = human.merge(
            synth[["method", "balanced_accuracy", "f1", "mcc"]],
            on="method",
            suffixes=("_human", "_synthetic"),
            validate="one_to_one",
        )
        by_subject = subject_metrics[subject_metrics.rate_hz == rate].pivot(
            index="method", columns="subject", values="balanced_accuracy"
        )
        for sid in subjects:
            view[f"{sid}_bacc"] = view.method.map(by_subject[sid])
        view = view.sort_values(
            ["balanced_accuracy_human", "method"], ascending=[False, True]
        ).reset_index(drop=True)
        view.insert(0, "descriptive_rank", np.arange(1, len(view) + 1))
        if not (len(view) == 30 and view.method.nunique() == 30):
            raise ValueError("Expected results for all 30 classifiers.")
        views[int(rate)] = view
    return views
