"""Robust and stationary common spatial patterns in the 59-channel CAR space."""

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import eigh, null_space
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from BCI_MI_Data_Prep import N_CHANNELS, SUBJECTS
from BCI_MI_Preprocessing import HUMAN_SUBJECTS
from BCI_MI_Classifier_Registry import CLASSIFIERS, fit_xy, predict_xy, score_xy

METHODS = (
    "CLASSICAL_CSP_CONTROL",
    "HUBER_TRIAL_CSP",
    "MOM_GEOMEDIAN_CSP",
    "STATIONARY_PENALTY_CSP",
    "HUBER_STATIONARY_CSP",
)
STATIONARY_METHODS = ("STATIONARY_PENALTY_CSP", "HUBER_STATIONARY_CSP")
ROBUST_METHODS = ("HUBER_TRIAL_CSP", "MOM_GEOMEDIAN_CSP", "HUBER_STATIONARY_CSP")

SEED = 20261120
FS = 100
HUMAN = tuple(s for s in SUBJECTS if s in HUMAN_SUBJECTS)
ALPHA_GRID = (0.0, 0.1, 1.0)
DEFAULT_ALPHA = 0.1
PAIRS = 2
N_TIME = 300
RANK_RTOL = 1e-12
HUBER_C = 1.5
HUBER_ITER = 5
GEOMOM_BLOCKS = 5
GEOMOM_EPS_FRACTION = 1e-3
GEOMOM_MAXITER = 400
GEOMOM_RTOL = 1e-9

LOW_SIZES = (10, 20, 40, 60, 80)
LOW_MODELS = ("SHRINK_LDA", "SVM_LINEAR")
NULL_REPS = 5
STRESS_REPS = 3
STRESS_STRENGTHS = (0.25, 0.75)

Q = np.asarray(null_space(np.ones((1, N_CHANNELS))), dtype=np.float64)

REPORT_COLUMNS = (
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "negative_predictive_value",
    "false_positive_rate",
    "false_negative_rate",
    "false_discovery_rate",
    "f1",
    "macro_f1",
    "mcc",
    "cohens_kappa",
    "roc_auc",
    "average_precision",
    "score_coverage",
)


def _sym(mat):
    return 0.5 * (mat + mat.T)


def trial_covariances(x):
    """Compute trace-normalized CAR trial covariances from filtered EEG."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (N_CHANNELS, N_TIME) or not np.isfinite(x).all():
        raise ValueError("Expected finite EEG array of shape [n, 59, 300]")
    x = x - x.mean(axis=2, keepdims=True)
    x = x - x.mean(axis=1, keepdims=True)
    r = np.matmul(x, x.transpose(0, 2, 1)) / N_TIME
    r = 0.5 * (r + r.transpose(0, 2, 1))
    tr = np.trace(r, axis1=1, axis2=2)
    if np.any(tr < 1e-20):
        raise ValueError("Nonpositive trial covariance trace")
    return r / tr[:, None, None]


def _huber_location(x, cutoff=HUBER_C, iterations=HUBER_ITER):
    """Estimate a Huber-weighted mean of PSD trial covariances."""
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=0)
    for _ in range(iterations):
        dist = np.linalg.norm((x - mu).reshape(len(x), -1), axis=1)
        scale = max(float(np.median(dist)), 1e-12)
        weights = np.minimum(1.0, cutoff * scale / np.maximum(dist, 1e-12))
        mu = np.einsum("n,nij->ij", weights, x, optimize=True) / float(weights.sum())
    return _sym(mu)


def _geometric_mom_location(x, ids, seed=SEED):
    """Estimate the smoothed Frobenius geometric median of five block means."""
    x = np.asarray(x, dtype=np.float64)
    ids = np.asarray(ids, dtype=int)
    if x.ndim != 3 or x.shape[1:] != (N_CHANNELS, N_CHANNELS) or len(x) != len(ids):
        raise ValueError("Expected aligned 59-channel trial covariances and indices")
    if (
        len(x) < GEOMOM_BLOCKS
        or len(np.unique(ids)) != len(ids)
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "At least five finite, uniquely indexed training trials are required"
        )

    rng = np.random.default_rng(seed + 1009 * int(np.sum(ids)) + 917 * len(ids))
    batches = np.array_split(rng.permutation(len(x)), GEOMOM_BLOCKS)
    blocks = np.stack([_sym(x[b].mean(axis=0)) for b in batches])

    diff = (blocks[:, None] - blocks[None, :]).reshape(GEOMOM_BLOCKS, GEOMOM_BLOCKS, -1)
    distances = np.linalg.norm(diff, axis=-1)
    positives = distances[np.triu_indices(GEOMOM_BLOCKS, 1)]
    spread = (
        float(np.median(positives[positives > 1e-14]))
        if np.any(positives > 1e-14)
        else 0.0
    )
    if spread == 0.0:
        return _sym(blocks.mean(axis=0))

    eps = max(GEOMOM_EPS_FRACTION * spread, 1e-14)
    center = blocks.mean(axis=0)
    for _ in range(GEOMOM_MAXITER):
        dist = np.linalg.norm((blocks - center).reshape(GEOMOM_BLOCKS, -1), axis=1)
        weights = 1.0 / np.sqrt(dist * dist + eps * eps)
        weights /= weights.sum()
        updated = np.einsum("b,bij->ij", weights, blocks, optimize=True)
        step = float(np.linalg.norm(updated - center, ord="fro"))
        denom = max(float(np.linalg.norm(center, ord="fro")), 1e-8)
        center = updated
        if step <= GEOMOM_RTOL * denom:
            break
    else:
        raise ArithmeticError("Geometric median-of-means did not converge")

    center = _sym(center)
    if not np.isfinite(center).all() or np.linalg.eigvalsh(center)[0] < -1e-10:
        raise ArithmeticError("Geometric median-of-means estimate is not finite PSD")
    mean_trace = float(np.mean([np.trace(b) for b in blocks]))
    if abs(float(np.trace(center)) - mean_trace) > 1e-10:
        raise ArithmeticError("Geometric median-of-means did not preserve trace")
    return center


def _location(x, ids, kind):
    if kind == "standard":
        return _sym(np.mean(x, axis=0))
    if kind == "huber":
        return _huber_location(x)
    if kind == "geomedian":
        return _geometric_mom_location(x, ids)
    raise KeyError(kind)


def class_covariances(r, y, train_indices, kind="standard"):
    """Estimate classwise training covariances with sorted trial indices."""
    r = np.asarray(r, dtype=np.float64)
    y = np.asarray(y)
    ids = np.asarray(train_indices, dtype=int)
    if r.ndim != 3 or r.shape[1:] != (N_CHANNELS, N_CHANNELS) or r.shape[0] != len(y):
        raise ValueError("Covariances must have shape [n, 59, 59]")
    if not np.isfinite(r).all() or len(ids) == 0 or len(ids) != len(np.unique(ids)):
        raise ValueError("Invalid trial covariances or training indices")
    if ids.min() < 0 or ids.max() >= len(y) or not np.isin(y[ids], (-1, 1)).all():
        raise ValueError("Invalid training indices or class labels")

    parts = {}
    for cls in (1, -1):
        ix = np.sort(ids[y[ids] == cls])
        if len(ix) < 10:
            raise ValueError("At least 10 training trials per class are required")
        parts[cls] = (ix, _location(r[ix], ix, kind))
    return parts


def stationarity_penalty(r, parts, kind="standard"):
    """Build the trace-scaled PSD penalty from early and late training halves."""
    penalty = np.zeros((N_CHANNELS - 1, N_CHANNELS - 1), dtype=np.float64)
    for cls in (1, -1):
        ix, center = parts[cls]
        for half in np.array_split(ix, 2):
            loc = _location(r[half], half, kind)
            diff = _sym(Q.T @ (loc - center) @ Q)
            penalty += diff @ diff
    penalty = _sym(penalty / 4.0)
    ref_trace = float(np.trace(parts[1][1] + parts[-1][1]))
    pen_trace = float(np.trace(penalty))
    if pen_trace <= 1e-16:
        return np.zeros_like(penalty)
    return penalty * ref_trace / pen_trace


def _solve_csp(cpos, cneg, penalty=None, alpha=0.0):
    """Solve the penalized generalized eigenproblem in the 58D CAR subspace."""
    a = _sym(Q.T @ cpos @ Q)
    b = _sym(Q.T @ cneg @ Q)
    p = np.zeros_like(a) if penalty is None else _sym(penalty)
    total = _sym(a + b + float(alpha) * p)
    ev, U = eigh(total, check_finite=True)
    if ev[-1] <= 0.0:
        raise ValueError("Nonpositive total covariance")
    keep = ev > RANK_RTOL * ev[-1]
    rank = int(keep.sum())
    if rank < 2 * PAIRS:
        raise ValueError("Insufficient CAR spatial rank")
    whiten = U[:, keep] / np.sqrt(ev[keep])[None, :]

    cols = []
    for cov in (a, b):
        projected = _sym(whiten.T @ cov @ whiten)
        _, vecs = eigh(projected, check_finite=True)
        cols.append(Q @ whiten @ vecs[:, -PAIRS:][:, ::-1])
    W = np.column_stack(cols)
    for j in range(W.shape[1]):
        if W[int(np.argmax(np.abs(W[:, j]))), j] < 0.0:
            W[:, j] *= -1.0
    if not np.isfinite(W).all() or np.max(np.abs(W.sum(axis=0))) > 1e-8:
        raise ArithmeticError("CSP zero-sum CAR constraint failed")
    return W, rank


def regularization_grid(method):
    """Return candidate stationarity penalty weights for a method."""
    if method not in METHODS:
        raise KeyError(method)
    return ALPHA_GRID if method in STATIONARY_METHODS else (0.0,)


def fit_robust_csp(r, y, train_indices, method, alpha=None):
    """Fit four 59-channel spatial filters using only the training trials."""
    if method not in METHODS:
        raise KeyError(method)
    if alpha is None:
        alpha = DEFAULT_ALPHA if method in STATIONARY_METHODS else 0.0
    alpha = float(alpha)
    if alpha not in regularization_grid(method):
        raise ValueError("Alpha is outside the candidate grid for this method")

    if method in ("HUBER_TRIAL_CSP", "HUBER_STATIONARY_CSP"):
        kind = "huber"
    elif method == "MOM_GEOMEDIAN_CSP":
        kind = "geomedian"
    else:
        kind = "standard"

    parts = class_covariances(r, y, train_indices, kind=kind)
    penalty = (
        stationarity_penalty(np.asarray(r, dtype=np.float64), parts, kind)
        if method in STATIONARY_METHODS
        else None
    )
    W, rank = _solve_csp(parts[1][1], parts[-1][1], penalty=penalty, alpha=alpha)
    meta = {
        "method": method,
        "alpha": alpha,
        "class_estimator": kind,
        "effective_rank": int(rank),
        "n_train": int(len(train_indices)),
        "stationarity_penalty_trace": (
            float(np.trace(penalty)) if penalty is not None else 0.0
        ),
        "feature_reference": "59-channel CAR",
        "n_features": 2 * PAIRS,
    }
    return W, meta


def features_from_csp(r, W):
    """Compute four log-relative variance features from trial covariances."""
    r = np.asarray(r, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    if (
        r.ndim != 3
        or r.shape[1:] != (N_CHANNELS, N_CHANNELS)
        or W.shape != (N_CHANNELS, 4)
    ):
        raise ValueError("Expected covariances [n, 59, 59] and weights [59, 4]")
    if np.max(np.abs(W.sum(axis=0))) > 1e-8:
        raise ArithmeticError("CSP zero-sum CAR constraint failed")
    v = np.einsum("ci,ncd,di->ni", W, r, W, optimize=True)
    if np.min(v) < -1e-9:
        raise ArithmeticError("Negative projected covariance")
    v = np.maximum(v, 1e-14)
    return np.log(v / v.sum(axis=1, keepdims=True))


def contaminated_training_covariances(
    r, train_indices, seed, fraction=0.10, strength=0.75
):
    """Inject a rank-one CAR-consistent artifact into a training subset only."""
    ids = np.asarray(train_indices, dtype=int)
    if not (0.0 <= fraction <= 1.0) or not (0.0 <= strength <= 1.0):
        raise ValueError("Contamination parameters must lie in [0, 1]")
    r = np.asarray(r, dtype=np.float64)
    changed = r.copy()
    rng = np.random.default_rng(int(seed))
    count = max(1, int(round(len(ids) * fraction)))
    selected = rng.choice(ids, size=count, replace=False)

    v = np.zeros(N_CHANNELS, dtype=np.float64)
    affected = rng.choice(N_CHANNELS, 5, replace=False)
    v[affected] = rng.normal(size=5)
    v = v - v.mean()
    v = v / np.linalg.norm(v)
    artifact = np.outer(v, v)

    changed[selected] = (1.0 - strength) * changed[selected] + strength * artifact[
        None, :, :
    ]
    changed[selected] /= np.trace(changed[selected], axis1=1, axis2=2)[:, None, None]
    return changed, selected


def filter_subspace_overlap(W, V):
    """Compute mean squared canonical cosine between two spatial subspaces."""
    a, _ = np.linalg.qr(np.asarray(W, dtype=np.float64), mode="reduced")
    b, _ = np.linalg.qr(np.asarray(V, dtype=np.float64), mode="reduced")
    return float(np.linalg.norm(a.T @ b, ord="fro") ** 2 / min(a.shape[1], b.shape[1]))


def load_subject_covariances(root, subject, splits):
    """Read one 100 Hz recording and compute its trial covariances."""
    path = (
        Path(root)
        / "Results"
        / "N01"
        / "Cached Epochs"
        / f"N01_BCI_MI_Subject_{subject}_8-30Hz_CAR_100Hz.npz"
    )
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data["X"], dtype=np.float32)[:, :, 50:350].copy()
        y = np.asarray(data["y"], dtype=np.int8).copy()
        names = data["channel_names"].astype(str).copy()
        if (
            x.shape != (200, N_CHANNELS, N_TIME)
            or len(names) != N_CHANNELS
            or int(data["fs"][0]) != FS
        ):
            raise ValueError(f"Unexpected epoch dimensions or rate for {subject}")
        if not bool(data["car_applied"][0]) or tuple(data["filter_hz"]) != (8.0, 30.0):
            raise ValueError(f"Unexpected preprocessing metadata for {subject}")
        if tuple(data["task_names"]) != tuple(splits["subjects"][subject]["task_pair"]):
            raise ValueError(f"Task labels differ for {subject}")
    r = trial_covariances(x)
    if r.shape != (200, N_CHANNELS, N_CHANNELS) or not np.isfinite(r).all():
        raise ValueError(f"Invalid trial covariances for {subject}")
    if y.shape != (200,) or not np.isin(y, (-1, 1)).all():
        raise ValueError(f"Invalid trial labels for {subject}")
    return r, y, names


def _build_outer_feature(r, y, method, outer, fold):
    trials = []
    for alpha in regularization_grid(method):
        inner_feats = []
        vals = []
        for inner in fold["inner"]:
            tr = np.asarray(inner["train_indices"], dtype=int)
            va = np.asarray(inner["validation_indices"], dtype=int)
            w, _ = fit_robust_csp(r, y, tr, method, alpha)
            feats = features_from_csp(r, w).astype(np.float32)
            model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            model.fit(feats[tr], y[tr])
            yp = model.predict(feats[va])
            vals.append(float(balanced_accuracy_score(y[va], yp)))
            inner_feats.append(feats)
        trials.append(
            {
                "alpha": float(alpha),
                "score": float(np.mean(vals)),
                "inner_features": np.asarray(inner_feats, dtype=np.float32),
            }
        )

    # highest inner balanced accuracy, breaking ties by smallest alpha
    best = min(trials, key=lambda x: (-x["score"], x["alpha"]))
    tr = np.asarray(fold["train_indices"], dtype=int)
    w, fit_meta = fit_robust_csp(r, y, tr, method, best["alpha"])
    outer_features = features_from_csp(r, w).astype(np.float32)
    all_scores = {f"{t['alpha']:.12g}": float(t["score"]) for t in trials}
    info = dict(outer_fold=int(outer), inner_bacc_by_alpha=all_scores, **fit_meta)
    return outer_features, best["inner_features"], w, float(best["alpha"]), info


def build_robust_features(r, y, splits, subject, method):
    """Select stationarity penalties on inner folds and extract outer CSP features."""
    outer_features = np.zeros((5, 200, 4), dtype=np.float32)
    inner_features = np.zeros((5, 4, 200, 4), dtype=np.float32)
    weights = np.zeros((5, N_CHANNELS, 4), dtype=np.float64)
    alphas = np.zeros(5, dtype=np.float64)
    fold_metadata = []

    for outer, fold in enumerate(splits["subjects"][subject]["outer"]):
        ofeat, ifeat, w, alpha, meta = _build_outer_feature(r, y, method, outer, fold)
        outer_features[outer] = ofeat
        inner_features[outer] = ifeat
        weights[outer] = w
        alphas[outer] = alpha
        fold_metadata.append(meta)
    return outer_features, inner_features, weights, alphas, fold_metadata


def _finite_or_none(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _classifier_results(
    subject, method, classifier, y, splits, features, inner, alphas
):
    folds = []
    predictions = []
    selection = []
    recording_type = "human" if subject in HUMAN_SUBJECTS else "synthetic"
    for o, fold in enumerate(splits["subjects"][subject]["outer"]):
        scores = []
        for v in (0, 1):
            vals = []
            for it, rec in enumerate(fold["inner"]):
                tr = np.asarray(rec["train_indices"], dtype=int)
                va = np.asarray(rec["validation_indices"], dtype=int)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="X does not have valid feature names.*",
                        category=UserWarning,
                    )
                    est, shift = fit_xy(
                        classifier,
                        v,
                        inner[o, it, tr],
                        y[tr],
                        SEED + 1000 * o + 71 * it + v,
                    )
                    yp = predict_xy(est, shift, inner[o, it, va])
                vals.append(float(balanced_accuracy_score(y[va], yp)))
            scores.append(float(np.mean(vals)))

        variant = int(np.argmax(scores))
        tr = np.asarray(fold["train_indices"], dtype=int)
        te = np.asarray(fold["test_indices"], dtype=int)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names.*",
                category=UserWarning,
            )
            est, shift = fit_xy(
                classifier, variant, features[o, tr], y[tr], SEED + o + 101 * variant
            )
            yp = predict_xy(est, shift, features[o, te])
            sc = score_xy(est, shift, features[o, te])
        tn, fp, fn, tp = confusion_matrix(y[te], yp, labels=[-1, 1]).ravel()
        folds.append(
            dict(
                subject=subject,
                recording_type=recording_type,
                method=method,
                classifier=classifier,
                outer_fold=o,
                selected_alpha=float(alphas[o]),
                selected_variant=variant,
                inner_variant0_bacc=scores[0],
                inner_variant1_bacc=scores[1],
                balanced_accuracy=float(balanced_accuracy_score(y[te], yp)),
                accuracy=float(accuracy_score(y[te], yp)),
                tn=int(tn),
                fp=int(fp),
                fn=int(fn),
                tp=int(tp),
                n_train=160,
                n_test=40,
            )
        )
        selection.append(
            dict(
                subject=subject,
                method=method,
                classifier=classifier,
                outer_fold=o,
                selected_variant=variant,
                selected_alpha=float(alphas[o]),
                inner_variant0_bacc=scores[0],
                inner_variant1_bacc=scores[1],
            )
        )
        predictions.extend(
            dict(
                subject=subject,
                recording_type=recording_type,
                method=method,
                classifier=classifier,
                outer_fold=o,
                trial_id=int(i),
                y_true=int(y[i]),
                y_pred=int(yp[j]),
                score=_finite_or_none(sc[j]),
            )
            for j, i in enumerate(te)
        )
    if len(predictions) != 200 or len(folds) != 5:
        raise ValueError("Missing outer predictions or fold summaries")
    return folds, predictions, selection


def _filter_rows(subject, method, weights, alphas, fold_metadata):
    selected = []
    stability = []
    recording_type = "human" if subject in HUMAN_SUBJECTS else "synthetic"
    for outer in range(5):
        info = fold_metadata[outer]
        selected.append(
            dict(
                subject=subject,
                recording_type=recording_type,
                method=method,
                outer_fold=outer,
                selected_alpha=float(alphas[outer]),
                effective_rank=int(info["effective_rank"]),
                estimator=info["class_estimator"],
                stationarity_penalty_trace=float(info["stationarity_penalty_trace"]),
                inner_bacc_by_alpha=json.dumps(info["inner_bacc_by_alpha"]),
            )
        )
    for i in range(5):
        for j in range(i + 1, 5):
            stability.append(
                dict(
                    subject=subject,
                    recording_type=recording_type,
                    method=method,
                    outer_i=i,
                    outer_j=j,
                    mean_squared_canonical_cosine=filter_subspace_overlap(
                        weights[i], weights[j]
                    ),
                )
            )
    return selected, stability


def run_robust_benchmark(
    root, splits, subjects=SUBJECTS, methods=METHODS, classifiers=CLASSIFIERS
):
    """Evaluate all robust and stationary CSP methods across subjects and classifiers."""
    folds = []
    predictions = []
    model_selection = []
    selected_alpha = []
    stability = []
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(
            total=len(subjects) * len(methods) * (1 + len(classifiers)),
            desc="Robust/stationary CSP and classifiers",
            unit="fit group",
        ) as progress:
            for subject in subjects:
                r, y, _ = load_subject_covariances(root, subject, splits)
                for method in methods:
                    progress.set_postfix_str(f"{subject}: {method}")
                    features, inner, weights, alphas, meta = build_robust_features(
                        r, y, splits, subject, method
                    )
                    sel_rows, stab_rows = _filter_rows(
                        subject, method, weights, alphas, meta
                    )
                    selected_alpha.extend(sel_rows)
                    stability.extend(stab_rows)
                    progress.update(1)
                    for classifier in classifiers:
                        f, p, sel = _classifier_results(
                            subject,
                            method,
                            classifier,
                            y,
                            splits,
                            features,
                            inner,
                            alphas,
                        )
                        folds.extend(f)
                        predictions.extend(p)
                        model_selection.extend(sel)
                        progress.update(1)
                    del features, inner, weights, alphas, meta
                del r, y
    return tuple(
        pd.DataFrame(rows)
        for rows in (folds, predictions, model_selection, selected_alpha, stability)
    )


def metrics_from_predictions(frame):
    """Compute binary classification metrics for one held-out fold."""
    y = frame.y_true.to_numpy(int)
    p = frame.y_pred.to_numpy(int)
    score = pd.to_numeric(frame.score, errors="coerce").to_numpy(float)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[-1, 1]).ravel()

    def ratio(a, b):
        return float(a / b) if b > 0 else np.nan

    valid = np.isfinite(score).all() and len(np.unique(y)) == 2
    auc = roc_auc_score(y == 1, score) if valid else np.nan
    ap = average_precision_score(y == 1, score) if valid else np.nan
    return dict(
        n_trials=int(len(y)),
        accuracy=float(accuracy_score(y, p)),
        balanced_accuracy=float(balanced_accuracy_score(y, p)),
        sensitivity=ratio(tp, tp + fn),
        specificity=ratio(tn, tn + fp),
        precision=ratio(tp, tp + fp),
        negative_predictive_value=ratio(tn, tn + fn),
        false_positive_rate=ratio(fp, fp + tn),
        false_negative_rate=ratio(fn, fn + tp),
        false_discovery_rate=ratio(fp, fp + tp),
        f1=float(f1_score(y, p, pos_label=1, zero_division=0)),
        macro_f1=float(f1_score(y, p, average="macro", zero_division=0)),
        mcc=float(matthews_corrcoef(y, p)),
        cohens_kappa=float(cohen_kappa_score(y, p)),
        roc_auc=auc,
        average_precision=ap,
        score_coverage=float(np.isfinite(score).mean()),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def compute_diagnostic_metrics(predictions):
    """Average within-fold metrics per recording, then summarize by cohort."""
    fold_rows = []
    subject_rows = []
    groups = predictions.groupby(["subject", "method", "classifier"], sort=False)
    for (subject, method, classifier), group in tqdm(
        groups, desc="Held-out classification measures", unit="model"
    ):
        if len(group) != 200 or sorted(group.trial_id.to_list()) != list(range(200)):
            raise ValueError(
                f"Unexpected held-out trials for {subject}/{method}/{classifier}"
            )
        keys = dict(
            subject=subject,
            recording_type="human" if subject in HUMAN_SUBJECTS else "synthetic",
            method=method,
            classifier=classifier,
        )
        rows = []
        for outer, part in group.groupby("outer_fold"):
            if len(part) != 40:
                raise ValueError("Expected 40 test trials per fold")
            rec = dict(**keys, outer_fold=int(outer), **metrics_from_predictions(part))
            rows.append(rec)
            fold_rows.append(rec)
        if len(rows) != 5:
            raise ValueError("Expected five outer folds")
        sm = dict(keys)
        for key in REPORT_COLUMNS:
            sm[key] = (
                float(np.nanmean([z[key] for z in rows]))
                if any(np.isfinite(z[key]) for z in rows)
                else np.nan
            )
        for key in ("tn", "fp", "fn", "tp"):
            sm[key] = int(sum(z[key] for z in rows))
        subject_rows.append(sm)

    fold_diagnostics = pd.DataFrame(fold_rows)
    subject_diagnostics = pd.DataFrame(subject_rows)
    means = [
        subject_diagnostics[subject_diagnostics.recording_type == cohort]
        .groupby(["method", "classifier"], as_index=False)
        .mean(numeric_only=True)
        for cohort in ("human", "synthetic")
    ]
    return fold_diagnostics, subject_diagnostics, *means


def paired_n02_comparison(root, subject_diagnostics):
    """Match 100 Hz classical CSP performance from N02 to each subject and classifier."""
    path = (
        Path(root)
        / "Results"
        / "N02"
        / "N02_BCI_MI_Classifier_Benchmark_Subject_Summary.csv"
    )
    base = pd.read_csv(path)
    base = base[base.source_rate_hz.eq(100)][
        ["subject", "method", "mean_outer_bacc"]
    ].rename(columns={"method": "classifier", "mean_outer_bacc": "n02_bacc"})
    paired = subject_diagnostics.merge(
        base, on=["subject", "classifier"], how="left", validate="many_to_one"
    )
    if paired.n02_bacc.isna().any():
        raise ValueError("Missing matching N02 baseline result")
    paired["delta_bacc"] = paired["balanced_accuracy"] - paired["n02_bacc"]
    return paired


def run_low_calibration_sensitivity(root, splits, calibration_subsets):
    """Evaluate matched N02 training subsets across five sample sizes."""
    cal = calibration_subsets
    if tuple(cal["class_counts_per_subset"]) != LOW_SIZES or set(
        cal["subjects"]
    ) != set(HUMAN):
        raise ValueError("Unexpected calibration subset definitions")
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(
            total=len(HUMAN) * len(METHODS) * 5 * 13,
            desc="Calibration sensitivity",
            unit="subset",
        ) as progress:
            for s in HUMAN:
                r, y, _ = load_subject_covariances(root, s, splits)
                for method in METHODS:
                    for outer, fold in enumerate(splits["subjects"][s]["outer"]):
                        te = np.asarray(fold["test_indices"], dtype=int)
                        for k in LOW_SIZES:
                            subsets = cal["subjects"][s][str(outer)][str(k)]
                            for rec in subsets:
                                tr = np.asarray(rec["train_indices"], dtype=int)
                                if len(tr) != 2 * k or np.intersect1d(tr, te).size:
                                    raise ValueError("Invalid calibration subset")
                                w, fit_meta = fit_robust_csp(r, y, tr, method)
                                features = features_from_csp(r, w)
                                for cls in LOW_MODELS:
                                    est, shift = fit_xy(
                                        cls,
                                        0,
                                        features[tr],
                                        y[tr],
                                        SEED + outer + k + 1000 * int(rec["repeat"]),
                                    )
                                    pred = predict_xy(est, shift, features[te])
                                    rows.append(
                                        dict(
                                            subject=s,
                                            recording_type="human",
                                            method=method,
                                            outer_fold=outer,
                                            k_per_class=k,
                                            repeat=int(rec["repeat"]),
                                            selected_alpha=float(fit_meta["alpha"]),
                                            classifier=cls,
                                            balanced_accuracy=float(
                                                balanced_accuracy_score(y[te], pred)
                                            ),
                                            accuracy=float(accuracy_score(y[te], pred)),
                                            n_test=len(te),
                                        )
                                    )
                                progress.update(1)
                del r, y
    return pd.DataFrame(rows)


def run_robust_controls(root, splits, selected_alpha):
    """Run training-label shuffle and training-only covariance contamination controls."""
    alpha_lookup = {
        (row.subject, row.method, int(row.outer_fold)): float(row.selected_alpha)
        for row in selected_alpha.itertuples(index=False)
    }
    null_rows = []
    stress_rows = []
    total_fits = (
        len(HUMAN)
        * len(METHODS)
        * 5
        * (1 + NULL_REPS + len(STRESS_STRENGTHS) * STRESS_REPS)
    )
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(
            total=total_fits, desc="Shuffle and contamination controls", unit="fit"
        ) as progress:
            for s in HUMAN:
                r, y, _ = load_subject_covariances(root, s, splits)
                for method in METHODS:
                    for outer, fold in enumerate(splits["subjects"][s]["outer"]):
                        tr = np.asarray(fold["train_indices"], dtype=int)
                        te = np.asarray(fold["test_indices"], dtype=int)
                        fixed_alpha = alpha_lookup[(s, method, outer)]

                        clean_w, _ = fit_robust_csp(r, y, tr, method, fixed_alpha)
                        clean_feat = features_from_csp(r, clean_w)
                        clean_est, clean_shift = fit_xy(
                            "SHRINK_LDA", 0, clean_feat[tr], y[tr], SEED + outer
                        )
                        clean_pred = predict_xy(clean_est, clean_shift, clean_feat[te])
                        clean_bacc = float(balanced_accuracy_score(y[te], clean_pred))
                        progress.update(1)

                        alpha_null = (
                            DEFAULT_ALPHA if method in STATIONARY_METHODS else 0.0
                        )
                        for rep in range(NULL_REPS):
                            rng = np.random.default_rng(
                                SEED + 1000 * outer + 31 * SUBJECTS.index(s) + 739 * rep
                            )
                            perm = y.copy()
                            perm[tr] = rng.permutation(y[tr])
                            wp, _ = fit_robust_csp(r, perm, tr, method, alpha_null)
                            zp = features_from_csp(r, wp)
                            est, shift = fit_xy(
                                "SHRINK_LDA", 0, zp[tr], perm[tr], SEED + rep
                            )
                            pred = predict_xy(est, shift, zp[te])
                            null_rows.append(
                                dict(
                                    subject=s,
                                    method=method,
                                    outer_fold=outer,
                                    rep=rep,
                                    balanced_accuracy=float(
                                        balanced_accuracy_score(y[te], pred)
                                    ),
                                )
                            )
                            progress.update(1)

                        for strength in STRESS_STRENGTHS:
                            for rep in range(STRESS_REPS):
                                seed = (
                                    SEED
                                    + 100003 * SUBJECTS.index(s)
                                    + 1009 * outer
                                    + 31 * rep
                                )
                                r_bad, changed = contaminated_training_covariances(
                                    r, tr, seed, strength=strength
                                )
                                wbad, _ = fit_robust_csp(
                                    r_bad, y, tr, method, fixed_alpha
                                )
                                fbad = features_from_csp(r_bad, wbad)
                                model, shift = fit_xy(
                                    "SHRINK_LDA", 0, fbad[tr], y[tr], SEED + outer
                                )
                                # evaluate on unchanged test covariances
                                yp = predict_xy(
                                    model, shift, features_from_csp(r, wbad)[te]
                                )
                                bacc = float(balanced_accuracy_score(y[te], yp))
                                stress_rows.append(
                                    dict(
                                        subject=s,
                                        method=method,
                                        outer_fold=outer,
                                        rep=rep,
                                        strength=float(strength),
                                        n_corrupted=int(len(changed)),
                                        selected_alpha=fixed_alpha,
                                        clean_bacc=clean_bacc,
                                        contaminated_train_bacc=bacc,
                                        delta_bacc=bacc - clean_bacc,
                                    )
                                )
                                progress.update(1)
                del r, y
    return pd.DataFrame(null_rows), pd.DataFrame(stress_rows)
