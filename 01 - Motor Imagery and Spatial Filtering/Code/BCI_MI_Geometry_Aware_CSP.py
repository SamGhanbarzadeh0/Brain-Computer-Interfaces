"""Covariance geometry and spatial filtering for motor imagery."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh, null_space
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
    roc_auc_score,
    average_precision_score,
)
from tqdm.auto import tqdm

from BCI_MI_Data_Prep import N_CHANNELS, SUBJECTS, SEED
from BCI_MI_Preprocessing import HUMAN_SUBJECTS
from BCI_MI_Classifier_Registry import (
    CLASSIFIERS,
    PRIMARY,
    fit_xy,
    predict_xy,
    score_xy,
)

METHODS = (
    "CLASSICAL_CSP_CONTROL",
    "RIDGE_MATCHED_CSP_CONTROL",
    "LOG_EUCLIDEAN_CSP",
    "LOG_HUBER_CSP",
    "AIRM_BLOCK_BARYCENTER_CSP",
    "GEODESIC_SHRINK_CSP",
    "ISOTROPIC_SHRINK_CSP",
)
ALPHA_GRID = (0.0, 0.1, 0.3, 0.6)
DEFAULT_ALPHA = 0.1
TUNABLE_METHODS = ("GEODESIC_SHRINK_CSP", "ISOTROPIC_SHRINK_CSP")
N_TIME = 300
PAIRS = 2
RANK_RTOL = 1e-12
SPD_RIDGE = 1e-4
AIRM_BLOCKS = 5
AIRM_ITER = 7
HUBER_C = 1.5
HUBER_ITER = 5
TIE_SCORE_DECIMALS = 12
HUMAN = tuple(s for s in SUBJECTS if s in HUMAN_SUBJECTS)
LOW_SIZES = (10, 20, 40, 60, 80)
LOW_MODELS = ("SHRINK_LDA", "SVM_LINEAR")
NULL_REPS = 5
STRESS_REPS = 3
STRESS_STRENGTHS = (0.25, 0.75)
Q = np.asarray(null_space(np.ones((1, N_CHANNELS))), np.float64)


def _sym(a):
    return 0.5 * (a + a.T)


def _sym_eigh(a):
    d, U = eigh(_sym(a), check_finite=True)
    return np.asarray(d, float), U


def _log_spd(a):
    d, U = _sym_eigh(a)
    floor = SPD_RIDGE / 58.0
    return _sym(U * np.log(np.maximum(d, floor)) @ U.T)


def _exp_sym(a):
    d, U = _sym_eigh(a)
    return _sym(U * np.exp(np.clip(d, -70.0, 70.0)) @ U.T)


def _sqrt_spd(a, p):
    d, U = _sym_eigh(a)
    return _sym(U * np.maximum(d, SPD_RIDGE / 58.0) ** p @ U.T)


def _ridge_spd(x):
    x = _sym(np.asarray(x, np.float64))
    if x.shape != (58, 58):
        raise ValueError("CAR-space SPD matrix required")
    return x + np.eye(58) * (SPD_RIDGE * max(float(np.trace(x)) / 58.0, 1e-12))


def _normalized(a):
    a = _sym(a)
    t = float(np.trace(a))
    if not np.isfinite(t) or t <= 0:
        raise ArithmeticError("Nonpositive covariance trace")
    return a / t


def trial_covariances(x):
    """Calculate trace-normalized CAR trial covariances."""
    x = np.asarray(x, np.float64)
    if x.ndim != 3 or x.shape[1:] != (59, 300) or not np.isfinite(x).all():
        raise ValueError("Expected finite [trials,59,300] N01 bandpassed CAR EEG")
    x = x - x.mean(axis=2, keepdims=True)
    x = x - x.mean(axis=1, keepdims=True)
    r = np.matmul(x, x.transpose(0, 2, 1)) / N_TIME
    r = 0.5 * (r + r.transpose(0, 2, 1))
    traces = np.trace(r, axis1=1, axis2=2)
    if np.any(traces <= 1e-20):
        raise ValueError("Nonpositive covariance trace")
    return r / traces[:, None, None]


def _means_logcov(train_covs):
    """Log-Euclidean class mean of ridge-SPD individual trial covariances."""
    logs = []
    for r in train_covs:
        logs.append(_log_spd(_ridge_spd(Q.T @ r @ Q)))
    return _normalized(_exp_sym(np.mean(logs, axis=0)))


def _huber_logcov(train_covs):
    """Estimate the Huber location in log covariance space."""
    logs = np.asarray([_log_spd(_ridge_spd(Q.T @ r @ Q)) for r in train_covs])
    center = logs.mean(axis=0)
    for _ in range(HUBER_ITER):
        dist = np.linalg.norm((logs - center).reshape(len(logs), -1), axis=1)
        scale = max(float(np.median(dist)), 1e-12)
        w = np.minimum(1.0, HUBER_C * scale / np.maximum(dist, 1e-12))
        center = np.einsum("n,nij->ij", w, logs, optimize=True) / float(w.sum())
    return _normalized(_exp_sym(center))


def _airm_block_barycenter(train_covs, indices):
    """Compute a damped affine-invariant mean of training block covariances."""
    x = np.asarray(train_covs, float)
    ids = np.asarray(indices, int)
    order = np.argsort(ids, kind="stable")
    x = x[order]
    ids = ids[order]
    rng = np.random.default_rng(8082026 + int(ids.sum()) * 17 + len(ids) * 13)
    groups = np.array_split(rng.permutation(len(x)), AIRM_BLOCKS)
    blocks = np.asarray([_ridge_spd(Q.T @ x[g].mean(axis=0) @ Q) for g in groups])
    center = _ridge_spd(blocks.mean(axis=0))
    for _ in range(AIRM_ITER):
        inv = _sqrt_spd(center, -0.5)
        sqr = _sqrt_spd(center, 0.5)
        tangent = np.mean([_log_spd(inv @ b @ inv) for b in blocks], axis=0)
        center = _sym(sqr @ _exp_sym(0.5 * tangent) @ sqr)
    return _normalized(center)


def _class_covs(r, y, ids, method):
    r = np.asarray(r, np.float64)
    y = np.asarray(y)
    ids = np.asarray(ids, int)
    if (
        r.ndim != 3
        or r.shape[1:] != (59, 59)
        or len(y) != len(r)
        or (len(ids) != len(np.unique(ids)))
    ):
        raise ValueError("Invalid covariance or indices")
    if (
        len(ids) < 20
        or ids.min() < 0
        or ids.max() >= len(y)
        or not np.isin(y[ids], [-1, 1]).all()
    ):
        raise ValueError("Invalid training set")
    parts = {}
    for c in (-1, 1):
        ix = np.sort(ids[y[ids] == c])
        if len(ix) < 10:
            raise ValueError("At least 10 trials/class needed")
        if method in (
            "CLASSICAL_CSP_CONTROL",
            "GEODESIC_SHRINK_CSP",
            "ISOTROPIC_SHRINK_CSP",
        ):
            cm = _normalized(Q.T @ np.mean(r[ix], axis=0) @ Q)
        elif method == "RIDGE_MATCHED_CSP_CONTROL":
            cm = _normalized(np.mean([_ridge_spd(Q.T @ r[j] @ Q) for j in ix], axis=0))
        elif method == "LOG_EUCLIDEAN_CSP":
            cm = _means_logcov(r[ix])
        elif method == "LOG_HUBER_CSP":
            cm = _huber_logcov(r[ix])
        elif method == "AIRM_BLOCK_BARYCENTER_CSP":
            cm = _airm_block_barycenter(r[ix], ix)
        else:
            raise KeyError(method)
        parts[c] = cm
    return parts


def _solve(covs):
    a, b = (_sym(covs[1]), _sym(covs[-1]))
    total = _sym(a + b)
    d, U = _sym_eigh(total)
    if d[-1] <= 0:
        raise ArithmeticError("Nonpositive total covariance")
    keep = d > RANK_RTOL * d[-1]
    rank = int(keep.sum())
    if rank < 4:
        raise ArithmeticError("Insufficient CAR rank")
    whit = U[:, keep] / np.sqrt(d[keep])[None, :]
    vectors = []
    for c in (a, b):
        z = _sym(whit.T @ c @ whit)
        _, V = _sym_eigh(z)
        vectors.append(Q @ whit @ V[:, -PAIRS:][:, ::-1])
    W = np.column_stack(vectors)
    for i in range(4):
        if W[np.argmax(np.abs(W[:, i])), i] < 0:
            W[:, i] *= -1.0
    if not np.isfinite(W).all() or np.abs(W.sum(axis=0)).max() > 1e-08:
        raise ArithmeticError("Bad CSP filters")
    return W, rank


def regularization_grid(method):
    """Return the alpha values for a covariance estimator."""
    if method not in METHODS:
        raise KeyError(method)
    return ALPHA_GRID if method in TUNABLE_METHODS else (0.0,)


def fit_geometry_csp(r, y, train_indices, method, alpha=None):
    """Fit CSP filters using the selected class covariance estimator."""
    if method not in METHODS:
        raise KeyError(method)
    if alpha is None:
        alpha = DEFAULT_ALPHA if method in TUNABLE_METHODS else 0.0
    alpha = float(alpha)
    if alpha not in regularization_grid(method):
        raise ValueError("Alpha is outside the regularization grid")
    parts = _class_covs(r, y, train_indices, method)
    if method == "GEODESIC_SHRINK_CSP" and alpha > 0:
        marginal = _ridge_spd((parts[1] + parts[-1]) * 0.5)
        target_log = _log_spd(marginal)
        for c in (-1, 1):
            parts[c] = _normalized(
                _exp_sym(
                    (1 - alpha) * _log_spd(_ridge_spd(parts[c])) + alpha * target_log
                )
            )
    if method == "ISOTROPIC_SHRINK_CSP" and alpha > 0:
        target = np.eye(58) / 58.0
        for c in (-1, 1):
            parts[c] = _normalized((1 - alpha) * parts[c] + alpha * target)
    W, rank = _solve(parts)
    if method == "AIRM_BLOCK_BARYCENTER_CSP":
        geometry_metric = "AIRM-APPROX"
    elif method.startswith("LOG_") or (method == "GEODESIC_SHRINK_CSP" and alpha > 0):
        geometry_metric = "LOG-EUCLIDEAN"
    elif method == "ISOTROPIC_SHRINK_CSP" and alpha > 0:
        geometry_metric = "ISOTROPIC-ARITHMETIC"
    elif method == "RIDGE_MATCHED_CSP_CONTROL":
        geometry_metric = "RIDGE-MATCHED-ARITHMETIC"
    else:
        geometry_metric = "ARITHMETIC"
    return (
        W,
        dict(
            method=method,
            alpha=alpha,
            class_estimator=method,
            effective_rank=rank,
            explicit_additive_penalty_trace=0.0,
            geometry_metric=geometry_metric,
            n_train=len(train_indices),
            feature_reference="59-channel CAR",
            n_features=4,
        ),
    )


def features_from_csp(r, W):
    """Calculate normalized log-variance features."""
    r = np.asarray(r, np.float64)
    W = np.asarray(W, np.float64)
    if r.ndim != 3 or r.shape[1:] != (59, 59) or W.shape != (59, 4):
        raise ValueError("Bad covariance/filter shape")
    if abs(W.sum(axis=0)).max() > 1e-08:
        raise ArithmeticError("Non-CAR filters")
    v = np.einsum("ci,ncd,di->ni", W, r, W, optimize=True)
    if v.min() < -1e-09:
        raise ArithmeticError("Negative variance")
    v = np.maximum(v, 1e-14)
    return np.log(v / np.maximum(v.sum(axis=1, keepdims=True), 1e-14))


def contaminated_training_covariances(
    r, train_indices, seed, fraction=0.1, strength=0.75
):
    """Mix selected training covariances with a rank-one artifact."""
    ids = np.asarray(train_indices, int)
    if not 0 <= fraction <= 1 or not 0 <= strength <= 1:
        raise ValueError("Bad contamination")
    out = np.asarray(r, np.float64).copy()
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(
        ids, size=max(1, int(round(len(ids) * fraction))), replace=False
    )
    v = np.zeros(59)
    affected = rng.choice(59, 5, replace=False)
    v[affected] = rng.normal(size=5)
    v -= v.mean()
    v /= np.linalg.norm(v)
    out[chosen] = (1 - strength) * out[chosen] + strength * np.outer(v, v)[None, :, :]
    out[chosen] /= np.trace(out[chosen], axis1=1, axis2=2)[:, None, None]
    return out, chosen


def filter_subspace_overlap(W, V):
    """Return the mean squared canonical cosine between filter subspaces."""
    a, _ = np.linalg.qr(W, mode="reduced")
    b, _ = np.linalg.qr(V, mode="reduced")
    return float(np.linalg.norm(a.T @ b, ord="fro") ** 2 / min(a.shape[1], b.shape[1]))



def load_subject_covariances(root, splits):
    """Load the 100 Hz EEG epochs and calculate trial covariances."""
    recordings = {}
    for s in tqdm(SUBJECTS, desc="Trial covariances"):
        source = (
            Path(root)
            / "Results"
            / "N01"
            / "Cached Epochs"
            / f"N01_BCI_MI_Subject_{s}_8-30Hz_CAR_100Hz.npz"
        )
        with np.load(source, allow_pickle=False) as z:
            x = np.asarray(z["X"], np.float32)[:, :, 50:350].copy()
            y = np.asarray(z["y"], np.int8).copy()
            names = z["channel_names"].astype(str)
            if (
                x.shape != (200, N_CHANNELS, N_TIME)
                or len(names) != N_CHANNELS
                or int(z["fs"][0]) != 100
            ):
                raise ValueError(f"Unexpected epoch dimensions for {s}")
            if not bool(z["car_applied"][0]) or tuple(z["filter_hz"]) != (8.0, 30.0):
                raise ValueError(f"Unexpected preprocessing for {s}")
            if tuple(z["task_names"]) != tuple(splits["subjects"][s]["task_pair"]):
                raise ValueError(f"Unexpected task pair for {s}")
        recordings[s] = (trial_covariances(x), y)
    return recordings


def finite_or_null(value):
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def validate_splits(s, y, CV):
    cov = []
    for fold in CV["subjects"][s]["outer"]:
        tr = np.asarray(fold["train_indices"], int)
        te = np.asarray(fold["test_indices"], int)
        if len(tr) != 160 or len(te) != 40 or np.intersect1d(tr, te).size:
            raise ValueError(f"Invalid outer split for subject {s}")
        cov.extend(te.tolist())
        for inner in fold["inner"]:
            a = np.asarray(inner["train_indices"], int)
            b = np.asarray(inner["validation_indices"], int)
            if (
                len(a) != 120
                or len(b) != 40
                or set(a) | set(b) != set(tr)
                or set(a) & set(b)
            ):
                raise ValueError(f"Invalid inner split for subject {s}")
    if sorted(cov) != list(range(200)):
        raise ValueError(f"Outer test folds do not cover all trials for subject {s}")


def _build_outer_feature(s, method, o, R, y, fold):
    trials = []
    for alpha in regularization_grid(method):
        inner_feats = []
        vals = []
        for it, inner in enumerate(fold["inner"]):
            tr = np.asarray(inner["train_indices"], int)
            va = np.asarray(inner["validation_indices"], int)
            W, meta = fit_geometry_csp(R, y, tr, method, alpha)
            F = features_from_csp(R, W).astype(np.float32)
            model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            model.fit(F[tr], y[tr])
            yp = model.predict(F[va])
            vals.append(float(balanced_accuracy_score(y[va], yp)))
            inner_feats.append(F)
        trials.append(
            dict(
                alpha=float(alpha),
                score=float(np.mean(vals)),
                inner_features=np.asarray(inner_feats, np.float32),
            )
        )
    best = min(
        trials, key=lambda x: (-round(x["score"], TIE_SCORE_DECIMALS), x["alpha"])
    )
    tr = np.asarray(fold["train_indices"], int)
    W, meta = fit_geometry_csp(R, y, tr, method, best["alpha"])
    outer_features = features_from_csp(R, W).astype(np.float32)
    all_scores = {f"{z['alpha']:.12g}": float(z["score"]) for z in trials}
    return dict(
        outer_features=outer_features,
        inner_features=best["inner_features"],
        weights=W,
        chosen_alpha=best["alpha"],
        alpha_scores=all_scores,
        fit_metadata={"outer_fold": int(o), "inner_bacc_by_alpha": all_scores, **meta},
    )


def _classifier_results(s, method, classifier, recording, records, CV):
    R, y = recording
    features = np.asarray([z["outer_features"] for z in records])
    inner = np.asarray([z["inner_features"] for z in records])
    alphas = np.asarray([z["chosen_alpha"] for z in records])
    folds = []
    predictions = []
    selection = []
    for o, fold in enumerate(CV["subjects"][s]["outer"]):
        scores = []
        for v in (0, 1):
            vals = []
            for it, rec in enumerate(fold["inner"]):
                tr = np.asarray(rec["train_indices"], int)
                va = np.asarray(rec["validation_indices"], int)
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
        tr = np.asarray(fold["train_indices"], int)
        te = np.asarray(fold["test_indices"], int)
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
                subject=s,
                recording_type="human" if s in HUMAN else "synthetic",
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
                subject=s,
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
            (
                dict(
                    subject=s,
                    recording_type="human" if s in HUMAN else "synthetic",
                    method=method,
                    classifier=classifier,
                    outer_fold=o,
                    trial_id=int(i),
                    y_true=int(y[i]),
                    y_pred=int(yp[j]),
                    score=finite_or_null(sc[j]),
                )
                for j, i in enumerate(te)
            )
        )
    if len(predictions) != 200 or len(folds) != 5:
        raise ValueError("Unexpected prediction or fold count")
    return folds, predictions, selection


def run_geometry_benchmark(recordings, splits, classifiers=CLASSIFIERS):
    """Select shrinkage and classifier settings within each outer fold."""
    folds, predictions, selection, selected, stability = [], [], [], [], []
    with tqdm(
        total=len(recordings) * len(METHODS) * len(classifiers),
        desc="Geometry benchmark",
        unit="job",
    ) as bar:
        for s in recordings:
            R, y = recordings[s]
            validate_splits(s, y, splits)
            for method in METHODS:
                records = [
                    _build_outer_feature(s, method, o, R, y, fold)
                    for o, fold in enumerate(splits["subjects"][s]["outer"])
                ]
                W = [z["weights"] for z in records]
                for o, rec in enumerate(records):
                    info = rec["fit_metadata"]
                    selected.append(
                        dict(
                            subject=s,
                            recording_type="human" if s in HUMAN else "synthetic",
                            method=method,
                            outer_fold=o,
                            selected_alpha=float(rec["chosen_alpha"]),
                            effective_rank=int(info["effective_rank"]),
                            estimator=info["class_estimator"],
                            explicit_additive_penalty_trace=float(
                                info["explicit_additive_penalty_trace"]
                            ),
                            inner_bacc_by_alpha=json.dumps(info["inner_bacc_by_alpha"]),
                        )
                    )
                for i in range(5):
                    for j in range(i + 1, 5):
                        stability.append(
                            dict(
                                subject=s,
                                recording_type="human" if s in HUMAN else "synthetic",
                                method=method,
                                outer_i=i,
                                outer_j=j,
                                mean_squared_canonical_cosine=filter_subspace_overlap(
                                    W[i], W[j]
                                ),
                            )
                        )
                for classifier in classifiers:
                    fold, pred, model = _classifier_results(
                        s, method, classifier, recordings[s], records, splits
                    )
                    folds.extend(fold)
                    predictions.extend(pred)
                    selection.extend(model)
                    bar.update(1)
    return (
        pd.DataFrame(
            folds,
            columns=[
                "accuracy",
                "balanced_accuracy",
                "classifier",
                "fn",
                "fp",
                "inner_variant0_bacc",
                "inner_variant1_bacc",
                "method",
                "n_test",
                "n_train",
                "outer_fold",
                "recording_type",
                "selected_alpha",
                "selected_variant",
                "subject",
                "tn",
                "tp",
            ],
        ),
        pd.DataFrame(
            predictions,
            columns=[
                "classifier",
                "method",
                "outer_fold",
                "recording_type",
                "score",
                "subject",
                "trial_id",
                "y_pred",
                "y_true",
            ],
        ),
        pd.DataFrame(
            selection,
            columns=[
                "classifier",
                "inner_variant0_bacc",
                "inner_variant1_bacc",
                "method",
                "outer_fold",
                "selected_alpha",
                "selected_variant",
                "subject",
            ],
        ),
        pd.DataFrame(
            selected,
            columns=[
                "subject",
                "recording_type",
                "method",
                "outer_fold",
                "selected_alpha",
                "effective_rank",
                "estimator",
                "explicit_additive_penalty_trace",
                "inner_bacc_by_alpha",
            ],
        ),
        pd.DataFrame(
            stability,
            columns=[
                "subject",
                "recording_type",
                "method",
                "outer_i",
                "outer_j",
                "mean_squared_canonical_cosine",
            ],
        ),
    )


def metrics_from_predictions(v):
    """Calculate classification metrics for one held-out fold."""
    y = v.y_true.to_numpy(int)
    p = v.y_pred.to_numpy(int)
    score = pd.to_numeric(v.score, errors="coerce").to_numpy(float)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[-1, 1]).ravel()

    def ratio(a, b):
        return float(a / b) if b > 0 else np.nan

    auc = (
        roc_auc_score(y == 1, score)
        if np.isfinite(score).all() and len(np.unique(y)) == 2
        else np.nan
    )
    ap = (
        average_precision_score(y == 1, score)
        if np.isfinite(score).all() and len(np.unique(y)) == 2
        else np.nan
    )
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
    """Reconstruct fold and subject metrics from held-out predictions."""
    fold_rows = []
    subject_rows = []
    with tqdm(
        total=predictions.groupby(["subject", "method", "classifier"]).ngroups,
        desc="Diagnostic metrics",
        unit="job",
    ) as bar:
        for (s, method, cls), g in predictions.groupby(
            ["subject", "method", "classifier"], sort=False
        ):
            rows = []
            for outer, gg in g.groupby("outer_fold"):
                rec = dict(
                    subject=s,
                    recording_type="human" if s in HUMAN else "synthetic",
                    method=method,
                    classifier=cls,
                    outer_fold=int(outer),
                    **metrics_from_predictions(gg),
                )
                rows.append(rec)
                fold_rows.append(rec)
            sm = dict(
                subject=s,
                recording_type="human" if s in HUMAN else "synthetic",
                method=method,
                classifier=cls,
            )
            for key in (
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
            ):
                sm[key] = (
                    float(np.nanmean([z[key] for z in rows]))
                    if any((np.isfinite(z[key]) for z in rows))
                    else np.nan
                )
            for key in ("tn", "fp", "fn", "tp"):
                sm[key] = int(sum((z[key] for z in rows)))
            subject_rows.append(sm)
            bar.update(1)
    fold_metrics = pd.DataFrame(fold_rows)
    subject_metrics = pd.DataFrame(subject_rows)
    human = (
        subject_metrics[subject_metrics.recording_type == "human"]
        .groupby(["method", "classifier"], as_index=False)
        .mean(numeric_only=True)
    )
    synthetic = (
        subject_metrics[subject_metrics.recording_type == "synthetic"]
        .groupby(["method", "classifier"], as_index=False)
        .mean(numeric_only=True)
    )
    return fold_metrics, subject_metrics, human, synthetic


def paired_comparisons(root, subject_metrics):
    """Compare subject-level balanced accuracy with the 100 Hz N02 results."""
    basefile = (
        Path(root)
        / "Results"
        / "N02"
        / "N02_BCI_MI_Classifier_Benchmark_Subject_Summary.csv"
    )
    base = pd.read_csv(basefile)
    base = base[base.source_rate_hz.eq(100)][
        ["subject", "method", "mean_outer_bacc"]
    ].rename(columns={"method": "classifier", "mean_outer_bacc": "n02_bacc"})
    paired = subject_metrics.merge(
        base, on=["subject", "classifier"], how="left", validate="many_to_one"
    )
    if paired.n02_bacc.isna().any():
        raise ValueError("Missing N02 comparison values")
    paired["delta_bacc"] = paired.balanced_accuracy - paired.n02_bacc
    return paired


def _low_calibration_rows(s, method, recording, CV, CAL):
    R, y = recording
    rows = []
    for outer, fold in enumerate(CV["subjects"][s]["outer"]):
        te = np.asarray(fold["test_indices"], int)
        for k in LOW_SIZES:
            for rec in CAL["subjects"][s][str(outer)][str(k)]:
                tr = np.asarray(rec["train_indices"], int)
                if not len(tr) == 2 * k or np.intersect1d(tr, te).size:
                    raise ValueError("Invalid calibration subset")
                W, fitmeta = fit_geometry_csp(R, y, tr, method)
                F = features_from_csp(R, W)
                for cls in LOW_MODELS:
                    est, shift = fit_xy(
                        cls,
                        0,
                        F[tr],
                        y[tr],
                        SEED + outer + k + 1000 * int(rec["repeat"]),
                    )
                    pred = predict_xy(est, shift, F[te])
                    rows.append(
                        dict(
                            subject=s,
                            recording_type="human",
                            method=method,
                            outer_fold=outer,
                            k_per_class=k,
                            repeat=int(rec["repeat"]),
                            selected_alpha=float(fitmeta["alpha"]),
                            classifier=cls,
                            balanced_accuracy=float(
                                balanced_accuracy_score(y[te], pred)
                            ),
                            accuracy=float(accuracy_score(y[te], pred)),
                            n_test=len(te),
                        )
                    )
    if len(rows) != 5 * 13 * 2:
        raise ValueError("Unexpected low-calibration row count")
    return rows


def run_low_calibration_sensitivity(recordings, splits, calibration):
    """Fit each method with the N02 calibration subsets."""
    rows = []
    with tqdm(total=len(HUMAN) * len(METHODS), desc="Calibration sensitivity") as bar:
        for s in HUMAN:
            for method in METHODS:
                rows.extend(
                    _low_calibration_rows(s, method, recordings[s], splits, calibration)
                )
                bar.update(1)
    return pd.DataFrame(rows)


def mechanism_control_deltas(subject_metrics, low_calibration):
    """Calculate paired differences from classical and ridge-matched CSP."""
    rows = []
    full = subject_metrics[
        (subject_metrics.recording_type == "human")
        & subject_metrics.classifier.isin(PRIMARY)
    ]
    fp = full.pivot(
        index=["subject", "classifier"], columns="method", values="balanced_accuracy"
    )
    lp = (
        low_calibration.groupby(["subject", "classifier", "k_per_class", "method"])
        .balanced_accuracy.mean()
        .unstack("method")
    )
    if fp.isna().any().any() or lp.isna().any().any():
        raise ValueError("Missing mechanism-control scores")
    for (s, cls), vals in fp.iterrows():
        for method in METHODS:
            for baseline in ("CLASSICAL_CSP_CONTROL", "RIDGE_MATCHED_CSP_CONTROL"):
                score = float(vals[method])
                base = float(vals[baseline])
                rows.append(
                    dict(
                        analysis="full-primary8",
                        subject=s,
                        classifier=cls,
                        method=method,
                        baseline_method=baseline,
                        k_per_class=np.nan,
                        balanced_accuracy=score,
                        baseline_bacc=base,
                        delta_bacc=score - base,
                    )
                )
    for (s, cls, k), vals in lp.iterrows():
        for method in METHODS:
            for baseline in ("CLASSICAL_CSP_CONTROL", "RIDGE_MATCHED_CSP_CONTROL"):
                score = float(vals[method])
                base = float(vals[baseline])
                rows.append(
                    dict(
                        analysis="low-k",
                        subject=s,
                        classifier=cls,
                        method=method,
                        baseline_method=baseline,
                        k_per_class=int(k),
                        balanced_accuracy=score,
                        baseline_bacc=base,
                        delta_bacc=score - base,
                    )
                )
    return pd.DataFrame(rows)


def _control_rows(s, method, recording, CV, chosen_alphas):
    R, y = recording
    null = []
    stress = []
    for outer, fold in enumerate(CV["subjects"][s]["outer"]):
        tr = np.asarray(fold["train_indices"], int)
        te = np.asarray(fold["test_indices"], int)
        fixed_alpha = float(chosen_alphas[outer])
        clean_W, _ = fit_geometry_csp(R, y, tr, method, fixed_alpha)
        clean_feat = features_from_csp(R, clean_W)
        clean_est, clean_shift = fit_xy(
            "SHRINK_LDA", 0, clean_feat[tr], y[tr], SEED + outer
        )
        clean_pred = predict_xy(clean_est, clean_shift, clean_feat[te])
        clean_bacc = float(balanced_accuracy_score(y[te], clean_pred))
        for rep in range(NULL_REPS):
            rng = np.random.default_rng(
                SEED + 1000 * outer + 31 * SUBJECTS.index(s) + 739 * rep
            )
            perm = y.copy()
            perm[tr] = rng.permutation(y[tr])
            alpha_null = DEFAULT_ALPHA if method in TUNABLE_METHODS else 0.0
            wp, _ = fit_geometry_csp(R, perm, tr, method, alpha_null)
            zp = features_from_csp(R, wp)
            est, shift = fit_xy("SHRINK_LDA", 0, zp[tr], perm[tr], SEED + rep)
            pred = predict_xy(est, shift, zp[te])
            null.append(
                dict(
                    subject=s,
                    method=method,
                    outer_fold=outer,
                    rep=rep,
                    balanced_accuracy=float(balanced_accuracy_score(y[te], pred)),
                )
            )
        for strength in STRESS_STRENGTHS:
            for rep in range(STRESS_REPS):
                seed = SEED + 100003 * SUBJECTS.index(s) + 1009 * outer + 31 * rep
                R_bad, changed = contaminated_training_covariances(
                    R, tr, seed, strength=strength
                )
                if not np.array_equal(R_bad[te], R[te]) or not set(
                    changed.tolist()
                ) <= set(tr.tolist()):
                    raise ValueError("Contamination must affect training trials only")
                wbad, _ = fit_geometry_csp(R_bad, y, tr, method, fixed_alpha)
                fbad = features_from_csp(R_bad, wbad)
                model, shift = fit_xy("SHRINK_LDA", 0, fbad[tr], y[tr], SEED + outer)
                yp = predict_xy(model, shift, features_from_csp(R, wbad)[te])
                bacc = float(balanced_accuracy_score(y[te], yp))
                stress.append(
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
    if (
        len(null) != 5 * NULL_REPS
        or len(stress) != 5 * len(STRESS_STRENGTHS) * STRESS_REPS
    ):
        raise ValueError("Unexpected training-control row count")
    return null, stress


def run_training_controls(recordings, splits, selected_alpha):
    """Run training-label shuffles and covariance contamination controls."""
    shuffles, contamination = [], []
    with tqdm(total=len(HUMAN) * len(METHODS), desc="Training controls") as bar:
        for s in HUMAN:
            for method in METHODS:
                chosen = (
                    selected_alpha[
                        (selected_alpha.subject == s)
                        & (selected_alpha.method == method)
                    ]
                    .sort_values("outer_fold")
                    .selected_alpha.to_numpy()
                )
                null, stress = _control_rows(s, method, recordings[s], splits, chosen)
                shuffles.extend(null)
                contamination.extend(stress)
                bar.update(1)
    return pd.DataFrame(shuffles), pd.DataFrame(contamination)
