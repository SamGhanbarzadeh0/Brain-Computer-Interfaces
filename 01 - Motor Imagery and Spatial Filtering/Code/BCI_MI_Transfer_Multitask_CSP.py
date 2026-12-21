"""Task-matched CSP transfer between participants."""

import json
import warnings
from pathlib import Path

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
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from BCI_MI_Data_Prep import N_CHANNELS, SUBJECTS, SEED
from BCI_MI_Preprocessing import HUMAN_SUBJECTS
from BCI_MI_Classifier_Registry import CLASSIFIERS, fit_xy, predict_xy, score_xy

HUMAN = tuple(s for s in SUBJECTS if s in HUMAN_SUBJECTS)
TIE_SCORE_DECIMALS = 12
LOW_SIZES = (10, 20, 40, 60, 80)
LOW_MODELS = ("SHRINK_LDA", "SVM_LINEAR")
NULL_REPS = 5


METHODS = (
    "TARGET_ONLY_CSP",
    "DONOR_ZERO_SHOT_CSP",
    "PAIRWISE_COV_SHRINK_CSP",
    "PAIRWISE_EA_CSP",
    "PAIRWISE_SUBSPACE_REG_CSP",
)
TARGET_METHODS = tuple(x for x in METHODS if x != "DONOR_ZERO_SHOT_CSP")
TRANSFER_METHODS = tuple(x for x in METHODS if x != "TARGET_ONLY_CSP")
DONOR = {"a": "f", "f": "a", "b": "g", "g": "b"}
TASK = {
    "a": "LEFT_VS_FOOT",
    "f": "LEFT_VS_FOOT",
    "b": "LEFT_VS_RIGHT",
    "g": "LEFT_VS_RIGHT",
}
LAM_GRID = (0.0, 0.25, 0.5, 0.75)
DEFAULT_LAM = 0.25
N_TIME = 300
PAIRS = 2
RANK_RTOL = 1e-12
EA_RIDGE = 1e-3
Q = np.asarray(null_space(np.ones((1, N_CHANNELS))), dtype=np.float64)


def _sym(x):
    return 0.5 * (x + x.T)


def trial_covariances(x):
    """Compute trace-normalized trial covariances in CAR space."""
    x = np.asarray(x, np.float64)
    if x.ndim != 3 or x.shape[1:] != (N_CHANNELS, N_TIME) or not np.isfinite(x).all():
        raise ValueError("Expected finite CAR EEG [trials,59,300]")
    x = x - x.mean(axis=2, keepdims=True)
    x = x - x.mean(axis=1, keepdims=True)
    r = np.matmul(x, x.transpose(0, 2, 1)) / N_TIME
    r = 0.5 * (r + r.transpose(0, 2, 1))
    tr = np.trace(r, axis1=1, axis2=2)
    if np.any(tr <= 1e-20):
        raise ValueError("Zero covariance trace")
    return r / tr[:, None, None]


def _verify_r(r, y):
    r = np.asarray(r, np.float64)
    y = np.asarray(y)
    if (
        r.ndim != 3
        or r.shape[1:] != (N_CHANNELS, N_CHANNELS)
        or len(y) != len(r)
        or not np.isfinite(r).all()
        or not np.isin(y, [-1, 1]).all()
    ):
        raise ValueError("Invalid covariance/label representation")
    return r, y


def class_cov(r, y, train_idx):
    """Estimate class means from the supplied training trials."""
    r, y = _verify_r(r, y)
    tr = np.asarray(train_idx, int)
    if (
        tr.ndim != 1
        or len(tr) < 20
        or len(np.unique(tr)) != len(tr)
        or tr.min() < 0
        or tr.max() >= len(r)
    ):
        raise ValueError("Invalid training indices")
    yp = y[tr]
    if min(np.sum(yp == 1), np.sum(yp == -1)) < 5:
        raise ValueError("Insufficient class-specific training trials")
    return {c: _sym(np.mean(r[tr[yp == c]], axis=0)) for c in (-1, 1)}


def _matrix_power_psd(A, power):
    A = _sym(np.asarray(A, np.float64))
    d, V = eigh(A, check_finite=True)
    if d.min() < -1e-09:
        raise ValueError("Non-PSD input to alignment")
    floor = EA_RIDGE * max(float(d.sum()) / len(d), 1e-10)
    d = np.maximum(d, floor)
    return V * d**power @ V.T


def _align_donor(donor_cov, donor_r, target_r, target_train):
    """Align donor covariances to the target training covariance in CAR space."""
    src_unlab = _sym(Q.T @ np.mean(donor_r, axis=0) @ Q)
    tgt_unlab = _sym(Q.T @ np.mean(target_r[np.asarray(target_train, int)], axis=0) @ Q)
    A = _matrix_power_psd(tgt_unlab, 0.5) @ _matrix_power_psd(src_unlab, -0.5)
    result = {}
    for c in (-1, 1):
        mapped = _sym(A @ (Q.T @ donor_cov[c] @ Q) @ A.T)
        full = _sym(Q @ mapped @ Q.T)
        t = float(np.trace(full))
        if t <= 1e-20:
            raise ArithmeticError("Aligned covariance trace collapsed")
        result[c] = full / t
    return result


def _csp_solve(covs, penalty=None, lam=0.0):
    a = _sym(Q.T @ covs[1] @ Q)
    b = _sym(Q.T @ covs[-1] @ Q)
    p = np.zeros((N_CHANNELS - 1, N_CHANNELS - 1)) if penalty is None else _sym(penalty)
    total = _sym(a + b + lam * p)
    ev, U = eigh(total, check_finite=True)
    if ev[-1] <= 0:
        raise ValueError("Nonpositive CSP covariance")
    good = ev > RANK_RTOL * ev[-1]
    rank = int(good.sum())
    if rank < 4:
        raise ValueError("Insufficient spatial rank")
    white = U[:, good] / np.sqrt(ev[good])[None, :]
    out = []
    for cm in (a, b):
        z = _sym(white.T @ cm @ white)
        _, V = eigh(z, check_finite=True)
        out.append(Q @ white @ V[:, -PAIRS:][:, ::-1])
    W = np.column_stack(out)
    for j in range(W.shape[1]):
        if W[np.argmax(np.abs(W[:, j])), j] < 0:
            W[:, j] *= -1
    if not np.isfinite(W).all() or np.abs(W.sum(axis=0)).max() > 1e-08:
        raise ArithmeticError("Invalid CSP filters")
    return W, rank


def _subspace_penalty(donor_cov, target_cov):
    W, _ = _csp_solve(donor_cov)
    U, _ = np.linalg.qr(Q.T @ W, mode="reduced")
    P = _sym(np.eye(N_CHANNELS - 1) - U @ U.T)
    eig = np.linalg.eigvalsh(P)
    if eig.min() < -1e-09:
        raise ArithmeticError("Subspace penalty not PSD")
    scale = float(np.trace(target_cov[-1] + target_cov[1])) / max(
        float(np.trace(P)), 1e-15
    )
    return P * scale


def regularization_grid(method):
    """Return the candidate transfer weights for a method."""
    if method not in METHODS:
        raise KeyError(method)
    if method == "TARGET_ONLY_CSP":
        return (0.0,)
    if method == "DONOR_ZERO_SHOT_CSP":
        return (1.0,)
    return LAM_GRID


def fit_transfer_csp(target_r, target_y, train_idx, donor_r, donor_y, method, lam=None):
    """Fit a spatial filter using the specified target and donor training trials."""
    if method not in METHODS:
        raise KeyError(method)
    if lam is None:
        lam = regularization_grid(method)[0]
    lam = float(lam)
    if lam not in regularization_grid(method):
        raise ValueError("Lambda is outside the candidate grid")
    if method == "TARGET_ONLY_CSP":
        target_r, target_y = _verify_r(target_r, target_y)
        t = class_cov(target_r, target_y, train_idx)
        W, rank = _csp_solve(t)
        return (
            W,
            dict(
                method=method,
                lambda_=0.0,
                effective_rank=rank,
                uses_target_labels=True,
                target_train_size=int(len(train_idx)),
                donor_train_size=0,
                donor_alignment="none",
            ),
        )
    donor_r, donor_y = _verify_r(donor_r, donor_y)
    d = class_cov(donor_r, donor_y, np.arange(len(donor_y)))
    if method == "DONOR_ZERO_SHOT_CSP":
        W, rank = _csp_solve(d)
        return (
            W,
            dict(
                method=method,
                lambda_=1.0,
                effective_rank=rank,
                uses_target_labels=False,
                target_train_size=0,
                donor_train_size=len(donor_y),
                donor_alignment="none",
            ),
        )
    target_r, target_y = _verify_r(target_r, target_y)
    t = class_cov(target_r, target_y, train_idx)
    if method == "PAIRWISE_COV_SHRINK_CSP":
        shared = {c: (1 - lam) * t[c] + lam * d[c] for c in (-1, 1)}
        W, rank = _csp_solve(shared)
        alignment = "none"
    elif method == "PAIRWISE_EA_CSP":
        aligned = _align_donor(d, donor_r, target_r, train_idx) if lam > 0 else d
        shared = {c: (1 - lam) * t[c] + lam * aligned[c] for c in (-1, 1)}
        W, rank = _csp_solve(shared)
        alignment = "donor-to-target-train"
    elif method == "PAIRWISE_SUBSPACE_REG_CSP":
        penalty = _subspace_penalty(d, t) if lam > 0 else None
        W, rank = _csp_solve(t, penalty, lam)
        alignment = "donor-filter-subspace"
    else:
        raise KeyError(method)
    return (
        W,
        dict(
            method=method,
            lambda_=lam,
            effective_rank=rank,
            uses_target_labels=True,
            target_train_size=int(len(train_idx)),
            donor_train_size=len(donor_y),
            donor_alignment=alignment,
        ),
    )


def features_from_csp(r, W):
    """Compute four log-relative variance features."""
    r = np.asarray(r, np.float64)
    W = np.asarray(W, np.float64)
    if (
        r.ndim != 3
        or r.shape[1:] != (N_CHANNELS, N_CHANNELS)
        or W.shape != (N_CHANNELS, 2 * PAIRS)
    ):
        raise ValueError("Expected [N,59,59] and W[59,4]")
    if np.abs(W.sum(axis=0)).max() > 1e-08:
        raise ArithmeticError("Non-CAR filters")
    v = np.einsum("ci,ncd,di->ni", W, r, W, optimize=True)
    if v.min() < -1e-09:
        raise ArithmeticError("Negative projected covariance")
    v = np.maximum(v, 1e-14)
    return np.log(v / np.maximum(v.sum(axis=1, keepdims=True), 1e-14))


def subspace_overlap(W, V):
    """Measure the mean squared canonical cosine between filter subspaces."""
    a, _ = np.linalg.qr(W, mode="reduced")
    b, _ = np.linalg.qr(V, mode="reduced")
    return float(np.linalg.norm(a.T @ b, ord="fro") ** 2 / 4.0)


def _build_feature_fold(s, method, o, R, y, S, yd, fold):
    trials = []
    if method == "DONOR_ZERO_SHOT_CSP":
        W, info = fit_transfer_csp(None, None, None, S, yd, method, 1.0)
        inner_feat = np.zeros((4, 200, 4), np.float32)
        chosen = 1.0
        scores = {"1": None}
    else:
        for lam in regularization_grid(method):
            scores_lam = []
            feat_inner = []
            for inner in fold["inner"]:
                a = np.asarray(inner["train_indices"], int)
                b = np.asarray(inner["validation_indices"], int)
                Wi, _ = fit_transfer_csp(R, y, a, S, yd, method, lam)
                Fi = features_from_csp(R, Wi).astype(np.float32)
                est = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
                est.fit(Fi[a], y[a])
                yp = est.predict(Fi[b])
                scores_lam.append(float(balanced_accuracy_score(y[b], yp)))
                feat_inner.append(Fi)
            trials.append(
                dict(
                    lam=float(lam),
                    score=float(np.mean(scores_lam)),
                    inner=np.asarray(feat_inner, np.float32),
                )
            )
        best = min(
            trials, key=lambda a: (-round(a["score"], TIE_SCORE_DECIMALS), a["lam"])
        )
        chosen = best["lam"]
        inner_feat = best["inner"]
        a = np.asarray(fold["train_indices"], int)
        W, info = fit_transfer_csp(R, y, a, S, yd, method, chosen)
        scores = {str(item["lam"]): item["score"] for item in trials}
    outer_feat = features_from_csp(R, W).astype(np.float32)
    return dict(
        outer_features=outer_feat,
        inner_features=inner_feat,
        weights=W,
        chosen_lambda=float(chosen),
        fold_metadata=dict(
            outer_fold=o, donor=DONOR[s], inner_bacc_by_lambda=scores, **info
        ),
    )


def _donor_only_model(cls, donor_r, donor_y):
    vals = []
    splits = list(
        StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED).split(
            np.arange(len(donor_y)), donor_y
        )
    )
    for v in (0, 1):
        scores = []
        for it, (tr, va) in enumerate(splits):
            W, _ = fit_transfer_csp(
                None, None, None, donor_r[tr], donor_y[tr], "DONOR_ZERO_SHOT_CSP", 1.0
            )
            F = features_from_csp(donor_r, W)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="X does not have valid feature names.*",
                    category=UserWarning,
                )
                est, shift = fit_xy(cls, v, F[tr], donor_y[tr], SEED + v + 71 * it)
                yp = predict_xy(est, shift, F[va])
            scores.append(float(balanced_accuracy_score(donor_y[va], yp)))
        vals.append(float(np.mean(scores)))
    chosen = int(np.argmax(vals))
    W, _ = fit_transfer_csp(
        None, None, None, donor_r, donor_y, "DONOR_ZERO_SHOT_CSP", 1.0
    )
    F = features_from_csp(donor_r, W)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names.*",
            category=UserWarning,
        )
        est, shift = fit_xy(cls, chosen, F, donor_y, SEED + chosen + 999)
    return W, est, shift, chosen, vals


def _classifier_results(s, method, cls, R, y, S, yd, CV, features):
    X = np.stack([f["outer_features"] for f in features])
    Xi = np.stack([f["inner_features"] for f in features])
    lams = np.asarray([f["chosen_lambda"] for f in features])
    folds = []
    pred = []
    choices = []
    if method == "DONOR_ZERO_SHOT_CSP":
        Ws, source_est, source_shift, source_v, source_scores = _donor_only_model(
            cls, S, yd
        )
    for o, fold in enumerate(CV["subjects"][s]["outer"]):
        tr = np.asarray(fold["train_indices"], int)
        te = np.asarray(fold["test_indices"], int)
        if method == "DONOR_ZERO_SHOT_CSP":
            chosen = source_v
            scores = source_scores
            if not np.allclose(X[o], features_from_csp(R, Ws), atol=2e-6):
                raise ValueError("Donor filter features differ")
            yp = predict_xy(source_est, source_shift, X[o, te])
            sc = score_xy(source_est, source_shift, X[o, te])
            model_train_subject = DONOR[s]
            n_model_train = len(yd)
            source_tuning = "donor-only-4fold"
        else:
            scores = []
            for v in (0, 1):
                vals = []
                for it, inner in enumerate(fold["inner"]):
                    a = np.asarray(inner["train_indices"], int)
                    b = np.asarray(inner["validation_indices"], int)
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="X does not have valid feature names.*",
                            category=UserWarning,
                        )
                        est, shift = fit_xy(
                            cls, v, Xi[o, it, a], y[a], SEED + 1000 * o + 71 * it + v
                        )
                        yp_inner = predict_xy(est, shift, Xi[o, it, b])
                    vals.append(float(balanced_accuracy_score(y[b], yp_inner)))
                scores.append(float(np.mean(vals)))
            chosen = int(np.argmax(scores))
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="X does not have valid feature names.*",
                    category=UserWarning,
                )
                est, shift = fit_xy(
                    cls, chosen, X[o, tr], y[tr], SEED + o + 101 * chosen
                )
                yp = predict_xy(est, shift, X[o, te])
                sc = score_xy(est, shift, X[o, te])
            model_train_subject = s
            n_model_train = len(tr)
            source_tuning = "target-inner-4fold"
        tn, fp, fn, tp = confusion_matrix(y[te], yp, labels=[-1, 1]).ravel()
        folds.append(
            dict(
                subject=s,
                donor=DONOR[s],
                task=TASK[s],
                method=method,
                classifier=cls,
                outer_fold=o,
                chosen_lambda=float(lams[o]),
                selected_variant=chosen,
                inner_variant0_bacc=scores[0],
                inner_variant1_bacc=scores[1],
                balanced_accuracy=float(balanced_accuracy_score(y[te], yp)),
                accuracy=float(accuracy_score(y[te], yp)),
                tn=int(tn),
                fp=int(fp),
                fn=int(fn),
                tp=int(tp),
                n_model_train=n_model_train,
                n_target_train_labels_used=(
                    0 if method == "DONOR_ZERO_SHOT_CSP" else 160
                ),
                n_test=len(te),
                training_subject=model_train_subject,
                selection_cv=source_tuning,
            )
        )
        choices.append(
            dict(
                subject=s,
                donor=DONOR[s],
                method=method,
                classifier=cls,
                outer_fold=o,
                selected_variant=chosen,
                chosen_lambda=float(lams[o]),
                inner_variant0_bacc=scores[0],
                inner_variant1_bacc=scores[1],
                selection_cv=source_tuning,
            )
        )
        pred.extend(
            (
                dict(
                    subject=s,
                    donor=DONOR[s],
                    task=TASK[s],
                    method=method,
                    classifier=cls,
                    outer_fold=o,
                    trial_id=int(idx),
                    y_true=int(y[idx]),
                    y_pred=int(yp[j]),
                    score=_finite_or_none(sc[j]),
                )
                for j, idx in enumerate(te)
            )
        )
    if len(folds) != 5 or len(pred) != 200:
        raise ValueError("Incomplete outer-fold predictions")
    return folds, pred, choices


def metrics_from_predictions(g):
    """Compute held-out binary classification metrics for one fold."""
    y = g.y_true.to_numpy(int)
    p = g.y_pred.to_numpy(int)
    score = pd.to_numeric(g.score, errors="coerce").to_numpy(float)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[-1, 1]).ravel()

    def ratio(a, b):
        return float(a / b) if b > 0 else np.nan

    auc = (
        float(roc_auc_score(y == 1, score))
        if len(np.unique(y)) == 2 and np.isfinite(score).all()
        else np.nan
    )
    ap = (
        float(average_precision_score(y == 1, score))
        if len(np.unique(y)) == 2 and np.isfinite(score).all()
        else np.nan
    )
    return dict(
        n_trials=len(y),
        accuracy=float(accuracy_score(y, p)),
        balanced_accuracy=float(balanced_accuracy_score(y, p)),
        sensitivity=ratio(tp, tp + fn),
        specificity=ratio(tn, tn + fp),
        precision=ratio(tp, tp + fp),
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


def _low_calibration_rows(s, method, R, y, S, yd, CV, CAL):
    rows = []
    for outer, fold in enumerate(CV["subjects"][s]["outer"]):
        te = np.asarray(fold["test_indices"], int)
        for k in LOW_SIZES:
            for item in CAL["subjects"][s][str(outer)][str(k)]:
                tr = np.asarray(item["train_indices"], int)
                if len(tr) != 2 * k or np.intersect1d(tr, te).size:
                    raise ValueError("Invalid calibration subset")
                lam = 0.0 if method == "TARGET_ONLY_CSP" else DEFAULT_LAM
                W, _ = fit_transfer_csp(R, y, tr, S, yd, method, lam)
                F = features_from_csp(R, W)
                for cls in LOW_MODELS:
                    est, shift = fit_xy(
                        cls,
                        0,
                        F[tr],
                        y[tr],
                        SEED + outer + k + 1000 * int(item["repeat"]),
                    )
                    pred = predict_xy(est, shift, F[te])
                    rows.append(
                        dict(
                            subject=s,
                            donor=DONOR[s],
                            method=method,
                            outer_fold=outer,
                            k_per_class=k,
                            repeat=int(item["repeat"]),
                            selected_lambda=lam,
                            classifier=cls,
                            balanced_accuracy=float(
                                balanced_accuracy_score(y[te], pred)
                            ),
                            n_test=len(te),
                        )
                    )
    if len(rows) != 130:
        raise ValueError("Unexpected number of calibration records")
    return rows


def _shuffle_rows(s, m, which, R, y, S, yd, CV):
    rows = []
    for outer, fold in enumerate(CV["subjects"][s]["outer"]):
        tr = np.asarray(fold["train_indices"], int)
        te = np.asarray(fold["test_indices"], int)
        for rep in range(NULL_REPS):
            rng = np.random.default_rng(
                SEED
                + 100003 * HUMAN.index(s)
                + 1019 * outer
                + 373 * rep
                + (13 if which == "donor" else 0)
            )
            yt = y.copy()
            ys = yd.copy()
            if which == "target":
                yt[tr] = rng.permutation(yt[tr])
            else:
                ys = rng.permutation(ys)
            lam = (
                0.0
                if m == "TARGET_ONLY_CSP"
                else 1.0 if m == "DONOR_ZERO_SHOT_CSP" else DEFAULT_LAM
            )
            W, _ = (
                fit_transfer_csp(R, yt, tr, S, ys, m, lam)
                if m != "DONOR_ZERO_SHOT_CSP"
                else fit_transfer_csp(None, None, None, S, ys, m, lam)
            )
            if m == "DONOR_ZERO_SHOT_CSP":
                SF = features_from_csp(S, W)
                TF = features_from_csp(R, W)
                est, shift = fit_xy("SHRINK_LDA", 0, SF, ys, SEED + outer + rep)
            else:
                TF = features_from_csp(R, W)
                est, shift = fit_xy("SHRINK_LDA", 0, TF[tr], yt[tr], SEED + outer + rep)
            pred = predict_xy(est, shift, TF[te])
            rows.append(
                dict(
                    subject=s,
                    donor=DONOR[s],
                    method=m,
                    outer_fold=outer,
                    rep=rep,
                    shuffled_labels=which,
                    balanced_accuracy=float(balanced_accuracy_score(y[te], pred)),
                )
            )
    if len(rows) != 25:
        raise ValueError("Unexpected number of shuffle records")
    return rows


def _finite_or_none(value):
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def load_subject_covariances(root, splits):
    """Read the human recordings and check task and channel correspondence."""
    recordings = {}
    for subject in HUMAN:
        path = (
            Path(root)
            / "Results"
            / "N01"
            / "Cached Epochs"
            / f"N01_BCI_MI_Subject_{subject}_8-30Hz_CAR_100Hz.npz"
        )
        with np.load(path, allow_pickle=False) as data:
            x = np.asarray(data["X"], np.float32)[:, :, 50:350].copy()
            y = np.asarray(data["y"], np.int8).copy()
            names = data["channel_names"].astype(str).copy()
            if x.shape != (200, N_CHANNELS, N_TIME) or len(names) != N_CHANNELS:
                raise ValueError(f"Unexpected epoch dimensions for {subject}")
            if int(data["fs"][0]) != 100 or not bool(data["car_applied"][0]):
                raise ValueError(f"Unexpected sampling rate or reference for {subject}")
            if tuple(data["filter_hz"]) != (8.0, 30.0):
                raise ValueError(f"Unexpected filter band for {subject}")
            if tuple(data["task_names"]) != tuple(
                splits["subjects"][subject]["task_pair"]
            ):
                raise ValueError(f"Task labels differ for {subject}")
        r = trial_covariances(x)
        _verify_r(r, y)
        for fold in splits["subjects"][subject]["outer"]:
            tr = np.asarray(fold["train_indices"], int)
            te = np.asarray(fold["test_indices"], int)
            if len(tr) != 160 or len(te) != 40 or np.intersect1d(tr, te).size:
                raise ValueError(f"Invalid outer fold for {subject}")
            if (y[tr] == 1).sum() != 80 or (y[tr] == -1).sum() != 80:
                raise ValueError(f"Unbalanced training fold for {subject}")
        recordings[subject] = (r, y, names)
    for subject, donor in DONOR.items():
        if TASK[subject] != TASK[donor] or tuple(
            splits["subjects"][subject]["task_pair"]
        ) != tuple(splits["subjects"][donor]["task_pair"]):
            raise ValueError(f"Incompatible task pair: {subject}, {donor}")
        if not np.array_equal(recordings[subject][2], recordings[donor][2]):
            raise ValueError(f"Channel order differs for {subject} and {donor}")
    return recordings


def run_transfer_benchmark(recordings, splits, classifiers=CLASSIFIERS):
    """Fit the five transfer methods and evaluate the nested classifier variants."""
    folds = []
    predictions = []
    selection = []
    selected_lambda = []
    stability = []
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(
            total=len(HUMAN) * len(METHODS) * (len(classifiers) + 1),
            desc="Transfer CSP benchmark",
            unit="fit group",
        ) as progress:
            for subject in HUMAN:
                r, y, _ = recordings[subject]
                donor_r, donor_y, _ = recordings[DONOR[subject]]
                for method in METHODS:
                    features = [
                        _build_feature_fold(
                            subject, method, o, r, y, donor_r, donor_y, fold
                        )
                        for o, fold in enumerate(splits["subjects"][subject]["outer"])
                    ]
                    for o, feature in enumerate(features):
                        info = feature["fold_metadata"]
                        selected_lambda.append(
                            dict(
                                subject=subject,
                                donor=DONOR[subject],
                                task=TASK[subject],
                                method=method,
                                outer_fold=o,
                                selected_lambda=feature["chosen_lambda"],
                                n_target_train_labels_used=int(
                                    info["target_train_size"]
                                ),
                                donor_alignment=info["donor_alignment"],
                                inner_scores=json.dumps(info["inner_bacc_by_lambda"]),
                            )
                        )
                    for i in range(5):
                        for j in range(i + 1, 5):
                            stability.append(
                                dict(
                                    subject=subject,
                                    donor=DONOR[subject],
                                    method=method,
                                    outer_i=i,
                                    outer_j=j,
                                    mean_squared_canonical_cosine=subspace_overlap(
                                        features[i]["weights"], features[j]["weights"]
                                    ),
                                )
                            )
                    progress.update(1)
                    for classifier in classifiers:
                        f, p, m = _classifier_results(
                            subject,
                            method,
                            classifier,
                            r,
                            y,
                            donor_r,
                            donor_y,
                            splits,
                            features,
                        )
                        folds.extend(f)
                        predictions.extend(p)
                        selection.extend(m)
                        progress.update(1)
    return (
        pd.DataFrame(folds).sort_index(axis=1),
        pd.DataFrame(predictions).sort_index(axis=1),
        pd.DataFrame(selection).sort_index(axis=1),
        pd.DataFrame(selected_lambda),
        pd.DataFrame(stability),
    )


def compute_diagnostic_metrics(predictions):
    """Summarize within-fold prediction metrics by subject and classifier."""
    fold_rows = []
    subject_rows = []
    groups = predictions.groupby(["subject", "method", "classifier"], sort=False)
    for (subject, method, classifier), group in tqdm(
        groups, desc="Held-out metrics", unit="model"
    ):
        if len(group) != 200 or sorted(group.trial_id.tolist()) != list(range(200)):
            raise ValueError(
                f"Unexpected held-out trial coverage for {subject}/{method}/{classifier}"
            )
        keys = dict(
            subject=subject,
            donor=DONOR[subject],
            task=TASK[subject],
            method=method,
            classifier=classifier,
        )
        rows = []
        for outer, part in group.groupby("outer_fold"):
            if len(part) != 40:
                raise ValueError("Expected 40 held-out trials per fold")
            rec = dict(**keys, outer_fold=int(outer), **metrics_from_predictions(part))
            rows.append(rec)
            fold_rows.append(rec)
        if len(rows) != 5:
            raise ValueError("Expected five outer folds")
        item = dict(keys)
        for key in (
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "macro_f1",
            "mcc",
            "cohens_kappa",
            "roc_auc",
            "average_precision",
            "score_coverage",
        ):
            values = [rec[key] for rec in rows]
            item[key] = (
                float(np.nanmean(values))
                if any(np.isfinite(v) for v in values)
                else np.nan
            )
        for key in ("tn", "fp", "fn", "tp"):
            item[key] = int(sum(rec[key] for rec in rows))
        subject_rows.append(item)
    fold_metrics = pd.DataFrame(fold_rows)
    subject_metrics = pd.DataFrame(subject_rows)
    human_metrics = subject_metrics.groupby(
        ["method", "classifier"], as_index=False
    ).mean(numeric_only=True)
    return fold_metrics, subject_metrics, human_metrics


def paired_comparisons(root, subject_metrics):
    """Compare each target to its target-only and matched N02 classifiers."""
    target = subject_metrics[subject_metrics.method == "TARGET_ONLY_CSP"][
        ["subject", "classifier", "balanced_accuracy"]
    ].rename(columns={"balanced_accuracy": "target_only_bacc"})
    delta = subject_metrics.merge(
        target, on=["subject", "classifier"], validate="many_to_one"
    )
    delta["delta_vs_target_only"] = delta.balanced_accuracy - delta.target_only_bacc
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
    paired = delta.merge(
        base, on=["subject", "classifier"], how="left", validate="many_to_one"
    )
    if paired.n02_bacc.isna().any():
        raise ValueError("Missing matched N02 classifier")
    paired["delta_vs_n02"] = paired.balanced_accuracy - paired.n02_bacc
    return paired, delta


def run_low_calibration_sensitivity(recordings, splits, calibration):
    """Evaluate the four target-trained methods on matched calibration subsets."""
    if tuple(calibration["class_counts_per_subset"]) != LOW_SIZES or set(
        calibration["subjects"]
    ) != set(HUMAN):
        raise ValueError("Unexpected calibration subsets")
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for subject in tqdm(HUMAN, desc="Low calibration", unit="participant"):
            r, y, _ = recordings[subject]
            donor_r, donor_y, _ = recordings[DONOR[subject]]
            for method in TARGET_METHODS:
                rows.extend(
                    _low_calibration_rows(
                        subject, method, r, y, donor_r, donor_y, splits, calibration
                    )
                )
    return pd.DataFrame(rows).sort_index(axis=1)


def run_label_shuffle_controls(recordings, splits):
    """Permute target training labels or donor labels in separate controls."""
    target_rows = []
    donor_rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for subject in tqdm(HUMAN, desc="Label shuffle", unit="participant"):
            r, y, _ = recordings[subject]
            donor_r, donor_y, _ = recordings[DONOR[subject]]
            for which, methods, rows in (
                ("target", TARGET_METHODS, target_rows),
                ("donor", TRANSFER_METHODS, donor_rows),
            ):
                for method in methods:
                    rows.extend(
                        _shuffle_rows(
                            subject, method, which, r, y, donor_r, donor_y, splits
                        )
                    )
    return pd.DataFrame(target_rows).sort_index(axis=1), pd.DataFrame(
        donor_rows
    ).sort_index(axis=1)
