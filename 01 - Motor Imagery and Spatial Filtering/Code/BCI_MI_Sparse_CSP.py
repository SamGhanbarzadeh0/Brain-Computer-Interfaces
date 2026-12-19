"""Sparse common spatial patterns with physical sensor selection."""

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import eigh, null_space
from scipy.optimize import minimize
from scipy.stats import hypergeom
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from BCI_MI_Data_Prep import N_CHANNELS, SUBJECTS
from BCI_MI_Preprocessing import HUMAN_SUBJECTS
from BCI_MI_Classifier_Registry import CLASSIFIERS, fit_xy, predict_xy, score_xy

METHODS = (
    "UNIVARIATE_CSP_TOPK", "CSP_FILTER_RANK_TOPK", "CSP_RECURSIVE_ELIM_TOPK",
    "GROUP_IRLS_CSP_TOPK", "SCSP_L1L2_TOPK",
)
SEED = 20261120
FS = 100
HUMAN = tuple(s for s in SUBJECTS if s in HUMAN_SUBJECTS)
LOW_SIZES = (10, 20, 40, 60, 80)
LOW_MODELS = ("SHRINK_LDA", "SVM_LINEAR")
NULL_REPS = 5
RAND_REPS = 5
K_GRID = (8, 16, 32)
LOW_K_FIXED = 16
PAIRS = 2
RANK_RTOL = 1e-12
GROUP_LAMBDA = 0.003
GROUP_LAMBDA_GRID = (0.0, 0.003, 0.03)
SCSP_LAMBDA = 0.03
SCSP_LAMBDA_GRID = (0.0, 0.03, 0.12)
GROUP_EPS = 0.08
GROUP_ITERATIONS = 5
SCSP_SMOOTH_EPS = 1e-3
SCSP_MAXITER = 400
Q = np.asarray(null_space(np.ones((1, N_CHANNELS))), dtype=np.float64)


def trial_covariances(x):
    """Compute trace-normalized trial covariances from filtered EEG."""
    x = np.asarray(x, np.float64)
    if x.ndim != 3 or x.shape[1:] != (59, 300) or (not np.isfinite(x).all()):
        raise ValueError("Expected finite N01 EEG [n,59,300]")
    x = x - x.mean(axis=-1, keepdims=True)
    r = np.matmul(x, x.transpose(0, 2, 1)) / x.shape[-1]
    r = 0.5 * (r + r.transpose(0, 2, 1))
    tr = np.trace(r, axis1=1, axis2=2)
    if not (tr > 1e-20).all():
        raise ValueError("Nonpositive trial variance")
    return r / tr[:, None, None]


def _checked_channels(channels):
    """Validate and sort retained physical channel indices."""
    s = np.asarray(channels, dtype=int)
    if (s.ndim != 1 or len(s) < PAIRS * 2 + 1
            or len(np.unique(s)) != len(s) or np.any(s < 0)
            or np.any(s >= N_CHANNELS)):
        raise ValueError("Invalid selected physical sensors")
    return np.sort(s)


def subset_covariances(r, channels):
    """Re-reference the retained sensors and normalize each covariance by its trace."""
    s = _checked_channels(channels)
    arr = np.asarray(r, np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (59, 59) or (not np.isfinite(arr).all()):
        raise ValueError("Expected finite 59-channel trial covariances")
    b = arr[:, s][:, :, s].copy()
    mr = b.mean(axis=1, keepdims=True)
    mc = b.mean(axis=2, keepdims=True)
    b = b - mr - mc + b.mean(axis=(1, 2), keepdims=True)
    b = 0.5 * (b + b.transpose(0, 2, 1))
    tr = np.trace(b, axis1=1, axis2=2)
    if not (tr > 1e-18).all():
        raise ValueError("Zero K-CAR subset variance")
    return b / tr[:, None, None]


def _csp_ends(a, b, pairs=PAIRS):
    """Solve CSP in the fixed CAR subspace and orient the spatial filters."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.ndim != 2 or a.shape != b.shape or a.shape[0] != a.shape[1]:
        raise ValueError("CSP class shapes")
    k = len(a)
    q = Q if k == 59 else np.asarray(null_space(np.ones((1, k))), float)
    ac = q.T @ (0.5 * (a + a.T)) @ q
    bc = q.T @ (0.5 * (b + b.T)) @ q
    cov = 0.5 * (ac + bc + ac.T + bc.T)
    ev, U = eigh(cov, check_finite=True)
    if ev[-1] <= 0:
        raise ValueError("Invalid positive covariance")
    good = ev > RANK_RTOL * ev[-1]
    rk = int(good.sum())
    if rk < 2 * pairs:
        raise ValueError("Insufficient K-CAR spatial rank")
    white = U[:, good] / np.sqrt(ev[good])[None, :]
    Ap = white.T @ ac @ white
    Ap = 0.5 * (Ap + Ap.T)
    _, V = eigh(Ap, check_finite=True)
    ws = q @ white @ V[:, np.r_[0:pairs, rk - pairs:rk]]
    for i in range(ws.shape[1]):
        imax = int(np.argmax(np.abs(ws[:, i])))
        if ws[imax, i] < 0:
            ws[:, i] *= -1
    if np.max(np.abs(np.sum(ws, axis=0))) > 1e-08:
        raise ArithmeticError("K-CAR zero-sum constraint")
    return (ws, rk)


def _class_cov(r, y, idx):
    """Estimate the two class covariances from the training indices."""
    tr = np.asarray(idx, int)
    y = np.asarray(y, int)
    if (tr.ndim != 1 or len(tr) == 0 or len(tr) != len(np.unique(tr))
            or tr.min() < 0 or tr.max() >= len(y)):
        raise ValueError("Invalid training indices")
    if r.shape != (len(y), 59, 59) or not np.isfinite(r).all():
        raise ValueError("Covariance shape")
    yp = y[tr]
    if not np.isin(yp, (-1, 1)).all() or min((yp == 1).sum(), (yp == -1).sum()) < 5:
        raise ValueError("At least five training trials in each class")
    return (
        r[tr[yp == 1]].mean(axis=0, dtype=np.float64),
        r[tr[yp == -1]].mean(axis=0, dtype=np.float64),
    )


def _stable_topk(values, k):
    """Rank sensors by score, favoring the smaller index on ties."""
    v = np.nan_to_num(np.asarray(values, float), nan=-np.inf)
    return np.sort(np.lexsort((np.arange(len(v)), -v))[:k])


def _importance(W):
    """Compute summed squared unit-norm filter loadings."""
    a = np.asarray(W, float)
    a = a / np.maximum(np.linalg.norm(a, axis=0, keepdims=True), 1e-15)
    return np.sum(a * a, axis=1)


def _univariate(a, b):
    """Measure absolute log-variance contrast at each sensor."""
    u = np.maximum(np.diag(a), 1e-12)
    v = np.maximum(np.diag(b), 1e-12)
    return np.abs(np.log(u / v))


def _group_irls_scores(a, b, lam=GROUP_LAMBDA, n_iter=GROUP_ITERATIONS):
    """Estimate sensor importance using iteratively reweighted group penalties."""
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("Group lambda must be nonnegative")
    ar = Q.T @ a @ Q
    br = Q.T @ b @ Q
    s = 0.5 * (ar + br + ar.T + br.T)
    ev, U = eigh(s)
    good = ev > RANK_RTOL * ev[-1]
    if int(good.sum()) < 4:
        raise ValueError("Group IRLS rank")
    white = U[:, good] / np.sqrt(ev[good])[None, :]
    aa = white.T @ ar @ white
    bb = white.T @ br @ white
    aa = 0.5 * (aa + aa.T)
    bb = 0.5 * (bb + bb.T)
    qwhite = Q @ white

    def top2(H):
        _, V = eigh(0.5 * (H + H.T), subset_by_index=[H.shape[0] - 2, H.shape[0] - 1])
        return white @ V[:, ::-1]
    Vp = top2(aa)
    Vm = top2(bb)
    for _ in range(n_iter):
        rows = Q @ np.column_stack((Vp, Vm))
        norms = np.linalg.norm(rows, axis=1)
        wd = 1 / np.sqrt(norms * norms + GROUP_EPS ** 2)
        K = qwhite.T * wd @ qwhite
        Vp = top2(aa - lam * K)
        Vm = top2(bb - lam * K)
    ws = Q @ np.column_stack((Vp, Vm))
    return (
        np.linalg.norm(ws, axis=1),
        {"group_lambda": float(lam), "group_eps": GROUP_EPS,
         "n_group_iterations": int(n_iter)},
    )


def _scsp_obj_grad(z, cm, spatial, lam):
    """Evaluate the Rayleigh objective and smoothed L1/L2 gradient."""
    z = np.asarray(z, float)
    zz = float(z @ z)
    if zz < 1e-20:
        return (100000000.0, np.zeros_like(z))
    mat = cm @ z
    variance = float(z @ mat) / zz
    g_var = -2 * (mat - variance * z) / zz
    w = spatial @ z
    sq = np.sqrt(w * w + SCSP_SMOOTH_EPS ** 2)
    l2 = max(float(np.linalg.norm(w)), 1e-12)
    l1 = float(np.sum(sq))
    penalty = l1 / l2
    grad_w = w / (sq * l2) - l1 / l2 ** 3 * w
    return (float(-variance + lam * penalty), g_var + lam * (spatial.T @ grad_w))


def _scsp_l1l2_scores(a, b, lam=SCSP_LAMBDA):
    """Fit two class-directed spatial filters with a smooth L1/L2 penalty."""
    lam = float(lam)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("SCSP lambda must be nonnegative")
    ar = Q.T @ a @ Q
    br = Q.T @ b @ Q
    ss = 0.5 * (ar + br + ar.T + br.T)
    vals, U = eigh(ss)
    good = vals > RANK_RTOL * vals[-1]
    if np.sum(good) < 4:
        raise ValueError("SCSP whitening rank")
    white = U[:, good] / np.sqrt(vals[good])[None, :]
    A = white.T @ ar @ white
    B = white.T @ br @ white
    A = 0.5 * (A + A.T)
    B = 0.5 * (B + B.T)
    spatial = Q @ white
    out = []
    states = []
    for cm in (A, B):
        eig, V = eigh(cm)
        start = V[:, -1].copy()
        if lam == 0:
            u = start
            info = {"success": True, "iterations": 0,
                    "objective": float(-eig[-1]), "source": "CSP eigenvector"}
        else:

            def obj_grad(z):
                return _scsp_obj_grad(z, cm, spatial, lam)
            result = minimize(
                obj_grad, start, jac=True, method="L-BFGS-B",
                options={"maxiter": SCSP_MAXITER, "ftol": 1e-8, "gtol": 1e-5},
            )
            if not np.isfinite(result.fun):
                raise ArithmeticError("Nonfinite SCSP objective")
            baseline = obj_grad(start)[0]
            u = result.x if result.fun <= baseline + 1e-10 else start
            info = {"success": bool(result.success), "iterations": int(result.nit),
                    "objective": float(min(result.fun, baseline)),
                    "source": "penalized L1/L2"}
        w = spatial @ u
        w = w / max(np.linalg.norm(w), 1e-15)
        out.append(abs(w))
        states.append(info)
    return (
        np.sum(out, axis=0),
        {"scsp_lambda": lam, "scsp_smooth_eps": SCSP_SMOOTH_EPS,
         "optimizer_states": states, "objective": "Rayleigh + L1/L2"},
    )


def _rfe(a, b, k):
    """Eliminate the least important sensors in successive CSP fits."""
    remaining = np.arange(N_CHANNELS, dtype=int)
    trace = []
    while len(remaining) > k:
        ai = a[np.ix_(remaining, remaining)]
        bi = b[np.ix_(remaining, remaining)]
        W, _ = _csp_ends(ai, bi)
        scores = _importance(W)
        ndrop = min(len(remaining) - k, max(1, int(np.ceil((len(remaining) - k) * 0.36))))
        worst = np.lexsort((remaining, scores))[:ndrop]
        remaining = np.delete(remaining, worst)
        trace.append(len(remaining))
    return (np.sort(remaining), trace)


def regularization_grid(method):
    """Return the penalty candidates for a channel-selection method."""
    if method == "GROUP_IRLS_CSP_TOPK":
        return GROUP_LAMBDA_GRID
    if method == "SCSP_L1L2_TOPK":
        return SCSP_LAMBDA_GRID
    return (0.0,)


def fit_sparse_csp(r, y, train_indices, method, k=16, lam=None):
    """Select exactly k sensors from training trials and fit two CSP filter pairs."""
    if method not in METHODS:
        raise KeyError(method)
    if k not in K_GRID:
        raise ValueError("K outside predefined K_GRID")
    if lam is None:
        lam = SCSP_LAMBDA if method == "SCSP_L1L2_TOPK" else GROUP_LAMBDA
    a, b = _class_cov(r, y, train_indices)
    details = {"method": method, "requested_k": int(k), "n_train": int(len(train_indices))}
    if method == "UNIVARIATE_CSP_TOPK":
        selection = _stable_topk(_univariate(a, b), k)
    elif method == "CSP_FILTER_RANK_TOPK":
        w, _ = _csp_ends(a, b)
        selection = _stable_topk(_importance(w), k)
    elif method == "CSP_RECURSIVE_ELIM_TOPK":
        selection, trace = _rfe(a, b, k)
        details["elimination_trace"] = trace
    elif method == "GROUP_IRLS_CSP_TOPK":
        scores, extra = _group_irls_scores(a, b, lam)
        selection = _stable_topk(scores, k)
        details.update(extra)
    else:
        scores, extra = _scsp_l1l2_scores(a, b, lam)
        selection = _stable_topk(scores, k)
        details.update(extra)
    rs = subset_covariances(r, selection)
    idx = np.asarray(train_indices, int)
    yy = np.asarray(y, int)
    cp = rs[idx[yy[idx] == 1]].mean(axis=0)
    cn = rs[idx[yy[idx] == -1]].mean(axis=0)
    ws, rk = _csp_ends(cp, cn)
    W = np.zeros((59, 4), dtype=np.float64)
    W[selection] = ws
    if np.max(abs(W.sum(axis=0))) > 1e-08:
        raise ArithmeticError("Excluded-channel reference leaked")
    details.update(
        selected_channels=selection.astype(int).tolist(), effective_rank=int(rk),
        realized_k=int(k),
        selected_sensor_mask=np.isin(np.arange(59), selection).astype(int).tolist(),
        feature_reference="K-only CAR and K-trace normalization",
        nonzero_sensors=int(np.count_nonzero(np.linalg.norm(W, axis=1) > 1e-12)),
    )
    return (W, details)


def fit_random_k_csp(r, y, tr, k, seed):
    """Fit CSP on a randomly selected set of k physical sensors."""
    _class_cov(r, y, tr)
    rng = np.random.default_rng(seed)
    selection = np.sort(rng.choice(N_CHANNELS, size=k, replace=False))
    rs = subset_covariances(r, selection)
    idx = np.asarray(tr, int)
    yy = np.asarray(y, int)
    a = rs[idx[yy[idx] == 1]].mean(axis=0)
    b = rs[idx[yy[idx] == -1]].mean(axis=0)
    ws, rk = _csp_ends(a, b)
    W = np.zeros((59, 4))
    W[selection] = ws
    return W, {
        "selected_channels": selection.tolist(), "realized_k": int(k),
        "effective_rank": int(rk),
    }


def features_from_csp(r, W, selected_channels=None):
    """Compute four log-relative variances using only the retained sensors."""
    W = np.asarray(W, float)
    if W.shape != (N_CHANNELS, 4):
        raise ValueError("Expected [59,4] CSP weights")
    if selected_channels is None:
        s = np.flatnonzero(np.linalg.norm(W, axis=1) > 1e-12)
    else:
        s = selected_channels
    s = _checked_channels(s)
    outside = np.setdiff1d(np.arange(N_CHANNELS), s)
    if np.max(np.abs(W[outside])) > 1e-12:
        raise ValueError("Nonzero excluded sensor weight")
    ws = W[s]
    if max(abs(ws.sum(axis=0))) > 1e-08:
        raise ValueError("CSP does not cancel global CAR")
    rs = subset_covariances(r, s)
    v = np.einsum("ci,ncd,di->ni", ws, rs, ws, optimize=True)
    if np.min(v) < -1e-08:
        raise ArithmeticError("Negative projected variance")
    v = np.maximum(v, 1e-14)
    return np.log(v / v.sum(axis=1, keepdims=True))


def jaccard(a, b):
    """Return the Jaccard overlap between two sensor sets."""
    a = set(map(int, a))
    b = set(map(int, b))
    u = a | b
    return float(len(a & b) / len(u)) if u else 1.0


def load_subject_covariances(root, subject, splits):
    """Read one 100 Hz recording and compute its trial covariances."""
    path = (Path(root) / "Results" / "N01" / "Cached Epochs"
            / f"N01_BCI_MI_Subject_{subject}_8-30Hz_CAR_100Hz.npz")
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data["X"], np.float32)[:, :, 50:350].copy()
        y = np.asarray(data["y"], np.int8).copy()
        names = data["channel_names"].astype(str).copy()
        if x.shape != (200, 59, 300) or len(names) != 59 or int(data["fs"][0]) != FS:
            raise ValueError(f"Unexpected epoch dimensions or rate for {subject}")
        if not bool(data["car_applied"][0]) or tuple(data["filter_hz"]) != (8.0, 30.0):
            raise ValueError(f"Unexpected preprocessing for {subject}")
        if tuple(data["task_names"]) != tuple(splits["subjects"][subject]["task_pair"]):
            raise ValueError(f"Task labels differ for {subject}")
    r = trial_covariances(x)
    if r.shape != (200, 59, 59) or not np.isfinite(r).all():
        raise ValueError(f"Invalid trial covariances for {subject}")
    if y.shape != (200,) or not np.isin(y, (-1, 1)).all():
        raise ValueError(f"Invalid trial labels for {subject}")
    return r, y, names


def _build_outer_feature(r, y, method, outer, fold):
    trials = []
    for k in K_GRID:
        for lam in regularization_grid(method):
            candidate = []
            vals = []
            for inner in fold["inner"]:
                tr = np.asarray(inner["train_indices"], int)
                va = np.asarray(inner["validation_indices"], int)
                w, meta = fit_sparse_csp(r, y, tr, method, k, lam=lam)
                features = features_from_csp(r, w, meta["selected_channels"]).astype(np.float32)
                model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
                model.fit(features[tr], y[tr])
                yp = model.predict(features[va])
                vals.append(float(balanced_accuracy_score(y[va], yp)))
                candidate.append(features)
            trials.append({
                "k": int(k),
                "lambda": float(lam),
                "score": float(np.mean(vals)),
                "fold_features": np.asarray(candidate, np.float32),
            })

    best = min(trials, key=lambda x: (-x["score"], x["k"], x["lambda"]))
    tr = np.asarray(fold["train_indices"], int)
    w, fit_meta = fit_sparse_csp(r, y, tr, method, best["k"], lam=best["lambda"])
    outer_features = features_from_csp(r, w, fit_meta["selected_channels"]).astype(np.float32)
    mask = np.zeros(59, np.int8)
    mask[np.asarray(fit_meta["selected_channels"], int)] = 1
    if mask.sum() != best["k"] or np.max(np.abs(w.sum(axis=0))) >= 1e-8:
        raise ValueError("Selected sensor count or CAR constraint differs")

    scores_by_k = {
        str(k): float(max(t["score"] for t in trials if t["k"] == k)) for k in K_GRID
    }
    all_scores = {f"{t["k"]}|{t["lambda"]:.12g}": float(t["score"]) for t in trials}
    info = dict(
        outer_fold=int(outer), selected_lambda=float(best["lambda"]),
        inner_bacc_by_k=scores_by_k, inner_bacc_by_k_lambda=all_scores, **fit_meta,
    )
    return outer_features, best["fold_features"], mask, int(best["k"]), info


def build_sparse_features(r, y, splits, subject, method):
    """Choose sensor budgets and penalties within each outer training set."""
    outer_features = np.zeros((5, 200, 4), np.float32)
    inner_features = np.zeros((5, 4, 200, 4), np.float32)
    masks = np.zeros((5, 59), np.int8)
    chosen_k = np.zeros(5, np.int16)
    fold_metadata = []
    outer_folds = splits["subjects"][subject]["outer"]
    for outer, fold in enumerate(outer_folds):
        ofeat, ifeat, mask, k, meta = _build_outer_feature(r, y, method, outer, fold)
        if ofeat.shape != (200, 4) or ifeat.shape != (4, 200, 4):
            raise ValueError("Unexpected feature dimensions")
        if mask.sum() != k or not np.isfinite(ifeat).all() or not np.isfinite(ofeat).all():
            raise ValueError("Invalid selected-sensor features")
        outer_features[outer] = ofeat
        inner_features[outer] = ifeat
        masks[outer] = mask
        chosen_k[outer] = k
        fold_metadata.append(meta)
    return outer_features, inner_features, masks, chosen_k, fold_metadata


def _finite_or_none(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _classifier_results(subject, method, classifier, y, splits, features, inner, ks):
    folds, predictions, selection = [], [], []
    recording_type = "human" if subject in HUMAN_SUBJECTS else "synthetic"
    for o, fold in enumerate(splits["subjects"][subject]["outer"]):
        scores = []
        for v in (0, 1):
            vals = []
            for it, rec in enumerate(fold["inner"]):
                tr = np.asarray(rec["train_indices"], int)
                va = np.asarray(rec["validation_indices"], int)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est, shift = fit_xy(
                        classifier, v, inner[o, it, tr], y[tr], SEED + 1000 * o + 71 * it + v
                    )
                    yp = predict_xy(est, shift, inner[o, it, va])
                vals.append(float(balanced_accuracy_score(y[va], yp)))
            scores.append(float(np.mean(vals)))
        variant = int(np.argmax(scores))
        tr = np.asarray(fold["train_indices"], int)
        te = np.asarray(fold["test_indices"], int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est, shift = fit_xy(
                classifier, variant, features[o, tr], y[tr], SEED + o + 101 * variant
            )
            yp = predict_xy(est, shift, features[o, te])
            sc = score_xy(est, shift, features[o, te])
        tn, fp, fn, tp = confusion_matrix(y[te], yp, labels=[-1, 1]).ravel()
        folds.append(dict(
            subject=subject, recording_type=recording_type, method=method,
            classifier=classifier, outer_fold=o, selected_k=int(ks[o]),
            selected_variant=variant, inner_variant0_bacc=scores[0],
            inner_variant1_bacc=scores[1],
            balanced_accuracy=float(balanced_accuracy_score(y[te], yp)),
            accuracy=float(accuracy_score(y[te], yp)),
            tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), n_train=160, n_test=40,
        ))
        selection.append(dict(
            subject=subject, method=method, classifier=classifier, outer_fold=o,
            selected_variant=variant, selected_k=int(ks[o]),
            inner_variant0_bacc=scores[0], inner_variant1_bacc=scores[1],
        ))
        predictions.extend(dict(
            subject=subject, recording_type=recording_type, method=method,
            classifier=classifier, outer_fold=o, trial_id=int(i), y_true=int(y[i]),
            y_pred=int(yp[j]), score=_finite_or_none(sc[j]),
        ) for j, i in enumerate(te))
    if len(predictions) != 200 or len(folds) != 5:
        raise ValueError("Missing outer predictions")
    return folds, predictions, selection


def _sensor_rows(subject, method, masks, chosen_k, names, fold_metadata):
    sensors, stability = [], []
    recording_type = "human" if subject in HUMAN_SUBJECTS else "synthetic"
    for outer in range(5):
        ids = np.where(masks[outer])[0]
        meta = fold_metadata[outer]
        sensors.append(dict(
            subject=subject, recording_type=recording_type, method=method, outer_fold=outer,
            selected_k=int(chosen_k[outer]), sensor_ids=json.dumps(ids.tolist()),
            selected_channel_names=json.dumps([str(name) for name in names[ids]]),
            inner_bacc_grid=json.dumps(meta["inner_bacc_by_k"]),
            selected_lambda=meta["selected_lambda"],
            inner_bacc_by_k_lambda=json.dumps(meta["inner_bacc_by_k_lambda"]),
        ))
    for i in range(5):
        for j in range(i + 1, 5):
            a = np.where(masks[i])[0]
            b = np.where(masks[j])[0]
            k1, k2 = len(a), len(b)
            xs = np.arange(max(0, k1 + k2 - 59), min(k1, k2) + 1)
            random_exp = float(np.sum(xs / (k1 + k2 - xs) * hypergeom.pmf(xs, 59, k1, k2)))
            stability.append(dict(
                subject=subject, recording_type=recording_type, method=method,
                outer_i=i, outer_j=j, k_i=k1, k_j=k2, jaccard=jaccard(a, b),
                random_expected_jaccard=random_exp,
            ))
    return sensors, stability


def run_sparse_benchmark(root, splits, subjects=SUBJECTS, methods=METHODS, classifiers=CLASSIFIERS):
    """Evaluate the sparse CSP features and classifiers one recording at a time."""
    folds, predictions, model_selection, selected_sensors, stability = [], [], [], [], []
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(total=len(subjects) * len(methods) * (1 + len(classifiers)),
                  desc="Sparse CSP and classifiers", unit="fit group") as progress:
            for subject in subjects:
                r, y, names = load_subject_covariances(root, subject, splits)
                for method in methods:
                    progress.set_postfix_str(f"{subject}: {method}")
                    features, inner, masks, ks, meta = build_sparse_features(
                        r, y, splits, subject, method
                    )
                    sensor_rows, stability_rows = _sensor_rows(
                        subject, method, masks, ks, names, meta
                    )
                    selected_sensors.extend(sensor_rows)
                    stability.extend(stability_rows)
                    progress.update(1)
                    for classifier in classifiers:
                        f, p, selected = _classifier_results(
                            subject, method, classifier, y, splits, features, inner, ks
                        )
                        folds.extend(f)
                        predictions.extend(p)
                        model_selection.extend(selected)
                        progress.update(1)
                    del features, inner, masks, ks, meta
                del r, y, names
    return tuple(pd.DataFrame(rows) for rows in (
        folds, predictions, model_selection, selected_sensors, stability
    ))


def metrics_from_predictions(frame):
    """Compute binary classification measures for one held-out fold."""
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
        n_trials=int(len(y)), accuracy=float(accuracy_score(y, p)),
        balanced_accuracy=float(balanced_accuracy_score(y, p)),
        sensitivity=ratio(tp, tp + fn), specificity=ratio(tn, tn + fp),
        precision=ratio(tp, tp + fp), negative_predictive_value=ratio(tn, tn + fn),
        false_positive_rate=ratio(fp, fp + tn), false_negative_rate=ratio(fn, fn + tp),
        false_discovery_rate=ratio(fp, fp + tp),
        f1=float(f1_score(y, p, pos_label=1, zero_division=0)),
        macro_f1=float(f1_score(y, p, average="macro", zero_division=0)),
        mcc=float(matthews_corrcoef(y, p)), cohens_kappa=float(cohen_kappa_score(y, p)),
        roc_auc=auc, average_precision=ap, score_coverage=float(np.isfinite(score).mean()),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


REPORT_COLUMNS = (
    "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision",
    "negative_predictive_value", "false_positive_rate", "false_negative_rate",
    "false_discovery_rate", "f1", "macro_f1", "mcc", "cohens_kappa",
    "roc_auc", "average_precision", "score_coverage",
)


def compute_diagnostic_metrics(predictions):
    """Average fold-level metrics within each recording, then by recording type."""
    fold_rows, subject_rows = [], []
    groups = predictions.groupby(["subject", "method", "classifier"], sort=False)
    for (subject, method, classifier), group in tqdm(
        groups, desc="Held-out classification measures", unit="model"
    ):
        if len(group) != 200 or sorted(group.trial_id.to_list()) != list(range(200)):
            raise ValueError(f"Unexpected held-out trials for {subject}/{method}/{classifier}")
        keys = dict(
            subject=subject, recording_type="human" if subject in HUMAN_SUBJECTS else "synthetic",
            method=method, classifier=classifier,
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
            sm[key] = (float(np.nanmean([z[key] for z in rows]))
                       if any(np.isfinite(z[key]) for z in rows) else np.nan)
        for key in ("tn", "fp", "fn", "tp"):
            sm[key] = int(sum(z[key] for z in rows))
        subject_rows.append(sm)
    fold_diagnostics = pd.DataFrame(fold_rows)
    subject_diagnostics = pd.DataFrame(subject_rows)
    means = [
        subject_diagnostics[subject_diagnostics.recording_type == cohort]
        .groupby(["method", "classifier"], as_index=False).mean(numeric_only=True)
        for cohort in ("human", "synthetic")
    ]
    return fold_diagnostics, subject_diagnostics, *means


def paired_n02_comparison(root, subject_diagnostics):
    """Match the 100 Hz classical CSP result to every subject and classifier."""
    path = (Path(root) / "Results" / "N02"
            / "N02_BCI_MI_Classifier_Benchmark_Subject_Summary.csv")
    base = pd.read_csv(path)
    base = base[base.source_rate_hz.eq(100)][
        ["subject", "method", "mean_outer_bacc"]
    ].rename(columns={"method": "classifier", "mean_outer_bacc": "n02_bacc"})
    paired = subject_diagnostics.merge(base, on=["subject", "classifier"],
                                       how="left", validate="many_to_one")
    if paired.n02_bacc.isna().any():
        raise ValueError("Missing matching N02 result")
    paired["delta_bacc"] = paired["balanced_accuracy"] - paired["n02_bacc"]
    return paired


def run_low_calibration_sensitivity(root, splits, calibration_subsets):
    """Evaluate the matched N02 subsets with a fixed 16-sensor budget."""
    cal = calibration_subsets
    if (tuple(cal["class_counts_per_subset"]) != LOW_SIZES
            or set(cal["subjects"]) != set(HUMAN)):
        raise ValueError("Unexpected calibration subset definitions")
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(total=len(HUMAN) * len(METHODS) * 5 * 13,
                  desc="Calibration sensitivity", unit="subset") as progress:
            for s in HUMAN:
                r, y, _ = load_subject_covariances(root, s, splits)
                for method in METHODS:
                    for outer, fold in enumerate(splits["subjects"][s]["outer"]):
                        te = np.asarray(fold["test_indices"], int)
                        for k in LOW_SIZES:
                            subsets = cal["subjects"][s][str(outer)][str(k)]
                            if len(subsets) != (3 if k < 80 else 1):
                                raise ValueError("Unexpected calibration repeat count")
                            for rec in subsets:
                                tr = np.asarray(rec["train_indices"], int)
                                if len(tr) != 2 * k or np.intersect1d(tr, te).size:
                                    raise ValueError("Invalid calibration subset")
                                w, fit_meta = fit_sparse_csp(r, y, tr, method, LOW_K_FIXED)
                                features = features_from_csp(r, w, fit_meta["selected_channels"])
                                for cls in LOW_MODELS:
                                    est, shift = fit_xy(
                                        cls, 0, features[tr], y[tr],
                                        SEED + outer + k + 1000 * int(rec["repeat"]),
                                    )
                                    pred = predict_xy(est, shift, features[te])
                                    rows.append(dict(
                                        subject=s, recording_type="human", method=method,
                                        outer_fold=outer, k_per_class=k, repeat=int(rec["repeat"]),
                                        selected_channels=LOW_K_FIXED, classifier=cls,
                                        balanced_accuracy=float(
                                            balanced_accuracy_score(y[te], pred)
                                        ),
                                        accuracy=float(accuracy_score(y[te], pred)), n_test=len(te),
                                    ))
                                progress.update(1)
                del r, y
    return pd.DataFrame(rows)


def run_sparse_controls(root, splits):
    """Evaluate training-label shuffles and random 16-sensor comparisons."""
    null, rand = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(total=len(HUMAN) * len(METHODS) * 5 * (1 + NULL_REPS + RAND_REPS),
                  desc="Label and channel controls", unit="fit") as progress:
            for s in HUMAN:
                r, y, _ = load_subject_covariances(root, s, splits)
                for method in METHODS:
                    for outer, fold in enumerate(splits["subjects"][s]["outer"]):
                        tr = np.asarray(fold["train_indices"], int)
                        te = np.asarray(fold["test_indices"], int)
                        w, fit_meta = fit_sparse_csp(r, y, tr, method, LOW_K_FIXED)
                        features = features_from_csp(r, w, fit_meta["selected_channels"])
                        est, shift = fit_xy("SHRINK_LDA", 0, features[tr], y[tr], SEED + outer)
                        pred = predict_xy(est, shift, features[te])
                        selected_bacc = float(balanced_accuracy_score(y[te], pred))
                        progress.update(1)
                        for rep in range(NULL_REPS):
                            rng = np.random.default_rng(
                                SEED + 1000 * outer + 31 * SUBJECTS.index(s) + 739 * rep
                            )
                            perm = y.copy()
                            perm[tr] = rng.permutation(y[tr])
                            wp, pmeta = fit_sparse_csp(r, perm, tr, method, LOW_K_FIXED)
                            zp = features_from_csp(r, wp, pmeta["selected_channels"])
                            mdl, sh = fit_xy("SHRINK_LDA", 0, zp[tr], perm[tr], SEED + rep)
                            pp = predict_xy(mdl, sh, zp[te])
                            null.append(dict(
                                subject=s, method=method, outer_fold=outer, rep=rep,
                                balanced_accuracy=float(balanced_accuracy_score(y[te], pp)),
                            ))
                            progress.update(1)
                        for rep in range(RAND_REPS):
                            wr, meta = fit_random_k_csp(
                                r, y, tr, LOW_K_FIXED, SEED + 301 * outer + 917 * rep
                            )
                            zr = features_from_csp(r, wr, meta["selected_channels"])
                            mdl, sh = fit_xy("SHRINK_LDA", 0, zr[tr], y[tr], SEED + rep)
                            pp = predict_xy(mdl, sh, zr[te])
                            rand.append(dict(
                                subject=s, method=method, outer_fold=outer, rep=rep,
                                selected_fixed_k_bacc=selected_bacc,
                                random_k_bacc=float(balanced_accuracy_score(y[te], pp)),
                                selected_minus_random_bacc=selected_bacc - float(
                                    balanced_accuracy_score(y[te], pp)
                                ),
                                random_channel_ids=json.dumps(meta["selected_channels"]),
                            ))
                            progress.update(1)
                del r, y
    return pd.DataFrame(null), pd.DataFrame(rand)
