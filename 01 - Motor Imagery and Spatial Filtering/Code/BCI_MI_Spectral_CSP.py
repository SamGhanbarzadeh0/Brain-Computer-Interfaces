"""Spectral and temporal common spatial patterns for motor imagery EEG."""
import numpy as np
from scipy.linalg import eigh, null_space
from scipy.signal import butter, sosfiltfilt
from scipy.optimize import minimize
from sklearn.feature_selection import mutual_info_classif
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from pathlib import Path
import json
import warnings

import pandas as pd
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

from BCI_MI_Data_Prep import SUBJECTS
from BCI_MI_Preprocessing import HUMAN_SUBJECTS
from BCI_MI_Classifier_Registry import CLASSIFIERS, fit_xy, predict_xy, score_xy

SEED = 20261120
NULL_REPS = 10
LOW_K = (10, 20, 40, 60, 80)
LOW_MODELS = ("SHRINK_LDA", "SVM_LINEAR")
HUMAN = tuple(s for s in SUBJECTS if s in HUMAN_SUBJECTS)

METHODS = ("FBCSP_MIBIF", "SBCSP_META", "CSSP_DELAY", "CSSSP_FIR8_TUNED", "FB_TRIAL_SHRINK_MIBIF")
BANDS = ((8.0, 12.0), (11.0, 15.0), (14.0, 18.0), (17.0, 22.0), (21.0, 26.0), (25.0, 30.0))
BROAD = (8.0, 30.0)
FS = 100
N_PAIRS = 2
MI_K = 4
LAGS = tuple(range(1, 16))
FIR_T = 8
CSSSP_C_GRID = (0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0)
CSSSP_FIXED_C = 0.5
Q = null_space(np.ones((1, 59), float)).astype(np.float64)


def fixed_filter_epochs(raw_counts, band):
    """Convert 4 s counts to microvolts, apply CAR and filter within each epoch."""
    raw = np.asarray(raw_counts, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (59, 400):
        raise ValueError("Expected [trials,59,400] unfiltered counts")
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite EEG")
    x = raw * 0.1
    x = x - x.mean(axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    sos = butter(4, band, btype="bandpass", fs=FS, output="sos")
    out = sosfiltfilt(sos, x, axis=-1).astype(np.float32)
    return out[:, :, 50:350]


def project_cov(x):
    """Compute trace-normalized trial covariance in the fixed CAR subspace."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError("CAR covariance input shape")
    if x.shape[1] == 59:
        x = np.einsum("ci,nct->nit", Q, x, optimize=True)
    if x.ndim != 3 or x.shape[1] != 58:
        raise ValueError("CAR covariance input shape")
    x = x - x.mean(axis=2, keepdims=True)
    c = np.einsum("nct,ndt->ncd", x, x, optimize=True) / x.shape[2]
    tr = np.trace(c, axis1=1, axis2=2)
    if not (tr > 1e-18).all():
        raise ValueError("Zero trial variance")
    return c / tr[:, None, None]


def csp_filters(cpos, cneg, pairs=2):
    """Solve the CSP eigenproblem in the supplied covariance space."""
    s = cpos + cneg
    s = 0.5 * (s + s.T)
    e, u = eigh(s, check_finite=True)
    if not np.isfinite(e).all() or e[-1] <= 0 or e[0] <= 1e-12 * e[-1]:
        raise np.linalg.LinAlgError("CSP common covariance not sufficiently SPD in fixed CAR subspace")
    w = u / np.sqrt(e)[None, :]
    g = w.T @ cpos @ w
    g = 0.5 * (g + g.T)
    _, v = eigh(g, check_finite=True)
    rank = len(e)
    return w @ v[:, np.r_[0:pairs, rank - pairs:rank]]


def trial_shrink_class(x):
    """Estimate class covariance by trial-level Frobenius-risk shrinkage."""
    n, d, _ = x.shape
    if n < 3:
        raise ValueError("At least 3 class trials")
    mean = x.mean(axis=0)
    tar = np.trace(mean) / d * np.eye(d)
    variance = np.sum((x - mean) ** 2) / (n * (n - 1))
    strength = np.clip(variance / max(np.sum((mean - tar) ** 2), 1e-20), 0, 1)
    return ((1 - strength) * mean + strength * tar, float(strength))


def fit_spatial(R, y, idx, shrink=False):
    """Fit two CSP filter pairs using the specified training trials."""
    yy = np.asarray(y)
    idx = np.asarray(idx, int)
    if len(np.unique(idx)) != len(idx) or len(idx) == 0:
        raise ValueError("Train indices")
    cp = R[idx[yy[idx] == 1]]
    cm = R[idx[yy[idx] == -1]]
    if min(len(cp), len(cm)) < 5:
        raise ValueError("Insufficient class training")
    if shrink:
        a, la = trial_shrink_class(cp)
        b, lb = trial_shrink_class(cm)
    else:
        a, b = (cp.mean(axis=0), cm.mean(axis=0))
        la = lb = 0.0
    return (csp_filters(a, b), dict(shrink_positive=la, shrink_negative=lb))


def csp_features(R, w):
    """Return log-relative projected variance for each trial."""
    v = np.einsum("di,ndk,ki->ni", w, R, w, optimize=True)
    v = np.maximum(v, 1e-14)
    out = np.log(v / v.sum(axis=1, keepdims=True))
    if not np.isfinite(out).all():
        raise ArithmeticError("Invalid CSP log relative variance")
    return out


def mi_select(features, y, idx, k=MI_K, seed=20261120):
    """Rank four training features by mutual information and include their CSP mates."""
    xx = np.asarray(features, float)
    idx = np.asarray(idx, int)
    if xx.ndim != 2 or xx.shape[1] % (2 * N_PAIRS):
        raise ValueError("Paired CSP feature dimension mismatch")
    if idx.ndim != 1 or not len(idx) or len(np.unique(idx)) != len(idx):
        raise ValueError("Invalid training rows")
    if int(k) != 4:
        raise ValueError("Canonical MIBIF uses k=4 individual seeds")
    scores = mutual_info_classif(
        xx[idx], (np.asarray(y)[idx] == 1).astype(int),
        discrete_features=False, n_neighbors=3, random_state=int(seed),
    )
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    top = np.lexsort((np.arange(len(scores)), -scores))[:4]
    mates = 4 * (top // 4) + (3 - top % 4)
    selected = np.unique(np.r_[top, mates]).astype(int)
    if not 4 <= len(selected) <= 8 or not set(mates) <= set(selected):
        raise ValueError("MIBIF CSP pairing failed")
    return (selected, scores, top.astype(int), mates.astype(int))


def band_features(covs, y, train, shrink=False, seed=20261120):
    """Fit per-band spatial filters and select paired features."""
    f = []
    weights = []
    metas = []
    for R in covs:
        w, meta = fit_spatial(R, y, train, shrink)
        f.append(csp_features(R, w))
        weights.append(w)
        metas.append(meta)
    features = np.column_stack(f)
    inds, mi, top, mates = mi_select(features, y, train, MI_K, seed)
    return (
        features[:, inds],
        dict(
            indices=inds.tolist(), seed_indices=top.tolist(),
            paired_indices=mates.tolist(), selected_dimension=len(inds),
            mutual_information=mi.tolist(), filter_matrices=weights,
            fit_metadata=metas,
            selection="Ang2012_MIBIF_four_seeds_with_opposite_CSP_pairs",
        ),
    )


def _lda_scores(model, X):
    val = np.asarray(model.decision_function(X), float).reshape(-1)
    return val


def sbcsp_features(covs, y, train, seed=20261120, meta_folds=3):
    """Cross-fit bandwise CSP and LDA scores for the meta-classifier."""
    idx = np.asarray(train, int)
    yy = np.asarray(y, int)
    n = len(yy)
    all_scores = np.zeros((n, len(covs)), float)
    mask = np.zeros(n, bool)
    sk = StratifiedKFold(meta_folds, shuffle=True, random_state=int(seed))
    for it, iv in sk.split(idx, yy[idx]):
        tr = idx[it]
        va = idx[iv]
        for b, R in enumerate(covs):
            w, _ = fit_spatial(R, yy, tr)
            x = csp_features(R, w)
            lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            lda.fit(x[tr], yy[tr])
            all_scores[va, b] = _lda_scores(lda, x[va])
        mask[va] = True
    if not mask[idx].all():
        raise ArithmeticError("Incomplete OOF stacking scores")
    for b, R in enumerate(covs):
        w, _ = fit_spatial(R, yy, idx)
        x = csp_features(R, w)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(x[idx], yy[idx])
        all_scores[~mask, b] = _lda_scores(lda, x[~mask])
    return (all_scores, dict(cross_fit_folds=meta_folds, n_bands=len(covs)))


def cssp_covariance(broad, delay):
    """Compute trace-normalized covariance of the two-tap channel embedding."""
    x = np.asarray(broad, dtype=np.float64)
    if x.shape[1] != 59:
        raise ValueError("CSSP expects 59-channel CAR EEG")
    if delay < 1 or delay > 20:
        raise ValueError("Invalid delay")
    z = np.einsum("ci,nct->nit", Q, x, optimize=True)
    z = np.concatenate([z[:, :, delay:], z[:, :, :-delay]], axis=1)
    z = z - z.mean(axis=-1, keepdims=True)
    R = np.einsum("nct,ndt->ncd", z, z, optimize=True) / z.shape[-1]
    tr = np.trace(R, axis1=1, axis2=2)
    return R / tr[:, None, None]


def cssp_features(broad, y, train, delay=3):
    """Fit CSP with trial shrinkage in the delayed channel space."""
    R = cssp_covariance(broad, delay)
    w, meta = fit_spatial(R, y, train, shrink=True)
    return (
        csp_features(R, w),
        dict(
            delay_samples=int(delay), dimension=R.shape[1],
            covariance_estimator="training_trial_frobenius_shrinkage", **meta,
        ),
    )


def fir_lag_covariance(broad, T=FIR_T):
    """Compute lag-pair covariances over a common time support."""
    x = np.asarray(broad, float)
    z = np.einsum("ci,nct->nit", Q, x, optimize=True)
    n, d, nt = z.shape
    if not (2 <= T <= 16 and T < nt):
        raise ValueError("FIR taps out of bounds")
    q = np.stack([z[:, :, T - 1 - l:nt - l] for l in range(T)], axis=1)
    q = q - q.mean(axis=-1, keepdims=True)
    f = q.reshape(n, T * d, q.shape[-1])
    mats = np.matmul(f, f.transpose(0, 2, 1)) / f.shape[-1]
    return mats.reshape(n, T, d, T, d).transpose(0, 1, 3, 2, 4).astype(np.float32)


def _fir_covar(tensor, h):
    h = np.asarray(h, float)
    cov = np.einsum("i,j,ijab->ab", h, h, tensor, optimize=True)
    return (cov + cov.T) * 0.5


def _fir_objective(v, positive, negative, target_class, penalty):
    h = np.r_[1.0, np.asarray(v, float)]
    a = _fir_covar(positive, h)
    b = _fir_covar(negative, h)
    s = a + b
    s = (s + s.T) * 0.5
    eig = eigh(s, eigvals_only=True)
    ridge = max(eig[-1] * 1e-09, 1e-13)
    s += ridge * np.eye(len(s))
    chosen = a if target_class == 1 else b
    score = float(eigh(
        (chosen + chosen.T) * 0.5, s,
        subset_by_index=[len(s) - 1, len(s) - 1], eigvals_only=True,
    )[-1])
    return -score + float(penalty) / len(h) * np.sum(np.abs(h[1:]))


def csssp_features(lags, y, train, penalty=CSSSP_FIXED_C, seed=20261120, maxiter=14):
    """Fit class-directional FIR and spatial filters using training trials.

    Keep the zero-lag candidate when the search does not improve its objective.
    """
    iy = np.asarray(y)
    idx = np.asarray(train, int)
    if idx.ndim != 1 or len(np.unique(idx)) != len(idx) or len(idx) < 10:
        raise ValueError("Invalid FIR training indices")
    if not np.isfinite(penalty) or float(penalty) < 0:
        raise ValueError("Invalid FIR regularization C")
    if lags.ndim != 5 or lags.shape[1] != lags.shape[2] or lags.shape[-2:] != (58, 58):
        raise ValueError("FIR covariance tensor mismatch")
    if min(sum(iy[idx] == 1), sum(iy[idx] == -1)) < 5:
        raise ValueError("Too few class training trials")
    pc = lags[idx[iy[idx] == 1]].mean(axis=0, dtype=np.float64)
    nc = lags[idx[iy[idx] == -1]].mean(axis=0, dtype=np.float64)
    ds = []
    hs = []
    optim = []
    num_taps = int(lags.shape[1])
    for lab in (1, -1):
        init = np.zeros(num_taps - 1)
        base_obj = _fir_objective(init, pc, nc, lab, penalty)
        with np.errstate(all="raise"):
            result = minimize(
                _fir_objective, init, args=(pc, nc, lab, penalty),
                method="Powell", bounds=[(-1.2, 1.2)] * len(init),
                options={"maxiter": maxiter, "maxfev": 350, "xtol": 0.03, "ftol": 0.002},
            )
        candidate = np.asarray(result.x, float)
        obj = float(result.fun)
        converged = bool(result.success and np.isfinite(obj) and np.isfinite(candidate).all())
        improved = converged and obj < base_obj - 1e-08
        h = np.r_[1.0, candidate if improved else init]
        a = _fir_covar(pc, h)
        b = _fir_covar(nc, h)
        s = 0.5 * (a + b + a.T + b.T)
        vals, u = eigh(s, check_finite=True)
        if vals[-1] <= 0:
            raise ArithmeticError("Invalid FIR common covariance")
        good = vals > 1e-12 * vals[-1]
        if good.sum() < 2 * N_PAIRS:
            raise ArithmeticError("FIR rank deficiency")
        white = u[:, good] / np.sqrt(vals[good])[None, :]
        cc = a if lab == 1 else b
        m = white.T @ cc @ white
        _, v = eigh(0.5 * (m + m.T), check_finite=True)
        w = white @ v[:, -N_PAIRS:]
        ds.append((h, w))
        hs.append(h.tolist())
        optim.append(dict(
            success=bool(result.success), accepted_optimized=bool(improved),
            baseline_fallback=bool(not improved), objective=finite_or_float(obj),
            baseline_objective=float(base_obj), nfev=int(result.nfev),
            nit=int(result.nit), message=str(result.message)[:160],
        ))
    variance = []
    for h, w in ds:
        cov = np.einsum("i,j,nijab->nab", h, h, lags, optimize=True)
        vv = np.einsum("di,ndk,ki->ni", w, cov, w, optimize=True)
        if vv.min() < -1e-09:
            raise ArithmeticError("Negative FIR variance")
        variance.append(np.maximum(vv, 1e-14))
    v = np.column_stack(variance)
    feats = np.log(v / v.sum(axis=1, keepdims=True))
    if not np.isfinite(feats).all():
        raise ArithmeticError("Nonfinite FIR features")
    return (
        feats,
        dict(
            fir_taps=hs, optimizers=optim, penalty=float(penalty),
            tap_order=num_taps, zero_lag_available=True,
            baseline_fallbacks=sum((p["baseline_fallback"] for p in optim)),
        ),
    )


def finite_or_float(x):
    """Return a finite Python float or None."""
    return float(x) if np.isfinite(x) else None


def load_subject_inputs(root, subject, splits):
    """Prepare label-independent covariances for one recording from N00 and N01."""
    root = Path(root)
    tasks = tuple(splits["subjects"][subject]["task_pair"])
    source = (
        root / "Results" / "N00" / "Cached Epochs"
        / f"N00_BCI_MI_Subject_{subject}_Epochs_Unfiltered_100Hz.npz"
    )
    with np.load(source, allow_pickle=False) as data:
        raw = np.asarray(data["X"], np.float32).copy()
        y = np.asarray(data["y"], np.int8).copy()
        if raw.shape != (200, 59, 400) or int(data["fs"][0]) != FS:
            raise ValueError(f"Unexpected unfiltered epochs for {subject}")
        if tuple(data["task_names"]) != tasks:
            raise ValueError(f"Task labels differ for {subject}")

    bands = []
    for band in BANDS:
        filtered = fixed_filter_epochs(raw, band)
        bands.append(project_cov(filtered).astype(np.float32))
        del filtered
    rb = np.stack(bands)
    del raw, bands

    source = (
        root / "Results" / "N01" / "Cached Epochs"
        / f"N01_BCI_MI_Subject_{subject}_8-30Hz_CAR_100Hz.npz"
    )
    with np.load(source, allow_pickle=False) as data:
        if tuple(data["task_names"]) != tasks or not np.array_equal(data["y"], y):
            raise ValueError(f"N00 and N01 trial labels differ for {subject}")
        broad = np.asarray(data["X"], np.float32)[:, :, 50:350].copy()
    if broad.shape != (200, 59, 300):
        raise ValueError(f"Unexpected broadband epochs for {subject}")
    rc = np.stack([cssp_covariance(broad, int(lag)).astype(np.float32) for lag in LAGS])
    rf = fir_lag_covariance(broad, FIR_T)
    return rb, rc, rf, y


def features_for(method, rb, rc, rf, y, train, params=None, seed=SEED):
    """Fit one spectral or temporal feature representation on training indices."""
    if method in ("FBCSP_MIBIF", "FB_TRIAL_SHRINK_MIBIF"):
        features, meta = band_features(
            rb, y, train, shrink=(method == "FB_TRIAL_SHRINK_MIBIF"), seed=seed
        )
        return features, {key: value for key, value in meta.items() if key != "filter_matrices"}
    if method == "SBCSP_META":
        return sbcsp_features(rb, y, train, seed=seed, meta_folds=3)
    if method == "CSSP_DELAY":
        lag = int((params or {}).get("delay", 3))
        if lag not in LAGS:
            raise ValueError("Unknown lag")
        covariance = rc[LAGS.index(lag)]
        weights, meta = fit_spatial(covariance, y, train, shrink=True)
        return csp_features(covariance, weights), dict(
            delay_samples=lag,
            covariance_estimator="training_trial_frobenius_shrinkage",
            **meta,
        )
    if method == "CSSSP_FIR8_TUNED":
        penalty = float((params or {}).get("C", CSSSP_FIXED_C))
        if penalty not in CSSSP_C_GRID:
            raise ValueError("Unknown CSSSP penalty")
        return csssp_features(rf, y, train, penalty=penalty, seed=seed)
    raise KeyError(method)


def choose_cssp_lag(rb, rc, rf, y, subject, outer, splits):
    """Select the lag by inner-fold shrinkage LDA balanced accuracy."""
    folds = splits["subjects"][subject]["outer"][outer]["inner"]
    values = {}
    for delay in LAGS:
        vals = []
        for k, fold in enumerate(folds):
            tr = np.asarray(fold["train_indices"], int)
            va = np.asarray(fold["validation_indices"], int)
            z, _ = features_for("CSSP_DELAY", rb, rc, rf, y, tr, {"delay": int(delay)}, SEED + k)
            model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            model.fit(z[tr], y[tr])
            vals.append(balanced_accuracy_score(y[va], model.predict(z[va])))
        values[int(delay)] = float(np.mean(vals))
    selected = sorted(LAGS, key=lambda x: (-values[x], x))[0]
    return {"delay": int(selected)}, values


def choose_csssp_c(rb, rc, rf, y, subject, outer, splits):
    """Select the FIR penalty by inner-fold shrinkage LDA, favoring larger ties."""
    folds = splits["subjects"][subject]["outer"][outer]["inner"]
    values = {}
    for c in CSSSP_C_GRID:
        vals = []
        for k, fold in enumerate(folds):
            tr = np.asarray(fold["train_indices"], int)
            va = np.asarray(fold["validation_indices"], int)
            z, _ = features_for(
                "CSSSP_FIR8_TUNED", rb, rc, rf, y, tr, {"C": float(c)},
                SEED + 100 * outer + k,
            )
            model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            model.fit(z[tr], y[tr])
            vals.append(float(balanced_accuracy_score(y[va], model.predict(z[va]))))
        values[str(c)] = float(np.mean(vals))
    best = sorted(CSSSP_C_GRID, key=lambda c: (-values[str(c)], -c))[0]
    return {"C": float(best)}, values


def build_feature_bundle(subject, method, rb, rc, rf, y, splits):
    """Fit and store the outer and inner feature matrices for one method."""
    fold_features = []
    selections = []
    for outer, fold in enumerate(splits["subjects"][subject]["outer"]):
        tr = np.asarray(fold["train_indices"], int)
        te = np.asarray(fold["test_indices"], int)
        if len(tr) != 160 or len(te) != 40 or np.intersect1d(tr, te).size:
            raise ValueError("Unexpected outer partition")
        if method == "CSSP_DELAY":
            params, _ = choose_cssp_lag(rb, rc, rf, y, subject, outer, splits)
        elif method == "CSSSP_FIR8_TUNED":
            params, _ = choose_csssp_c(rb, rc, rf, y, subject, outer, splits)
        else:
            params = {}

        main, meta = features_for(method, rb, rc, rf, y, tr, params, SEED + outer)
        inner_features = []
        for inner, inner_fold in enumerate(fold["inner"]):
            it = np.asarray(inner_fold["train_indices"], int)
            iv = np.asarray(inner_fold["validation_indices"], int)
            if len(it) != 120 or len(iv) != 40 or np.intersect1d(it, iv).size:
                raise ValueError("Unexpected inner partition")
            if np.intersect1d(te, np.r_[it, iv]).size:
                raise ValueError("Outer test trials in inner partition")
            # Temporal parameters are selected within the outer training set.
            inner_z, _ = features_for(
                method, rb, rc, rf, y, it, params, SEED + outer * 10 + inner
            )
            inner_features.append((
                it, iv, inner_z[it].astype(np.float32), inner_z[iv].astype(np.float32)
            ))
        fold_features.append((
            tr, te, main[tr].astype(np.float32), main[te].astype(np.float32), inner_features
        ))
        indices = meta.get("indices", [])
        selections.append(dict(
            subject=subject,
            recording_type="human" if subject in HUMAN_SUBJECTS else "synthetic",
            method=method,
            outer_fold=outer,
            cssp_delay=params.get("delay"),
            csssp_selected_C=params.get("C"),
            selected_bands=json.dumps([int(j) // 4 for j in indices]),
            selected_features=json.dumps(indices),
            csssp_fir_taps=json.dumps(meta.get("fir_taps", [])),
            csssp_optimizers=json.dumps(meta.get("optimizers", [])),
        ))
    return fold_features, selections


def _classifier_results(subject, method, classifier, y, bundle):
    rows = []
    predictions = []
    selections = []
    recording_type = "human" if subject in HUMAN_SUBJECTS else "synthetic"
    for outer, (tr, te, x_train, x_test, inner_features) in enumerate(bundle):
        choices = []
        for variant in (0, 1):
            vals = []
            for inner, (it, iv, a, b) in enumerate(inner_features):
                seed = SEED + 17 * outer + 101 * inner + 1009 * variant
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est, shift = fit_xy(classifier, variant, a, y[it], seed)
                    pr = predict_xy(est, shift, b)
                vals.append(float(balanced_accuracy_score(y[iv], pr)))
            choices.append(float(np.mean(vals)))
        variant = int(np.argmax(choices))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est, shift = fit_xy(classifier, variant, x_train, y[tr], SEED + outer + variant * 100)
            pr = predict_xy(est, shift, x_test)
            score = score_xy(est, shift, x_test)
        if len(pr) != len(te) or len(te) != 40 or len(score) != len(te):
            raise ValueError("Unexpected prediction count")
        tn, fp, fn, tp = confusion_matrix(y[te], pr, labels=[-1, 1]).ravel()
        rows.append(dict(
            subject=subject, recording_type=recording_type, method=method,
            classifier=classifier, outer_fold=outer, selected_variant=variant,
            inner_bacc=choices[variant], accuracy=float(accuracy_score(y[te], pr)),
            balanced_accuracy=float(balanced_accuracy_score(y[te], pr)),
            tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
        ))
        selections.append(dict(
            subject=subject, method=method, classifier=classifier, outer_fold=outer,
            selected_variant=variant, inner_variant0_bacc=choices[0], inner_variant1_bacc=choices[1],
        ))
        predictions.extend(dict(
            subject=subject, recording_type=recording_type, method=method,
            classifier=classifier, outer_fold=outer, trial_id=int(trial),
            y_true=int(y[trial]), y_pred=int(pr[k]), score=finite_or_float(score[k]),
        ) for k, trial in enumerate(te))
    return rows, predictions, selections


def run_spectral_benchmark(root, splits, subjects=SUBJECTS, methods=METHODS, classifiers=CLASSIFIERS):
    """Evaluate the two classifier variants across the five outer folds."""
    folds, predictions, inner_selection, spectral_selections = [], [], [], []
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(total=len(subjects) * len(methods) * (len(classifiers) + 1),
                  desc="Spectral CSP and classifiers", unit="fit group") as progress:
            for subject in subjects:
                rb, rc, rf, y = load_subject_inputs(root, subject, splits)
                for method in methods:
                    progress.set_postfix_str(f"{subject}: {method}")
                    bundle, choices = build_feature_bundle(subject, method, rb, rc, rf, y, splits)
                    spectral_selections.extend(choices)
                    progress.update(1)
                    for classifier in classifiers:
                        rows, preds, selected = _classifier_results(subject, method, classifier, y, bundle)
                        folds.extend(rows)
                        predictions.extend(preds)
                        inner_selection.extend(selected)
                        progress.update(1)
                    del bundle
                del rb, rc, rf, y
    return tuple(pd.DataFrame(rows) for rows in (
        folds, predictions, inner_selection, spectral_selections
    ))


def metrics_from_predictions(frame, compute_auc_ap=True):
    """Calculate binary classification measures from held-out trial predictions."""
    y = frame.y_true.to_numpy(int)
    pred = frame.y_pred.to_numpy(int)
    scores = pd.to_numeric(frame.score, errors="coerce").to_numpy(float)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[-1, 1]).ravel()

    def ratio(a, b):
        return float(a / b) if b > 0 else float("nan")

    valid = compute_auc_ap and np.isfinite(scores).all() and len(np.unique(y)) == 2
    auc = float(roc_auc_score(y == 1, scores)) if valid else float("nan")
    ap = float(average_precision_score(y == 1, scores)) if valid else float("nan")
    return dict(
        n_trials=len(y), accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        sensitivity=ratio(tp, tp + fn), specificity=ratio(tn, tn + fp),
        precision=ratio(tp, tp + fp), npv=ratio(tn, tn + fn),
        fpr=ratio(fp, fp + tn), fnr=ratio(fn, fn + tp), fdr=ratio(fp, fp + tp),
        f1=f1_score(y, pred, pos_label=1, zero_division=0),
        macro_f1=f1_score(y, pred, average="macro", zero_division=0),
        mcc=matthews_corrcoef(y, pred), cohen_kappa=cohen_kappa_score(y, pred),
        roc_auc=auc, average_precision=ap, score_coverage=float(np.isfinite(scores).mean()),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


REPORT_COLUMNS = [
    "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "npv",
    "f1", "macro_f1", "mcc", "cohen_kappa", "roc_auc", "average_precision",
    "score_coverage", "fpr", "fnr", "fdr",
]


def compute_diagnostic_metrics(predictions):
    """Aggregate decisions by subject and average score metrics within folds."""
    subjects, folds = [], []
    groups = predictions.groupby(["subject", "method", "classifier"], sort=False)
    for (subject, method, classifier), group in tqdm(groups, desc="Diagnostic metrics", unit="model"):
        if len(group) != 200 or group.trial_id.nunique() != 200:
            raise ValueError(f"Incomplete trial predictions for {subject}/{method}/{classifier}")
        metrics = metrics_from_predictions(group, compute_auc_ap=False)
        within = []
        keys = dict(subject=subject, recording_type="human" if subject in HUMAN_SUBJECTS else "synthetic",
                    method=method, classifier=classifier)
        for outer, part in group.groupby("outer_fold"):
            if len(part) != 40:
                raise ValueError("Expected 40 held-out trials per outer fold")
            fm = metrics_from_predictions(part)
            within.append(fm)
            folds.append(dict(**keys, outer_fold=int(outer), **fm))
        if len(within) != 5:
            raise ValueError("Expected five outer folds")
        for metric in ("roc_auc", "average_precision", "score_coverage"):
            metrics[metric] = float(np.mean([row[metric] for row in within]))
        subjects.append(dict(**keys, **metrics))
    subject_metrics = pd.DataFrame(subjects)
    fold_metrics = pd.DataFrame(folds)
    means = [
        subject_metrics[subject_metrics.recording_type == cohort]
        .groupby(["method", "classifier"], as_index=False)[REPORT_COLUMNS].mean()
        for cohort in ("human", "synthetic")
    ]
    return subject_metrics, fold_metrics, *means


def paired_n02_comparison(root, subject_metrics):
    """Compare each human result with the matching 100 Hz N02 CSP classifier."""
    path = Path(root) / "Results" / "N02" / "N02_BCI_MI_Classifier_Benchmark_Subject_Summary.csv"
    base = pd.read_csv(path)
    base = base[(base.source_rate_hz == FS) & (base.recording_type == "human")].rename(
        columns={"method": "classifier", "mean_outer_bacc": "n02_bacc"}
    )[["subject", "classifier", "n02_bacc"]]
    matched = subject_metrics[subject_metrics.recording_type == "human"][
        ["subject", "method", "classifier", "balanced_accuracy"]
    ].merge(base, on=["subject", "classifier"], how="left", validate="many_to_one")
    if matched.n02_bacc.isna().any():
        raise ValueError("Missing matched N02 result")
    matched["delta_bacc"] = matched.balanced_accuracy - matched.n02_bacc
    return matched


def _fixed_parameters(method):
    if method == "CSSP_DELAY":
        return {"delay": 3}
    if method == "CSSSP_FIR8_TUNED":
        return {"C": CSSSP_FIXED_C}
    return {}


def run_label_shuffle_control(root, splits):
    """Permute only target training labels and evaluate shrinkage LDA."""
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(total=len(HUMAN) * len(METHODS) * 5 * NULL_REPS,
                  desc="Training-label permutations", unit="fit") as progress:
            for s in HUMAN:
                rb, rc, rf, y = load_subject_inputs(root, s, splits)
                for method in METHODS:
                    params = _fixed_parameters(method)
                    for outer, fold in enumerate(splits["subjects"][s]["outer"]):
                        tr = np.asarray(fold["train_indices"], int)
                        te = np.asarray(fold["test_indices"], int)
                        for rep in range(NULL_REPS):
                            rng = np.random.default_rng(
                                SEED + 517 * outer + 947 * rep + 31 * SUBJECTS.index(s)
                            )
                            yp = y.copy()
                            yp[tr] = rng.permutation(y[tr])
                            z, _ = features_for(method, rb, rc, rf, yp, tr, params, SEED + outer)
                            est, shift = fit_xy("SHRINK_LDA", 0, z[tr], yp[tr], SEED + outer + rep)
                            out = predict_xy(est, shift, z[te])
                            rows.append(dict(
                                subject=s, method=method, outer_fold=outer, rep=rep,
                                balanced_accuracy=float(balanced_accuracy_score(y[te], out)),
                            ))
                            progress.update(1)
                del rb, rc, rf, y
    return pd.DataFrame(rows)


def run_low_calibration_sensitivity(root, splits, calibration_subsets):
    """Use the N02 subsets with fixed temporal settings and classifier variants."""
    cal = calibration_subsets
    if (tuple(cal["class_counts_per_subset"]) != LOW_K
            or set(cal["subjects"]) != set(HUMAN) or cal["repeats_below_80"] != 3):
        raise ValueError("Unexpected calibration subset definitions")
    rows = []
    repeats = sum(3 if k < 80 else 1 for k in LOW_K)
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(total=len(HUMAN) * len(METHODS) * 5 * repeats,
                  desc="Calibration sensitivity", unit="subset") as progress:
            for s in HUMAN:
                rb, rc, rf, y = load_subject_inputs(root, s, splits)
                for method in METHODS:
                    params = _fixed_parameters(method)
                    for outer, fold in enumerate(splits["subjects"][s]["outer"]):
                        te = np.asarray(fold["test_indices"], int)
                        for k in LOW_K:
                            subset_records = cal["subjects"][s][str(outer)][str(k)]
                            if len(subset_records) != (3 if k < 80 else 1):
                                raise ValueError("Unexpected calibration repeat count")
                            for rec in subset_records:
                                repeat = int(rec["repeat"])
                                tr = np.asarray(rec["train_indices"], int)
                                if (len(tr) != 2 * k or np.intersect1d(te, tr).size
                                        or int((y[tr] == 1).sum()) != k or int((y[tr] == -1).sum()) != k):
                                    raise ValueError("Unexpected calibration subset")
                                seed = SEED + outer * 101 + k * 11 + repeat
                                z, _ = features_for(method, rb, rc, rf, y, tr, params, seed)
                                for model in LOW_MODELS:
                                    fit, shift = fit_xy(model, 0, z[tr], y[tr], seed)
                                    yp = predict_xy(fit, shift, z[te])
                                    rows.append(dict(
                                        subject=s, method=method, outer_fold=outer, k_per_class=k,
                                        repeat=repeat, classifier=model,
                                        balanced_accuracy=float(balanced_accuracy_score(y[te], yp)),
                                        accuracy=float(accuracy_score(y[te], yp)), n_test=40,
                                        parameter_policy="fixed_temporal_parameters_train_only",
                                    ))
                                progress.update(1)
                del rb, rc, rf, y
    return pd.DataFrame(rows)
