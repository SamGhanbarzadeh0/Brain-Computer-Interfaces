"""Regularized spatial filters and within-subject motor imagery experiments."""

import json
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import eigh, null_space
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from tqdm.auto import tqdm

from BCI_MI_Data_Prep import SUBJECTS, N_CHANNELS, SEED, EXPECTED_CLASSES
from BCI_MI_Preprocessing import HUMAN_SUBJECTS
from BCI_MI_CSP_Baseline import load_subject, load_flags
from BCI_MI_Classifier_Registry import (
    CLASSIFIERS, PRIMARY, fit_xy, predict_xy, score_xy, output_metrics,
)

HUMAN = tuple(s for s in SUBJECTS if s in HUMAN_SUBJECTS)
RATE = 100


METHODS = ("R_CSP_LU2010", "TRCSP_LOTTE2011", "WTRCSP_LOTTE2011", "TRIAL_SHRINK_CSP")

CSP_PAIRS = 2

RANK_RTOL = 1e-12

WTRCSP_WEIGHT_FLOOR = 1e-08

PARAMETERS = {
    "R_CSP_LU2010": (
        {"beta": 0.0, "gamma": 0.0},
        {"beta": 0.0, "gamma": 0.1},
        {"beta": 0.25, "gamma": 0.0},
        {"beta": 0.25, "gamma": 0.1},
        {"beta": 0.6, "gamma": 0.1},
    ),
    "TRCSP_LOTTE2011": tuple(({"alpha": a} for a in (0.0, 0.03, 0.2, 1.0))),
    "WTRCSP_LOTTE2011": tuple(({"alpha": a} for a in (0.0, 0.03, 0.2, 1.0))),
    "TRIAL_SHRINK_CSP": ({"estimator": "independent_trial_frobenius"},),
}

RCSPA_BETA = (0.0, 0.01, 0.1, 0.2, 0.4, 0.6)

RCSPA_GAMMA = (0.0, 0.001, 0.01, 0.1, 0.2)

RCSPA_GRID = tuple(({"beta": b, "gamma": g} for b in RCSPA_BETA for g in RCSPA_GAMMA))

CAR_Q = np.asarray(null_space(np.ones((1, N_CHANNELS), dtype=float)), dtype=np.float64)


def projected_trials(R):
    """Project trace-normalized trial covariance matrices into the 58-dimensional CAR space."""
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 3 or R.shape[1:] != (59, 59):
        raise ValueError("Expected [trial,59,59]")
    if not np.isfinite(R).all():
        raise ValueError("Nonfinite covariance")
    rr = np.einsum("ai,nab,bj->nij", CAR_Q, R, CAR_Q, optimize=True)
    rr = 0.5 * (rr + rr.transpose(0, 2, 1))
    if np.max(np.abs(np.trace(rr, axis1=1, axis2=2) - 1)) > 0.002:
        raise ValueError("Expected N02 trace-normalised CAR covariance")
    return rr


def regularised_covariance_trial_mean(trials):
    """Estimate shrinkage of the mean covariance from independent training trials."""
    x = np.asarray(trials, dtype=np.float64)
    n, d, _ = x.shape
    if n < 3:
        raise ValueError("Need >=3 independent training trials")
    mean = np.mean(x, axis=0)
    target = np.trace(mean) / d * np.eye(d)
    norm_sq = float(np.sum((mean - target) ** 2))
    noise_sq = float(np.sum((x - mean) ** 2) / (n * (n - 1)))
    lam = float(np.clip(noise_sq / max(norm_sq, 1e-20), 0, 1))
    return ((1 - lam) * mean + lam * target, lam)


def _sym(x):
    return 0.5 * (x + x.T)


def _csp_two_ends(Cpos, Cneg, n_pairs):
    """Whiten the common covariance and select both ends of the CSP spectrum."""
    Cpos = _sym(np.asarray(Cpos, dtype=float))
    Cneg = _sym(np.asarray(Cneg, dtype=float))
    Csum = _sym(Cpos + Cneg)
    evals, U = np.linalg.eigh(Csum)
    if not np.isfinite(evals).all() or evals[-1] <= 0:
        raise np.linalg.LinAlgError("Invalid fixed-CAR common covariance")
    if evals[0] <= RANK_RTOL * evals[-1]:
        raise np.linalg.LinAlgError("CAR 58D common covariance not sufficiently SPD; no eigenmode truncation")
    rank = len(evals)
    if rank < 2 * n_pairs:
        raise ValueError("Insufficient spatial dimensions")
    white = U / np.sqrt(evals)[None, :]
    _, V = np.linalg.eigh(_sym(white.T @ Cpos @ white))
    order = np.r_[np.arange(n_pairs), np.arange(rank - n_pairs, rank)]
    return (white @ V[:, order], rank)


def _directional(Cpos, Cneg, K, alpha, n_pairs):
    """Select the largest eigenvectors of the two directional penalized quotients."""
    if alpha == 0:
        return _csp_two_ends(Cpos, Cneg, n_pairs)
    d = Cpos.shape[0]
    scale = (np.trace(Cpos) + np.trace(Cneg)) / (2 * d)
    penalty = float(alpha) * float(scale) * K
    den1 = _sym(Cneg + penalty)
    den2 = _sym(Cpos + penalty)
    wpos = eigh(
        _sym(Cpos),
        den1,
        subset_by_index=[d - n_pairs, d - 1],
        check_finite=True,
    )[1][:, ::-1]
    wneg = eigh(
        _sym(Cneg),
        den2,
        subset_by_index=[d - n_pairs, d - 1],
        check_finite=True,
    )[1][:, ::-1]
    return (np.c_[wpos, wneg], d)


def source_weight_from_filters(donor_filters):
    """Compute inverse mean absolute unit-norm donor filter weights (Lotte and Guan, 2011)."""
    if not donor_filters:
        raise ValueError("WTRCSP needs same-task donor CSP filters")
    pieces = []
    for W in donor_filters:
        W = np.asarray(W, dtype=float)
        if W.ndim != 2 or W.shape[0] != 59 or W.shape[1] != 2 * CSP_PAIRS:
            raise ValueError("Wrong donor CSP filters")
        columns = W / np.linalg.norm(W, axis=0)[None, :]
        pieces.append(np.mean(np.abs(columns), axis=1))
    average = np.mean(np.asarray(pieces), axis=0)
    if not np.isfinite(average).all() or (average < 0).any():
        raise ValueError("Nonfinite/negative donor channel prior")
    # The floor prevents division by zero in donor channel weights.
    inv = 1 / np.maximum(average, WTRCSP_WEIGHT_FLOOR)
    inv /= np.mean(inv)
    return inv


def _donor_class_means(donors, d):
    """Sum covariance matrices and count trials separately for each donor class."""
    if not donors:
        raise ValueError("No compatible auxiliary training data")
    sums = {-1: np.zeros((d, d)), 1: np.zeros((d, d))}
    counts = {-1: 0, 1: 0}
    for donor in donors:
        rr = np.asarray(donor["R"], float)
        yy = np.asarray(donor["y"], int)
        if rr.ndim != 3 or rr.shape[1:] != (d, d) or rr.shape[0] != len(yy):
            raise ValueError("Invalid donor tensors")
        if not set(np.unique(yy)) == {-1, 1}:
            raise ValueError("Donor classes not aligned")
        for c in (-1, 1):
            subset = rr[yy == c]
            sums[c] += subset.sum(axis=0)
            counts[c] += len(subset)
    return (sums, counts)


def fit_regularized_csp(
    R,
    y,
    train_indices,
    method,
    params=None,
    donors=(),
    donor_filters=(),
    n_pairs=CSP_PAIRS,
):
    """Fit two-pair spatial filters from target training trials and optional same-task donors."""
    if method not in METHODS and method != "CSP_REFERENCE":
        raise KeyError(method)
    params = dict(params or {})
    R = np.asarray(R, dtype=np.float64)
    y = np.asarray(y, dtype=np.int8)
    idx = np.asarray(train_indices, dtype=int)
    if R.ndim != 3 or R.shape[1:] != (58, 58) or R.shape[0] != len(y):
        raise ValueError("Expected reduced CAR covariance")
    if idx.ndim != 1 or len(idx) != len(np.unique(idx)) or min(idx) < 0 or (max(idx) >= len(y)):
        raise ValueError("Bad training indices")
    if not np.isin(y[idx], [-1, 1]).all() or (y[idx] == -1).sum() < 5 or (y[idx] == 1).sum() < 5:
        raise ValueError("Need at least five target training trials per class")
    A = _sym(np.mean(R[idx[y[idx] == 1]], axis=0))
    B = _sym(np.mean(R[idx[y[idx] == -1]], axis=0))
    meta = {"method": method, "n_train": len(idx), "n_donors": len(donors), "effective_rank": 58}
    if method == "CSP_REFERENCE":
        Wr, rank = _csp_two_ends(A, B, n_pairs)
    elif method == "R_CSP_LU2010":
        beta = float(params.get("beta", 0))
        gamma = float(params.get("gamma", 0))
        if not 0 <= beta <= 1 or not 0 <= gamma <= 1:
            raise ValueError("beta/gamma must be in [0,1]")
        if beta > 0:
            dsum, dn = _donor_class_means(donors, 58)
            original = {1: A, -1: B}
            shr = {}
            for c in (-1, 1):
                n = int(np.sum(y[idx] == c))
                denom = (1 - beta) * n + beta * dn[c]
                if denom <= 0:
                    raise ValueError("Empty generic training prior")
                pooled = ((1 - beta) * n * original[c] + beta * dsum[c]) / denom
                shr[c] = (1 - gamma) * pooled + gamma * (np.trace(pooled) / 58) * np.eye(58)
        else:
            shr = {
                1: (1 - gamma) * A + gamma * np.trace(A) / 58 * np.eye(58),
                -1: (1 - gamma) * B + gamma * np.trace(B) / 58 * np.eye(58),
            }
        Wr, rank = _csp_two_ends(shr[1], shr[-1], n_pairs)
        meta.update(beta=beta, gamma=gamma)
    elif method in ("TRCSP_LOTTE2011", "WTRCSP_LOTTE2011"):
        alpha = float(params.get("alpha", 0))
        if alpha < 0:
            raise ValueError("alpha must be nonnegative")
        if method == "TRCSP_LOTTE2011":
            K = np.eye(58)
        elif alpha == 0.0:
            K = np.eye(58)
            meta["donor_prior_used"] = False
        else:
            weights = source_weight_from_filters(donor_filters)
            K = _sym(CAR_Q.T @ (weights[:, None] * CAR_Q))
            meta["donor_weight_ratio"] = float(np.max(weights) / np.min(weights))
            meta["donor_weight_floor"] = WTRCSP_WEIGHT_FLOOR
            meta["donor_prior_used"] = True
        Wr, rank = _directional(A, B, K, alpha, n_pairs)
        meta.update(
            alpha=alpha,
            penalty_type="identity" if method == "TRCSP_LOTTE2011" else "donor_weighted_diagonal",
        )
    elif method == "TRIAL_SHRINK_CSP":
        As, ga = regularised_covariance_trial_mean(R[idx[y[idx] == 1]])
        Bs, gb = regularised_covariance_trial_mean(R[idx[y[idx] == -1]])
        Wr, rank = _csp_two_ends(As, Bs, n_pairs)
        meta.update(shrink_plus=ga, shrink_minus=gb, estimator="trial_level_frobenius_risk")
    W = CAR_Q @ Wr
    for j in range(W.shape[1]):
        p = int(np.argmax(np.abs(W[:, j])))
        if W[p, j] < 0:
            W[:, j] *= -1
    if not np.isfinite(W).all() or W.shape != (59, 2 * n_pairs):
        raise ArithmeticError("Invalid spatial filter")
    meta["effective_rank"] = int(rank)
    return (W, meta)


def csp_features_reduced(R, W):
    """Return log-relative projected variances in the fixed CAR subspace."""
    wr = CAR_Q.T @ np.asarray(W, float)
    v = np.einsum("ci,ncd,di->ni", wr, np.asarray(R, float), wr, optimize=True)
    if np.min(v) < -1e-09:
        raise ArithmeticError("Negative projected variance")
    v = np.maximum(v, 1e-14)
    ans = np.log(v / v.sum(axis=1, keepdims=True))
    if not np.isfinite(ans).all():
        raise ArithmeticError("Nonfinite CSP features")
    return ans


def csp_variance_fractions_reduced(R, W):
    """Return normalized variances for the R-CSP-A aggregation."""
    wr = CAR_Q.T @ np.asarray(W, float)
    v = np.einsum("ci,ncd,di->ni", wr, np.asarray(R, float), wr, optimize=True)
    if np.min(v) < -1e-09:
        raise ArithmeticError("Negative projected variance")
    v = np.maximum(v, 1e-14)
    return v / v.sum(axis=1, keepdims=True)


def fit_rcspa(R, y, train_indices, donors=(), grid=RCSPA_GRID, n_pairs=CSP_PAIRS):
    """Fit Fisher projections and classwise nearest-neighbor distances for the 30 R-CSP-A members."""
    R = np.asarray(R, float)
    y = np.asarray(y, np.int8)
    idx = np.asarray(train_indices, int)
    if idx.ndim != 1 or not len(idx) or len(np.unique(idx)) != len(idx):
        raise ValueError("Invalid R-CSP-A target training indices")
    if np.min(idx) < 0 or np.max(idx) >= len(y):
        raise ValueError("Out-of-range indices")
    if (y[idx] == 1).sum() < 5 or (y[idx] == -1).sum() < 5:
        raise ValueError("Insufficient target training class observations")
    grid = tuple((dict(c) for c in grid))
    if not grid:
        raise ValueError("Empty fixed R-CSP-A grid")
    trained = []
    for cand in grid:
        W, _ = fit_regularized_csp(R, y, idx, "R_CSP_LU2010", cand, donors, n_pairs=n_pairs)
        feat = csp_variance_fractions_reduced(R[idx], W)
        xm = feat[y[idx] == -1]
        xp = feat[y[idx] == 1]
        m0 = xm.mean(0)
        m1 = xp.mean(0)
        sw = ((xm - m0).T @ (xm - m0) + (xp - m1).T @ (xp - m1)) / max(len(idx) - 2, 1)
        sw = _sym(sw)
        ev = np.linalg.eigvalsh(sw)
        # Stabilize the within-class Fisher scatter.
        floor = max(float(ev[-1]) * 1e-10, 1e-14)
        axis = np.linalg.solve(sw + floor * np.eye(sw.shape[0]), m1 - m0)
        norm = float(np.linalg.norm(axis))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise np.linalg.LinAlgError("R-CSP-A Fisher projection degenerate")
        axis /= norm
        projected = feat @ axis
        trained.append(dict(
            filters=W,
            axis=axis,
            z_minus=projected[y[idx] == -1],
            z_plus=projected[y[idx] == 1],
            beta_gamma=cand,
            fisher_floor=floor,
        ))
    return dict(
        members=trained,
        n_train=len(idx),
        n_members=len(trained),
        estimator="Lu2010_matching_score_sum_nearest_neighbor",
        feature="normalized_variance_fractions_not_log",
        fisher="within_class_scatter_with_relative_numerical_floor",
    )


def predict_rcspa(est, R):
    """Aggregate nearest-distance votes; a positive score favors class +1."""
    scores = []
    for member in est["members"]:
        z = csp_variance_fractions_reduced(R, member["filters"]) @ member["axis"]
        minus = np.min(np.abs(z[:, None] - member["z_minus"][None, :]), axis=1)
        plus = np.min(np.abs(z[:, None] - member["z_plus"][None, :]), axis=1)
        diff = np.abs(minus - plus)
        vote = np.divide(minus - plus, diff, out=np.zeros_like(diff), where=diff > 1e-12)
        scores.append(vote)
    score = np.sum(np.asarray(scores), axis=0)
    labels = np.where(score > 0, 1, -1).astype(np.int8)
    if not np.isfinite(score).all():
        raise ArithmeticError("Nonfinite R-CSP-A score")
    return (labels, score)


def subspace_overlap(W1, W2):
    """Compute the mean squared principal-angle cosine between filter spans."""
    A = np.linalg.qr(W1)[0]
    B = np.linalg.qr(W2)[0]
    s = np.linalg.svd(A.T @ B, compute_uv=False)
    return float(np.sum(s * s) / min(A.shape[1], B.shape[1]))

BENCH_METHODS = ("CSP_REFERENCE", *METHODS)
CAL_METHOD_PARAM = {
    "R_CSP_LU2010": {"beta": 0.25, "gamma": 0.10},
    "TRCSP_LOTTE2011": {"alpha": 0.20},
    "WTRCSP_LOTTE2011": {"alpha": 0.20},
    "TRIAL_SHRINK_CSP": {"estimator": "independent_trial_frobenius"},
}
TUNED_METHODS = ("CSP_REFERENCE", *METHODS)
TUNED_MODELS = ("SHRINK_LDA", "SVM_LINEAR")
TUNED_INNER_SPLITS = 3
TUNED_PARAMS = {"CSP_REFERENCE": ({},), **{m: tuple(PARAMETERS[m]) for m in METHODS}}
N_NULL = 20
TRANSFER_METHODS = ("R_CSP_LU2010", "WTRCSP_LOTTE2011")
TRANSFER_MODELS = ("SHRINK_LDA", "SVM_LINEAR")
TRANSFER_REPS = 8


def finite_or_none(value):
    """Return a finite float or None."""
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def load_reduced_covariances(root, splits):
    """Read the same 100 Hz analysis window as N02 and project trial covariances."""
    reduced = {}
    labels = {}
    flags = load_flags(root)
    for s in tqdm(SUBJECTS, desc="Trial covariances", unit="subject"):
        crop, y, _ = load_subject(root, flags, s, RATE)
        demean = np.asarray(crop, dtype=np.float64) - np.mean(
            crop, axis=-1, keepdims=True, dtype=np.float64
        )
        sigma = np.matmul(demean, np.swapaxes(demean, -1, -2)) / float(crop.shape[-1])
        traces = np.trace(sigma, axis1=1, axis2=2)
        if np.any(traces <= 1e-20):
            raise ValueError(f"Nonpositive trial covariance trace: {s}")
        original = sigma / traces[:, None, None]
        reduced[s] = projected_trials(original).astype(np.float64)
        if np.max(np.abs(np.trace(reduced[s], axis1=1, axis2=2) - 1)) >= 2e-4:
            raise ValueError(f"Unexpected reduced covariance trace: {s}")
        labels[s] = y
        if tuple(splits["subjects"][s]["task_pair"]) != tuple(
            EXPECTED_CLASSES[s]
        ):
            raise ValueError(f"Task pair mismatch: {s}")
    return reduced, labels


def matched_donors(splits):
    """Identify distinct donors with the same task pair and recording type."""
    groups = {
        s: (s in HUMAN_SUBJECTS, tuple(splits["subjects"][s]["task_pair"]))
        for s in SUBJECTS
    }
    donors = {
        s: tuple(d for d in SUBJECTS if d != s and groups[d] == groups[s])
        for s in SUBJECTS
    }
    if not all(donors.values()):
        raise ValueError("Every subject needs a task-compatible donor.")
    return donors


def build_donor_priors(reduced, labels, donors):
    """Fit donor CSP filters on all 200 labeled trials of each other recording."""
    priors = {}
    for s in SUBJECTS:
        source = []
        filters = []
        for d in donors[s]:
            if d == s:
                raise ValueError("A target cannot be its own donor.")
            idx = np.arange(len(labels[d]), dtype=int)
            dy = labels[d][idx]
            dr = reduced[d][idx]
            if len(idx) != 200 or (dy == 1).sum() != 100 or (dy == -1).sum() != 100:
                raise ValueError(f"Unexpected donor trials: {d}")
            source.append({"R": dr, "y": dy})
            wf, _ = fit_regularized_csp(reduced[d], labels[d], idx, "CSP_REFERENCE", n_pairs=2)
            filters.append(wf)
        priors[s] = source, filters, [
            {"source": d, "n_source_training_trials": len(labels[d])}
            for d in donors[s]
        ]
    return priors


def prepare_spatial_features(s, method, reduced, labels, splits, donor_priors):
    """Fit and select spatial filters inside each target training fold."""
    R = reduced[s]
    y = labels[s]
    keys = (
        "outer_xtr",
        "outer_xte",
        "outer_ytr",
        "outer_yte",
        "outer_ite",
        "inner_xtr",
        "inner_xva",
        "inner_ytr",
        "inner_yva",
        "selected_index",
        "selected_inner_bacc",
    )
    out = {key: [] for key in keys}
    for of, outer in enumerate(splits["subjects"][s]["outer"]):
        candidates = PARAMETERS[method] if method in PARAMETERS else ({},)
        mean_bacc = []
        for cand in candidates:
            scores = []
            for fi, inner in enumerate(outer["inner"]):
                donors, donor_filters, _ = donor_priors[s]
                tr = np.asarray(inner["train_indices"], int)
                val = np.asarray(inner["validation_indices"], int)
                W, _ = fit_regularized_csp(R, y, tr, method, cand, donors, donor_filters)
                features = csp_features_reduced(R, W)
                lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(features[tr], y[tr])
                scores.append(float(balanced_accuracy_score(y[val], lda.predict(features[val]))))
            mean_bacc.append(float(np.mean(scores)))
        chosen = int(np.argmax(mean_bacc))
        donors, donor_filters, _ = donor_priors[s]
        tr = np.asarray(outer["train_indices"], int)
        te = np.asarray(outer["test_indices"], int)
        W, _ = fit_regularized_csp(R, y, tr, method, candidates[chosen], donors, donor_filters)
        F = csp_features_reduced(R, W)
        out["outer_xtr"].append(F[tr])
        out["outer_xte"].append(F[te])
        out["outer_ytr"].append(y[tr])
        out["outer_yte"].append(y[te])
        out["outer_ite"].append(te)
        out["selected_index"].append(chosen)
        out["selected_inner_bacc"].append(mean_bacc[chosen])
        tmp = {k: [] for k in ("inner_xtr", "inner_xva", "inner_ytr", "inner_yva")}
        for fi, inner in enumerate(outer["inner"]):
            donors, donor_filters, _ = donor_priors[s]
            ti = np.asarray(inner["train_indices"], int)
            va = np.asarray(inner["validation_indices"], int)
            Wi, _ = fit_regularized_csp(R, y, ti, method, candidates[chosen], donors, donor_filters)
            Fi = csp_features_reduced(R, Wi)
            tmp["inner_xtr"].append(Fi[ti])
            tmp["inner_xva"].append(Fi[va])
            tmp["inner_ytr"].append(y[ti])
            tmp["inner_yva"].append(y[va])
        for key in tmp:
            out[key].append(tmp[key])
    d = {k: np.asarray(v) for k, v in out.items()}
    return d


def job_seed(method, s, of, model, v):
    """Assign a reproducible seed to each benchmark fit."""
    return int(SEED + 100000 * BENCH_METHODS.index(method) + 10000 * SUBJECTS.index(s) + 113 * of + 7 * CLASSIFIERS.index(model) + v)


def _benchmark_job(method, s, model, cache):
    folds = []
    preds = []
    inner = []
    for of in range(5):
        means = []
        for variant in (0, 1):
            vals = []
            for fi in range(4):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est, shift = fit_xy(
                        model,
                        variant,
                        cache["inner_xtr"][of, fi],
                        cache["inner_ytr"][of, fi],
                        job_seed(method, s, of, model, variant),
                    )
                    predicted = predict_xy(est, shift, cache["inner_xva"][of, fi])
                vals.append(float(balanced_accuracy_score(cache["inner_yva"][of, fi], predicted)))
            m = float(np.mean(vals))
            means.append(m)
            inner.append(dict(
                method=method,
                subject=s,
                classifier=model,
                outer_fold=of,
                classifier_variant=variant,
                inner_mean_bacc=m,
                spatial_candidate=int(cache["selected_index"][of]),
            ))
        chosen = int(np.argmax(means))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est, shift = fit_xy(
                model,
                chosen,
                cache["outer_xtr"][of],
                cache["outer_ytr"][of],
                job_seed(method, s, of, model, chosen),
            )
            pred = predict_xy(est, shift, cache["outer_xte"][of])
            score = score_xy(est, shift, cache["outer_xte"][of])
        metrics = output_metrics(cache["outer_yte"][of], pred, score)
        metrics["roc_auc"] = finite_or_none(metrics.get("roc_auc"))
        folds.append(dict(
            method=method,
            subject=s,
            recording_type="human" if s in HUMAN else "synthetic",
            classifier=model,
            tier="primary" if model in PRIMARY else "exploratory",
            outer_fold=of,
            rate_hz=RATE,
            n_pairs=2,
            n_train=160,
            n_test=40,
            method_candidate=int(cache["selected_index"][of]),
            chosen_variant=chosen,
            method_inner_bacc=float(cache["selected_inner_bacc"][of]),
            **metrics,
        ))
        for j, trial in enumerate(cache["outer_ite"][of]):
            preds.append(dict(
                method=method,
                subject=s,
                classifier=model,
                outer_fold=of,
                trial_id=int(trial),
                y_true=int(cache["outer_yte"][of, j]),
                y_pred=int(pred[j]),
                score=finite_or_none(score[j]),
                rate_hz=RATE,
            ))
    return (folds, preds, inner)


def run_classifier_benchmark(reduced, labels, splits, donor_priors,
                             methods=BENCH_METHODS, subjects=SUBJECTS,
                             classifiers=CLASSIFIERS):
    """Evaluate each spatial method and classifier on the five held-out folds."""
    folds = []
    predictions = []
    selections = []
    total = len(methods) * len(subjects) * len(classifiers)
    with tqdm(total=total, desc="CSP and classifier comparison", unit="job") as progress:
        for method in methods:
            for s in subjects:
                features = prepare_spatial_features(s, method, reduced, labels, splits, donor_priors)
                for model in classifiers:
                    progress.set_postfix_str(f"{method} {s} {model}", refresh=False)
                    fold_rows, pred_rows, selection_rows = _benchmark_job(method, s, model, features)
                    folds.extend(fold_rows)
                    predictions.extend(pred_rows)
                    selections.extend(selection_rows)
                    progress.update(1)
    return pd.DataFrame(folds), pd.DataFrame(predictions), pd.DataFrame(selections)


def load_n02_reference(root):
    """Read the complete two-pair, 100 Hz comparison from Notebook 02."""
    baseline = pd.read_csv(
        root / "Results" / "N02" / "N02_BCI_MI_Classifier_Benchmark_Fold_Metrics.csv"
    )
    baseline = baseline[baseline.source_rate_hz == RATE]
    required = len(SUBJECTS) * len(CLASSIFIERS) * 5
    if (
        len(baseline) != required
        or baseline.duplicated(["subject", "method", "outer_fold"]).any()
        or not baseline.fixed_csp_pairs.eq(CSP_PAIRS).all()
        or set(baseline.subject) != set(SUBJECTS)
        or set(baseline.method) != set(CLASSIFIERS)
    ):
        raise ValueError("Notebook 02 needs its complete fixed two-pair 100 Hz benchmark.")
    return baseline


def summarize_comparison(baseline, folds):
    """Compare each outer result with the corresponding fixed-CSP N02 result."""
    summary = folds.groupby(
        ["method", "subject", "recording_type", "classifier", "tier"], as_index=False
    ).agg(
        mean_outer_bacc=("balanced_accuracy", "mean"),
        mean_outer_auc=("roc_auc", "mean"),
        sd_outer_bacc=("balanced_accuracy", "std"),
        n_folds=("outer_fold", "count"),
    )
    paired = folds.merge(
        baseline[["subject", "method", "outer_fold", "balanced_accuracy"]].rename(
            columns={"method": "classifier", "balanced_accuracy": "bacc_N02_CSP"}
        ),
        on=["subject", "classifier", "outer_fold"],
        how="left",
        validate="many_to_one",
    )
    if paired.bacc_N02_CSP.isna().any():
        raise ValueError("Missing matched 100 Hz N02 fold results. Run Notebook 02 first.")
    paired["paired_delta_bacc"] = paired.balanced_accuracy - paired.bacc_N02_CSP
    lda = paired[(paired.method == "CSP_REFERENCE") & (paired.classifier == "SHRINK_LDA")]
    if len(lda) != len(SUBJECTS) * 5 or np.max(np.abs(lda.paired_delta_bacc)) > 1e-10:
        raise ValueError("CSP-reference shrinkage LDA differs from the N02 fold results.")
    return summary, paired


def _rcspa_job(s, reduced, labels, splits, donor_priors):
    R = reduced[s]
    y = labels[s]
    donors, _, provenance = donor_priors[s]
    folds = []
    predictions = []
    for of, outer in enumerate(splits["subjects"][s]["outer"]):
        tr = np.asarray(outer["train_indices"], int)
        te = np.asarray(outer["test_indices"], int)
        ensemble = fit_rcspa(R, y, tr, donors, grid=RCSPA_GRID, n_pairs=CSP_PAIRS)
        yp, score = predict_rcspa(ensemble, R[te])
        met = output_metrics(y[te], yp, score)
        folds.append(dict(
            method="R_CSP_A_LU2010",
            subject=s,
            recording_type="human" if s in HUMAN else "synthetic",
            outer_fold=of,
            n_train=160,
            n_test=40,
            n_donors=len(donors),
            donor_trials=[p["n_source_training_trials"] for p in provenance],
            aggregation_members=ensemble["n_members"],
            classifier="FDA_NNC_AGGREGATE",
            balanced_accuracy=float(met["balanced_accuracy"]),
            accuracy=float(met["accuracy"]),
            roc_auc=finite_or_none(met["roc_auc"]),
        ))
        for j, trial in enumerate(te):
            predictions.append(dict(
                method="R_CSP_A_LU2010",
                subject=s,
                outer_fold=of,
                trial_id=int(trial),
                y_true=int(y[trial]),
                y_pred=int(yp[j]),
                score=float(score[j]),
            ))
    return (folds, predictions)


def run_rcspa_benchmark(reduced, labels, splits, donor_priors, subjects=SUBJECTS):
    """Evaluate the R-CSP-A aggregation separately from the 30 classifiers."""
    folds = []
    predictions = []
    for s in tqdm(subjects, desc="R-CSP-A", unit="subject"):
        fold_rows, pred_rows = _rcspa_job(s, reduced, labels, splits, donor_priors)
        folds.extend(fold_rows)
        predictions.extend(pred_rows)
    return pd.DataFrame(folds), pd.DataFrame(predictions)


def paired_rcspa_context(rcspa_folds, paired):
    """Compare R-CSP-A with the two CSP baselines on matching folds."""
    context = paired[
        paired.method.isin(["CSP_REFERENCE", "R_CSP_LU2010"])
        & (paired.classifier == "SHRINK_LDA")
    ][["subject", "outer_fold", "method", "balanced_accuracy"]].pivot(
        index=["subject", "outer_fold"], columns="method", values="balanced_accuracy"
    ).reset_index()
    result = rcspa_folds.merge(
        context,
        on=["subject", "outer_fold"],
        how="left",
        validate="one_to_one",
    )
    for comparator, col in [
        ("CSP_REFERENCE", "delta_vs_n02_exact_CSP_SHRINK_LDA"),
        ("R_CSP_LU2010", "delta_vs_single_cv_RCSP_SHRINK_LDA"),
    ]:
        result[col] = result["balanced_accuracy"] - result[comparator]
    return result


def _calibration_job(method, s, reduced, labels, splits, calibration_subsets, donor_priors):
    y = labels[s]
    R = reduced[s]
    rows = []
    stability = []
    for of in range(5):
        te = np.asarray(splits["subjects"][s]["outer"][of]["test_indices"], int)
        outertr = set(splits["subjects"][s]["outer"][of]["train_indices"])
        donors, donor_filters, _ = donor_priors[s]
        for k in (10, 20, 40, 60, 80):
            samples = calibration_subsets["subjects"][s][str(of)][str(k)]
            local = []
            for entry in samples:
                tr = np.asarray(entry["train_indices"], int)
                repeat = int(entry["repeat"])
                if len(tr) != 2 * k or not set(tr).issubset(outertr):
                    raise ValueError("Calibration subset does not match the outer training trials.")
                if np.intersect1d(tr, te).size:
                    raise ValueError("Calibration subset overlaps with the outer test trials.")
                if (y[tr] == 1).sum() != k or (y[tr] == -1).sum() != k:
                    raise ValueError("Calibration subset needs k trials from each class.")
                W, _ = fit_regularized_csp(
                    R,
                    y,
                    tr,
                    method,
                    CAL_METHOD_PARAM[method],
                    donors,
                    donor_filters,
                )
                feat = csp_features_reduced(R, W)
                local.append((repeat, W))
                for model in PRIMARY:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        est, shift = fit_xy(
                            model,
                            0,
                            feat[tr],
                            y[tr],
                            SEED + 10000 * METHODS.index(method) + 1000 * SUBJECTS.index(s) + of * 100 + k + repeat,
                        )
                        p = predict_xy(est, shift, feat[te])
                        score = score_xy(est, shift, feat[te])
                    met = output_metrics(y[te], p, score)
                    rows.append(dict(
                        method=method,
                        subject=s,
                        outer_fold=of,
                        k_per_class=k,
                        repeat=repeat,
                        classifier=model,
                        n_train=2 * k,
                        n_test=len(te),
                        n_donors=len(donors),
                        balanced_accuracy=float(met["balanced_accuracy"]),
                        accuracy=float(met["accuracy"]),
                        roc_auc=finite_or_none(met["roc_auc"]),
                        fixed_hyperparameters=True,
                    ))
            if len(local) > 1:
                for i in range(len(local)):
                    for j in range(i + 1, len(local)):
                        stability.append(dict(
                            method=method,
                            subject=s,
                            outer_fold=of,
                            k_per_class=k,
                            replicate_1=int(local[i][0]),
                            replicate_2=int(local[j][0]),
                            subspace_overlap=subspace_overlap(local[i][1], local[j][1]),
                        ))
    return (rows, stability)


def run_fixed_calibration(reduced, labels, splits, calibration_subsets, donor_priors):
    """Evaluate the fixed spatial and classifier parameters on the N02 subsets."""
    rows = []
    stability = []
    jobs = [(method, s) for method in METHODS for s in HUMAN]
    for method, s in tqdm(jobs, desc="Fixed calibration", unit="job"):
        r, st = _calibration_job(
            method,
            s,
            reduced,
            labels,
            splits,
            calibration_subsets,
            donor_priors,
        )
        rows.extend(r)
        stability.extend(st)
    return pd.DataFrame(rows), pd.DataFrame(stability)


def _null_job(method, s, reduced, labels, splits, donor_priors):
    records = []
    R = reduced[s]
    y = labels[s]
    for of, outer in enumerate(splits["subjects"][s]["outer"]):
        tr = np.asarray(outer["train_indices"], int)
        te = np.asarray(outer["test_indices"], int)
        source, _, _ = donor_priors[s]
        for r in range(N_NULL):
            rng = np.random.default_rng(SEED + 100000 * METHODS.index(method) + 2000 * SUBJECTS.index(s) + of * 101 + r)
            shuffled = y.copy()
            shuffled[tr] = rng.permutation(y[tr])
            donor_shuf = []
            donor_w = []
            for d in source:
                dy = rng.permutation(d["y"])
                donor_shuf.append({"R": d["R"], "y": dy})
                wd, _ = fit_regularized_csp(d["R"], dy, np.arange(len(dy)), "CSP_REFERENCE")
                donor_w.append(wd)
            W, _ = fit_regularized_csp(
                R,
                shuffled,
                tr,
                method,
                CAL_METHOD_PARAM[method],
                donor_shuf,
                donor_w,
            )
            feat = csp_features_reduced(R, W)
            model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(feat[tr], shuffled[tr])
            b = float(balanced_accuracy_score(y[te], model.predict(feat[te])))
            records.append(dict(
                method=method,
                subject=s,
                outer_fold=of,
                permutation=r,
                balanced_accuracy=b,
                source_and_target_training_labels_permuted=True,
            ))
    return records


def run_label_shuffle_control(reduced, labels, splits, donor_priors):
    """Permute target training and donor labels independently for each fold."""
    records = []
    jobs = [(method, s) for method in METHODS for s in HUMAN]
    for method, s in tqdm(jobs, desc="Training-label permutations", unit="job"):
        records.extend(_null_job(method, s, reduced, labels, splits, donor_priors))
    return pd.DataFrame(records)


def lowk_seed(method, s, of, k, repeat):
    """Assign a reproducible seed to each calibration draw."""
    return int(SEED + 300000 * TUNED_METHODS.index(method) + 30000 * SUBJECTS.index(s) + 1100 * of + 17 * k + repeat)


def _tuned_lowk_job(method, s, reduced, labels, splits, calibration_subsets, donor_priors):
    R = reduced[s]
    y = labels[s]
    records = []
    preds = []
    selected = []
    for of, outer in enumerate(splits["subjects"][s]["outer"]):
        te = np.asarray(outer["test_indices"], int)
        source, w_donor, _ = donor_priors[s]
        target_train = set(outer["train_indices"])
        for k in (10, 20, 40, 60, 80):
            for sample in calibration_subsets["subjects"][s][str(of)][str(k)]:
                repeat = int(sample["repeat"])
                tr = np.asarray(sample["train_indices"], int)
                if len(tr) != 2 * k or not set(tr).issubset(target_train):
                    raise ValueError("Calibration subset does not match the outer training trials.")
                if np.intersect1d(tr, te).size:
                    raise ValueError("Calibration subset overlaps with the outer test trials.")
                if (y[tr] == 1).sum() != k or (y[tr] == -1).sum() != k:
                    raise ValueError("Calibration subset needs k trials from each class.")
                seed = lowk_seed(method, s, of, k, repeat)
                cv = list(StratifiedKFold(
                    n_splits=TUNED_INNER_SPLITS,
                    shuffle=True,
                    random_state=seed,
                ).split(np.zeros(len(tr)), y[tr]))
                candidates = []
                criterion = []
                for ci, param in enumerate(TUNED_PARAMS[method]):
                    pair_features = []
                    scores = []
                    for ti, va in cv:
                        inner_tr = tr[ti]
                        inner_va = tr[va]
                        W, _ = fit_regularized_csp(R, y, inner_tr, method, param, source, w_donor)
                        f = csp_features_reduced(R, W)
                        xtr, xva = (f[inner_tr], f[inner_va])
                        pair_features.append((xtr, xva, y[inner_tr], y[inner_va]))
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            ld = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(xtr, y[inner_tr])
                            scores.append(float(balanced_accuracy_score(y[inner_va], ld.predict(xva))))
                    criterion.append(float(np.mean(scores)))
                    candidates.append(pair_features)
                ci = int(np.argmax(criterion))
                inner = candidates[ci]
                param = dict(TUNED_PARAMS[method][ci])
                W, _ = fit_regularized_csp(R, y, tr, method, param, source, w_donor)
                all_f = csp_features_reduced(R, W)
                for model in TUNED_MODELS:
                    variant_scores = []
                    for variant in (0, 1):
                        ss = []
                        for xtr, xva, ytr, yva in inner:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                est, shift = fit_xy(model, variant, xtr, ytr, seed + variant)
                                yp = predict_xy(est, shift, xva)
                            ss.append(float(balanced_accuracy_score(yva, yp)))
                        variant_scores.append(float(np.mean(ss)))
                    chosen_variant = int(np.argmax(variant_scores))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        est, shift = fit_xy(
                            model,
                            chosen_variant,
                            all_f[tr],
                            y[tr],
                            seed + chosen_variant,
                        )
                        yp = predict_xy(est, shift, all_f[te])
                        sc = score_xy(est, shift, all_f[te])
                    met = output_metrics(y[te], yp, sc)
                    records.append(dict(
                        method=method,
                        subject=s,
                        outer_fold=of,
                        k_per_class=k,
                        repeat=repeat,
                        classifier=model,
                        n_train=int(2 * k),
                        n_test=int(len(te)),
                        balanced_accuracy=float(met["balanced_accuracy"]),
                        accuracy=float(met["accuracy"]),
                        roc_auc=finite_or_none(met["roc_auc"]),
                        spatial_candidate=ci,
                        selected_spatial_params=json.dumps(param, sort_keys=True),
                        classifier_variant=chosen_variant,
                        spatial_inner_bacc=criterion[ci],
                        classifier_inner_bacc=variant_scores[chosen_variant],
                        n_inner_folds=TUNED_INNER_SPLITS,
                        selection_data="target_subset_inner_cv_only",
                    ))
                    selected.append(dict(
                        method=method,
                        subject=s,
                        outer_fold=of,
                        k_per_class=k,
                        repeat=repeat,
                        classifier=model,
                        spatial_candidate=ci,
                        classifier_variant=chosen_variant,
                        spatial_params=json.dumps(param, sort_keys=True),
                    ))
                    for j, trial in enumerate(te):
                        preds.append(dict(
                            method=method,
                            subject=s,
                            outer_fold=of,
                            k_per_class=k,
                            repeat=repeat,
                            classifier=model,
                            trial_id=int(trial),
                            y_true=int(y[trial]),
                            y_pred=int(yp[j]),
                            score=finite_or_none(sc[j]),
                        ))
    return (records, preds, selected)


def run_nested_lowk_sensitivity(reduced, labels, splits, calibration_subsets, donor_priors):
    """Tune parameters within each small calibration subset before testing."""
    rows = []
    predictions = []
    selections = []
    jobs = [(method, s) for method in TUNED_METHODS for s in HUMAN]
    for method, s in tqdm(jobs, desc="Nested calibration", unit="job"):
        r, p, sel = _tuned_lowk_job(
            method,
            s,
            reduced,
            labels,
            splits,
            calibration_subsets,
            donor_priors,
        )
        rows.extend(r)
        predictions.extend(p)
        selections.extend(sel)
    return pd.DataFrame(rows), pd.DataFrame(predictions), pd.DataFrame(selections)


def _sham_source_map(s, of, rep, labels, donors):
    lookup = {}
    seed = SEED + 501001 + 190003 * SUBJECTS.index(s) + 173 * of + rep
    for j, d in enumerate(donors[s]):
        rng = np.random.default_rng(seed + 1777 * j)
        idx = np.arange(len(labels[d]), dtype=int)
        yy = labels[d][idx]
        permuted = rng.permutation(yy)
        lookup[d] = {int(ii): int(label) for ii, label in zip(idx, permuted)}
    return lookup


def _control_donors(s, reduced, labels, donors, donor_priors, sham):
    if sham is None:
        return donor_priors[s][:2]
    sources = []
    filters = []
    for d in donors[s]:
        idx = np.arange(len(labels[d]), dtype=int)
        yy = np.asarray([sham[d][int(i)] for i in idx], dtype=np.int8)
        source = {"R": reduced[d][idx], "y": yy}
        sources.append(source)
        W, _ = fit_regularized_csp(source["R"], yy, np.arange(len(idx)), "CSP_REFERENCE")
        filters.append(W)
    return (sources, filters)


def _control_cv_choose(R, y, s, of, method, sham, reduced, labels, splits, donor_priors, donors):
    outer = splits["subjects"][s]["outer"][of]
    quality = []
    donor, dw = _control_donors(s, reduced, labels, donors, donor_priors, sham)
    for param in PARAMETERS[method]:
        scores = []
        for inner in outer["inner"]:
            ti = np.asarray(inner["train_indices"], int)
            va = np.asarray(inner["validation_indices"], int)
            w, _ = fit_regularized_csp(R, y, ti, method, param, donor, dw)
            f = csp_features_reduced(R, w)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(f[ti], y[ti])
                scores.append(float(balanced_accuracy_score(y[va], clf.predict(f[va]))))
        quality.append(float(np.mean(scores)))
    return int(np.argmax(quality))


def _transfer_job(method, s, reduced, labels, splits, donor_priors, donors):
    R = reduced[s]
    y = labels[s]
    records = []
    raw_preds = []
    for of, outer in enumerate(splits["subjects"][s]["outer"]):
        ti = np.asarray(outer["train_indices"], int)
        te = np.asarray(outer["test_indices"], int)
        true_choice = _control_cv_choose(
            R,
            y,
            s,
            of,
            method,
            None,
            reduced,
            labels,
            splits,
            donor_priors,
            donors,
        )
        donor, dw = _control_donors(s, reduced, labels, donors, donor_priors, None)
        true_param = dict(PARAMETERS[method][true_choice])
        true_w, _ = fit_regularized_csp(R, y, ti, method, true_param, donor, dw)
        no_method = "R_CSP_LU2010" if method == "R_CSP_LU2010" else "TRCSP_LOTTE2011"
        no_param = {"beta": 0.0, "gamma": true_param["gamma"]} if method == "R_CSP_LU2010" else {"alpha": true_param["alpha"]}
        no_w, _ = fit_regularized_csp(R, y, ti, no_method, no_param)
        conditions = [
            ("true_donor", -1, true_w, true_choice),
            ("no_transfer", -1, no_w, true_choice),
        ]
        for rep in range(TRANSFER_REPS):
            sham = _sham_source_map(s, of, rep, labels, donors)
            ci = _control_cv_choose(
                R,
                y,
                s,
                of,
                method,
                sham,
                reduced,
                labels,
                splits,
                donor_priors,
                donors,
            )
            donor_sham, weights_sham = _control_donors(s, reduced, labels, donors, donor_priors, sham)
            sh_w, _ = fit_regularized_csp(
                R,
                y,
                ti,
                method,
                PARAMETERS[method][ci],
                donor_sham,
                weights_sham,
            )
            conditions.append(("sham_labels", rep, sh_w, ci))
        for condition, rep, w, ci in conditions:
            f = csp_features_reduced(R, w)
            for model in TRANSFER_MODELS:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est, shift = fit_xy(model, 0, f[ti], y[ti], SEED + SUBJECTS.index(s) * 101 + of)
                    yp = predict_xy(est, shift, f[te])
                    sc = score_xy(est, shift, f[te])
                met = output_metrics(y[te], yp, sc)
                records.append(dict(
                    method=method,
                    subject=s,
                    outer_fold=of,
                    condition=condition,
                    replicate=rep,
                    classifier=model,
                    balanced_accuracy=float(met["balanced_accuracy"]),
                    accuracy=float(met["accuracy"]),
                    roc_auc=finite_or_none(met["roc_auc"]),
                    spatial_candidate=ci,
                    cls_variant=0,
                    n_train=160,
                    n_test=40,
                ))
                for j, trial in enumerate(te):
                    raw_preds.append(dict(
                        method=method,
                        subject=s,
                        outer_fold=of,
                        condition=condition,
                        replicate=rep,
                        classifier=model,
                        trial_id=int(trial),
                        y_true=int(y[trial]),
                        y_pred=int(yp[j]),
                        score=finite_or_none(sc[j]),
                    ))
    return (records, raw_preds)


def run_donor_transfer_controls(reduced, labels, splits, donor_priors, donors):
    """Compare labeled, shuffled-label and no-transfer priors on the same trials."""
    records = []
    predictions = []
    jobs = [(method, s) for method in TRANSFER_METHODS for s in HUMAN]
    for method, s in tqdm(jobs, desc="Donor transfer", unit="job"):
        rows, preds = _transfer_job(method, s, reduced, labels, splits, donor_priors, donors)
        records.extend(rows)
        predictions.extend(preds)
    folds = pd.DataFrame(records)
    grouped = folds.groupby(
        ["method", "subject", "classifier", "condition"]
    )["balanced_accuracy"].mean().unstack("condition")
    contrast = grouped.assign(
        delta_true_minus_sham=grouped["true_donor"] - grouped["sham_labels"],
        delta_true_minus_no_transfer=grouped["true_donor"] - grouped["no_transfer"],
    ).reset_index()
    return folds, pd.DataFrame(predictions), contrast


def compute_diagnostic_metrics(predictions, fold_metrics):
    """Calculate classification metrics within each held-out fold."""
    keys = ["method", "subject", "classifier", "outer_fold"]
    source = predictions[keys + ["y_true", "y_pred", "score"]].copy()
    yt = source.y_true.to_numpy(dtype=int)
    yp = source.y_pred.to_numpy(dtype=int)
    for label, mask in [
        ("tn", (yt == -1) & (yp == -1)),
        ("fp", (yt == -1) & (yp == 1)),
        ("fn", (yt == 1) & (yp == -1)),
        ("tp", (yt == 1) & (yp == 1)),
    ]:
        source[label] = mask.astype(np.int16)
    groups = source.groupby(keys, sort=False)
    counts = groups[["tn", "fp", "fn", "tp"]].sum().reset_index()
    tn = counts.tn.to_numpy(dtype=float)
    fp = counts.fp.to_numpy(dtype=float)
    fn = counts.fn.to_numpy(dtype=float)
    tp = counts.tp.to_numpy(dtype=float)

    def divide(a, b, undefined=np.nan):
        return np.divide(a, b, out=np.full_like(a, undefined, dtype=float), where=b != 0)
    count = tn + fp + fn + tp
    counts["n_test"] = count.astype(int)
    counts["accuracy"] = (tp + tn) / count
    counts["balanced_accuracy"] = 0.5 * (divide(tp, tp + fn) + divide(tn, tn + fp))
    counts["precision"] = divide(tp, tp + fp, 0)
    counts["sensitivity"] = divide(tp, tp + fn)
    counts["specificity"] = divide(tn, tn + fp)
    counts["negative_predictive_value"] = divide(tn, tn + fn)
    counts["f1"] = divide(2 * tp, 2 * tp + fp + fn, 0)
    counts["macro_f1"] = 0.5 * (divide(2 * tp, 2 * tp + fp + fn, 0) + divide(2 * tn, 2 * tn + fp + fn, 0))
    counts["mcc"] = divide(
        tp * tn - fp * fn,
        np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
        0,
    )
    expected = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (count * count)
    counts["cohens_kappa"] = divide(counts.accuracy.to_numpy() - expected, 1 - expected, 0)
    counts["false_positive_rate"] = divide(fp, fp + tn)
    counts["false_negative_rate"] = divide(fn, fn + tp)
    counts["false_discovery_rate"] = divide(fp, fp + tp)
    score_rows = []
    with tqdm(
        total=len(counts),
        desc="Fold ROC-AUC and average precision",
        unit="fold",
        leave=True,
    ) as bar:
        for key, group_pred in groups:
            yy = (group_pred.y_true.to_numpy(dtype=int) == 1).astype(int)
            scores = group_pred.score.to_numpy(dtype=float)
            okay = bool(np.isfinite(scores).all())
            score_rows.append((
                *key,
                float(roc_auc_score(yy, scores)) if okay else np.nan,
                float(average_precision_score(yy, scores)) if okay else np.nan,
                okay,
            ))
            bar.update(1)
    score_df = pd.DataFrame(
        score_rows,
        columns=keys + ["roc_auc", "average_precision", "usable_continuous_score"],
    )
    diagnostic_folds = counts.merge(score_df, on=keys, validate="one_to_one")
    diagnostic_folds["recording_type"] = diagnostic_folds.subject.map({s: "human" if s in HUMAN else "synthetic" for s in SUBJECTS})
    joined = diagnostic_folds.merge(
        fold_metrics[keys + ["accuracy", "balanced_accuracy", "roc_auc", "tn", "fp", "fn", "tp"]],
        on=keys, suffixes=("", "_previous"), validate="one_to_one",
    )
    for column in ("accuracy", "balanced_accuracy"):
        if np.max(np.abs(joined[column] - joined[column + "_previous"])) >= 1e-10:
            raise ValueError(f"Fold metric mismatch: {column}")
    for column in ("tn", "fp", "fn", "tp"):
        if not np.array_equal(joined[column], joined[column + "_previous"]):
            raise ValueError(f"Confusion counts differ: {column}")
    scored = joined.roc_auc.notna() & joined.roc_auc_previous.notna()
    if scored.any():
        difference = joined.loc[scored, "roc_auc"] - joined.loc[scored, "roc_auc_previous"]
        if np.max(np.abs(difference)) >= 1e-10:
            raise ValueError("Fold ROC-AUC values differ.")
    cols = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "negative_predictive_value",
        "f1",
        "macro_f1",
        "mcc",
        "cohens_kappa",
        "false_positive_rate",
        "false_negative_rate",
        "false_discovery_rate",
        "roc_auc",
        "average_precision",
    ]
    subjects = ["method", "subject", "recording_type", "classifier"]
    diagnostic_subjects = diagnostic_folds.groupby(subjects, as_index=False).agg(
        **{col: (col, "mean") for col in cols},
        n_folds=("outer_fold", "count"),
        n_scored_folds=("usable_continuous_score", "sum"),
        **{k: (k, "sum") for k in ("tn", "fp", "fn", "tp")},
    )
    for col in ("roc_auc", "average_precision"):
        diagnostic_subjects.loc[diagnostic_subjects.n_scored_folds != 5, col] = np.nan
    diagnostic_human = diagnostic_subjects.query("recording_type == 'human'").groupby(["method", "classifier"], as_index=False)[cols].mean()
    diagnostic_synthetic = diagnostic_subjects.query("recording_type == 'synthetic'").groupby(["method", "classifier"], as_index=False)[cols].mean()
    score_coverage = diagnostic_subjects.groupby(["method", "classifier"], as_index=False).agg(
        n_complete_subjects=("n_scored_folds", lambda x: int(np.sum(x == 5))),
        n_total_subjects=("subject", "count"),
    )
    return (
        diagnostic_folds,
        diagnostic_subjects,
        diagnostic_human,
        diagnostic_synthetic,
        score_coverage,
    )
