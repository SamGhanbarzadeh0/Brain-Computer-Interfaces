"""Classifiers for spatially filtered motor imagery EEG."""

import inspect
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    BaggingClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
)

PRIMARY = (
    "SHRINK_LDA",
    "REG_QDA",
    "LOGREG_L2",
    "SVM_LINEAR",
    "SVM_RBF",
    "TREE_CART",
    "RANDOM_FOREST",
    "EBM",
)
CLASSIFIERS = (
    "SHRINK_LDA",
    "DIAG_LDA",
    "REG_QDA",
    "LOGREG_L2",
    "LOGREG_L1",
    "LOGREG_ELASTIC",
    "RIDGE",
    "SVM_LINEAR",
    "SVM_RBF",
    "SVM_POLY2",
    "GAUSSIAN_NB",
    "GAUSSIAN_PROCESS",
    "KERNEL_LOGREG_NYSTROEM",
    "NEAREST_CENTROID",
    "SHRUNKEN_CENTROID",
    "KNN",
    "KNN_WEIGHTED",
    "TREE_CART",
    "RANDOM_FOREST",
    "EXTRA_TREES",
    "BAGGING_TREES",
    "ADABOOST",
    "GRADIENT_BOOST",
    "HIST_GRADIENT_BOOST",
    "XGBOOST",
    "LIGHTGBM",
    "CATBOOST",
    "SPLINE_GAM",
    "EBM",
    "RANDOM_SUBSPACE_LDA",
)
EXTRA_MODULES = {
    "XGBOOST": "xgboost",
    "LIGHTGBM": "lightgbm",
    "CATBOOST": "catboost",
    "EBM": "interpret",
}
PIP_EXTRAS = {
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "interpret": "interpret-core",
}


class DiagonalPooledLDA(BaseEstimator, ClassifierMixin):
    """Explicit pooled diagonal Gaussian LDA, not GaussianNB/unpooled QDA."""

    def __init__(self, variance_floor=1e-8):
        self.variance_floor = variance_floor

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Binary classification only")
        m0 = X[y == self.classes_[0]].mean(axis=0)
        m1 = X[y == self.classes_[1]].mean(axis=0)
        z = X - np.where((y == self.classes_[0])[:, None], m0, m1)
        v = np.maximum(np.mean(z * z, axis=0), self.variance_floor)
        self.coef_ = (m1 - m0) / v
        self.intercept_ = -0.5 * np.sum((m1 * m1 - m0 * m0) / v) + np.log(
            (y == self.classes_[1]).mean() / (y == self.classes_[0]).mean()
        )
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict(self, X):
        return np.where(
            self.decision_function(X) >= 0, self.classes_[1], self.classes_[0]
        )


def _ebm(seed, variant):
    from interpret.glassbox import ExplainableBoostingClassifier

    params = dict(
        interactions=0,
        learning_rate=0.06 if variant == 0 else 0.04,
        max_rounds=40 if variant == 0 else 65,
        outer_bags=1,
        inner_bags=0,
        n_jobs=1,
        random_state=seed,
    )
    allowed = inspect.signature(ExplainableBoostingClassifier).parameters
    return ExplainableBoostingClassifier(
        **{k: v for k, v in params.items() if k in allowed}
    )


def model_factory(name, variant=0, seed=20261120):
    """Construct a fresh estimator for one of two parameter sets."""
    if name not in CLASSIFIERS:
        raise KeyError(name)
    if variant not in (0, 1):
        raise ValueError("variant must be 0 or 1")
    c = 0.3 if variant == 0 else 3.0
    if name == "SHRINK_LDA":
        return LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto" if variant == 0 else 0.3
        )
    if name == "DIAG_LDA":
        return make_pipeline(
            StandardScaler(),
            DiagonalPooledLDA(variance_floor=1e-8 if variant == 0 else 1e-6),
        )
    if name == "REG_QDA":
        return make_pipeline(
            StandardScaler(),
            QuadraticDiscriminantAnalysis(reg_param=0.3 if variant == 0 else 0.7),
        )
    if name == "LOGREG_L2":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, penalty="l2", max_iter=700, random_state=seed),
        )
    if name == "LOGREG_L1":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c, penalty="l1", solver="liblinear", max_iter=700, random_state=seed
            ),
        )
    if name == "LOGREG_ELASTIC":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c,
                penalty="elasticnet",
                l1_ratio=0.2 if variant == 0 else 0.8,
                solver="saga",
                max_iter=1000,
                tol=1e-3,
                random_state=seed,
            ),
        )
    if name == "RIDGE":
        return make_pipeline(
            StandardScaler(), RidgeClassifier(alpha=1.0 if variant == 0 else 10.0)
        )
    if name == "SVM_LINEAR":
        return make_pipeline(
            StandardScaler(), SVC(kernel="linear", C=c, random_state=seed)
        )
    if name == "SVM_RBF":
        return make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=c, gamma="scale", random_state=seed)
        )
    if name == "SVM_POLY2":
        return make_pipeline(
            StandardScaler(),
            SVC(
                kernel="poly",
                degree=2,
                C=c,
                gamma="scale",
                coef0=1.0,
                random_state=seed,
            ),
        )
    if name == "GAUSSIAN_NB":
        return make_pipeline(
            StandardScaler(), GaussianNB(var_smoothing=1e-9 if variant == 0 else 1e-6)
        )
    if name == "GAUSSIAN_PROCESS":
        return make_pipeline(
            StandardScaler(),
            GaussianProcessClassifier(
                kernel=RBF(length_scale=1.0 if variant == 0 else 2.0),
                optimizer=None,
                max_iter_predict=30,
                random_state=seed,
                n_jobs=1,
            ),
        )
    if name == "KERNEL_LOGREG_NYSTROEM":
        return make_pipeline(
            StandardScaler(),
            Nystroem(
                kernel="rbf",
                gamma=0.2 if variant == 0 else 0.8,
                n_components=20,
                random_state=seed,
            ),
            LogisticRegression(C=1.0, max_iter=700, random_state=seed),
        )
    if name == "NEAREST_CENTROID":
        return make_pipeline(
            StandardScaler(),
            NearestCentroid(metric="euclidean" if variant == 0 else "manhattan"),
        )
    if name == "SHRUNKEN_CENTROID":
        return make_pipeline(
            StandardScaler(),
            NearestCentroid(shrink_threshold=0.1 if variant == 0 else 0.3),
        )
    if name == "KNN":
        return make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=3 if variant == 0 else 7, n_jobs=1),
        )
    if name == "KNN_WEIGHTED":
        return make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=3 if variant == 0 else 7, weights="distance", n_jobs=1
            ),
        )
    if name == "TREE_CART":
        return DecisionTreeClassifier(
            max_depth=2 if variant == 0 else 4, min_samples_leaf=5, random_state=seed
        )
    if name == "RANDOM_FOREST":
        return RandomForestClassifier(
            n_estimators=25 if variant == 0 else 50,
            max_depth=3,
            min_samples_leaf=3,
            n_jobs=1,
            random_state=seed,
        )
    if name == "EXTRA_TREES":
        return ExtraTreesClassifier(
            n_estimators=25 if variant == 0 else 50,
            max_depth=3,
            min_samples_leaf=3,
            n_jobs=1,
            random_state=seed,
        )
    if name == "BAGGING_TREES":
        return BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=3, min_samples_leaf=3),
            n_estimators=15 if variant == 0 else 30,
            max_samples=0.8,
            n_jobs=1,
            random_state=seed,
        )
    if name == "ADABOOST":
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),
            n_estimators=25 if variant == 0 else 50,
            learning_rate=0.4,
            random_state=seed,
        )
    if name == "GRADIENT_BOOST":
        return GradientBoostingClassifier(
            n_estimators=25 if variant == 0 else 50,
            learning_rate=0.1,
            max_depth=2,
            random_state=seed,
        )
    if name == "HIST_GRADIENT_BOOST":
        return HistGradientBoostingClassifier(
            max_iter=25 if variant == 0 else 50,
            learning_rate=0.1,
            max_leaf_nodes=7,
            min_samples_leaf=5,
            random_state=seed,
        )
    if name == "XGBOOST":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=30 if variant == 0 else 50,
            max_depth=2,
            learning_rate=0.1,
            subsample=1.0,
            colsample_bytree=1.0,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
        )
    if name == "LIGHTGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=30 if variant == 0 else 50,
            num_leaves=7,
            max_depth=3,
            min_child_samples=5,
            learning_rate=0.1,
            verbosity=-1,
            n_jobs=1,
            random_state=seed,
        )
    if name == "CATBOOST":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=30 if variant == 0 else 50,
            depth=3,
            learning_rate=0.1,
            verbose=False,
            thread_count=1,
            allow_writing_files=False,
            random_seed=seed,
        )
    if name == "SPLINE_GAM":
        return make_pipeline(
            StandardScaler(),
            SplineTransformer(
                n_knots=4 if variant == 0 else 5, degree=2, include_bias=False
            ),
            LogisticRegression(C=1.0, max_iter=700, random_state=seed),
        )
    if name == "EBM":
        return _ebm(seed, variant)
    if name == "RANDOM_SUBSPACE_LDA":
        return make_pipeline(
            StandardScaler(),
            BaggingClassifier(
                estimator=LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                n_estimators=15 if variant == 0 else 25,
                max_features=0.75,
                bootstrap_features=False,
                n_jobs=1,
                random_state=seed,
            ),
        )
    raise RuntimeError("Missing registry implementation: " + name)


def fit_xy(name, variant, X, y, seed):
    """Some third-party estimators require binary 0/1 labels; translate -1/+1 symmetrically."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int8)
    if name in EXTRA_MODULES:
        est = model_factory(name, variant, seed)
        if name == "LIGHTGBM":
            # Use the same column names LightGBM gives an unnamed array.
            columns = [f"Column_{i}" for i in range(X.shape[1])]
            X = pd.DataFrame(X, columns=columns)
        est.fit(X, (y == 1).astype("int8"))
        return est, True
    est = model_factory(name, variant, seed)
    est.fit(X, y)
    return est, False


def _prediction_input(est, X):
    """Match LightGBM's fitted column names without changing feature values."""
    X = np.asarray(X, dtype=np.float64)
    if type(est).__module__.startswith("lightgbm."):
        return pd.DataFrame(X, columns=est.feature_name_)
    return X


def predict_xy(est, shifted, X):
    p = np.asarray(est.predict(_prediction_input(est, X))).reshape(-1)
    if shifted:
        p = np.where(p == 1, 1, -1)
    return p.astype("int8")


def _signed_centroid_distance(est, X):
    """Return the distance contrast favoring class +1."""
    if isinstance(est, Pipeline):
        head = est[-1]
        data = est[:-1].transform(X)
    else:
        head = est
        data = X
    if not isinstance(head, NearestCentroid):
        raise TypeError("Expected NearestCentroid estimator")
    centers = np.asarray(head.centroids_, dtype=float)
    classes = np.asarray(head.classes_)
    if centers.shape[0] != 2 or tuple(classes.tolist()) != (-1, 1):
        raise ValueError("Expected centroids for classes -1 and +1.")
    data = np.asarray(data, float)
    if head.metric == "manhattan":
        distances = np.abs(data[:, None, :] - centers[None, :, :]).sum(axis=-1)
    elif head.metric == "euclidean":
        distances = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    else:
        raise ValueError("Unsupported centroid metric: " + str(head.metric))
    # Positive margins favor class +1.
    margin = distances[:, 0] - distances[:, 1]
    if not np.isfinite(margin).all():
        raise ValueError("Nonfinite centroid score")
    return margin


def score_xy(est, shifted, X):
    X = _prediction_input(est, X)
    head = est[-1] if hasattr(est, "steps") else est
    if isinstance(head, NearestCentroid):
        return _signed_centroid_distance(est, X)
    if hasattr(est, "decision_function"):
        d = np.asarray(est.decision_function(X))
        if d.ndim == 2:
            d = d[:, -1]
        return d.astype(float).reshape(-1)
    if hasattr(est, "predict_proba"):
        p = np.asarray(est.predict_proba(X))
        return p[:, -1].astype(float).reshape(-1)
    # Some estimators do not expose continuous scores.
    return np.full(len(X), np.nan, dtype=float)


def output_metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[-1, 1]).ravel()
    auc = (
        float(roc_auc_score((np.asarray(y_true) == 1).astype(int), y_score))
        if np.isfinite(y_score).all()
        else np.nan
    )
    return dict(
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        roc_auc=auc,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )
