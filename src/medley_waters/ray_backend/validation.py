"""Validation schemes and out-of-fold predictions (SPEC V-1 .. V-4)."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn import metrics as skm
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from ..core import Paradigm
from ..core.targets import TargetEncoder

AUTO_CV_MAX_ROWS = 50_000
DEFAULT_FOLDS = 5


def resolve_cv(cv: Any, n_rows: int) -> int:
    """'auto' -> 5 folds up to 50k rows, else a holdout (0). Ints pass through."""
    if cv in (None, "auto"):
        return DEFAULT_FOLDS if n_rows <= AUTO_CV_MAX_ROWS else 0
    cv = int(cv)
    if cv == 1 or cv < 0:
        raise ValueError("cv must be 0 (holdout) or at least 2 folds")
    return cv


def make_splits(paradigm: Paradigm, y, n_folds: int, groups=None, random_state: int = 0):
    """List of (train_idx, valid_idx). Stratified for single-label classification,
    grouped when groups are given (rows of one group never straddle folds)."""
    n = len(y)
    idx = np.zeros(n)
    enc = TargetEncoder().fit(y, paradigm.value)
    stratify = enc.task_ in ("binary", "multiclass")
    if stratify:
        counts = pd.Series(enc.transform(y)).value_counts()
        stratify = counts.min() >= n_folds
    y_codes = enc.transform(y) if stratify else None
    if groups is not None:
        groups = np.asarray(groups)
        if stratify:
            splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
            return list(splitter.split(idx, y_codes, groups))
        return list(GroupKFold(n_splits=n_folds).split(idx, groups=groups))
    if stratify:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        return list(splitter.split(idx, y_codes))
    return list(KFold(n_splits=n_folds, shuffle=True, random_state=random_state).split(idx))


def take(obj, rows: np.ndarray):
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return obj.iloc[rows]
    if sp.issparse(obj):
        return obj[rows]
    if isinstance(obj, list):
        return [obj[i] for i in rows]
    return np.asarray(obj)[rows]


def oof_columns(paradigm: Paradigm, encoder: TargetEncoder) -> int:
    if paradigm == Paradigm.REGRESSION:
        return 1
    return len(encoder.classes_)


def fold_predictions(est, X, encoder: TargetEncoder) -> np.ndarray:
    """Model output on X, aligned to the global class order of ``encoder``.

    regression -> (n, 1) predictions; classification -> (n, n_classes) probabilities
    (one per label for multi-label). Classes a fold never saw get probability 0.
    """
    if encoder.task_ == "regression":
        return np.asarray(est.predict(X), dtype="float64").reshape(-1, 1)
    out = np.zeros((_len(X), len(encoder.classes_)))
    if est.supports_proba:
        P = np.asarray(est.predict_proba(X), dtype="float64")
    else:  # hard predictions as one-hot
        codes = est.predict_encoded(X)
        P = codes.astype(float) if encoder.multilabel else np.eye(len(est.classes_))[codes]
    position = {_key(c): i for i, c in enumerate(encoder.classes_)}
    for j, c in enumerate(est.classes_):
        if _key(c) in position:
            out[:, position[_key(c)]] = P[:, j]
    return out


def _key(c):
    return c.item() if hasattr(c, "item") else c


def _len(X) -> int:
    return X.shape[0] if hasattr(X, "shape") else len(X)


def scores_from_oof(encoder: TargetEncoder, y, oof: np.ndarray) -> dict[str, float]:
    """The same metrics as ``evaluate`` (SPEC C-4), computed from stacked predictions."""
    Y = encoder.transform(y)
    task = encoder.task_
    if task == "regression":
        pred = oof[:, 0]
        return {"r2": float(skm.r2_score(Y, pred)),
                "rmse": float(np.sqrt(skm.mean_squared_error(Y, pred))),
                "mae": float(skm.mean_absolute_error(Y, pred))}
    if task == "multilabel":
        P = (oof >= 0.5).astype(int)
        out = {"accuracy": float(skm.accuracy_score(Y, P)),
               "hamming_loss": float(skm.hamming_loss(Y, P)),
               "f1_micro": float(skm.f1_score(Y, P, average="micro", zero_division=0)),
               "f1_macro": float(skm.f1_score(Y, P, average="macro", zero_division=0)),
               "f1_samples": float(skm.f1_score(Y, P, average="samples", zero_division=0))}
        try:
            out["roc_auc"] = float(skm.roc_auc_score(Y, oof, average="macro"))
        except ValueError:
            pass
        return out
    pred = oof.argmax(axis=1)
    out = {"accuracy": float(skm.accuracy_score(Y, pred)),
           "balanced_accuracy": float(skm.balanced_accuracy_score(Y, pred)),
           "f1_macro": float(skm.f1_score(Y, pred, average="macro"))}
    P = np.clip(oof, 1e-15, 1)
    P = P / P.sum(axis=1, keepdims=True)
    labels = list(range(len(encoder.classes_)))
    out["log_loss"] = float(skm.log_loss(Y, P, labels=labels))
    try:
        out["roc_auc"] = float(skm.roc_auc_score(Y, P[:, 1]) if P.shape[1] == 2 else
                               skm.roc_auc_score(Y, P, multi_class="ovr", labels=labels))
    except ValueError:
        pass
    return out


def summarize_folds(fold_scores: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric over folds, plus <metric>_std for the spread (SPEC V-2)."""
    keys = set.intersection(*(set(s) for s in fold_scores))
    out: dict[str, float] = {}
    for k in sorted(keys):
        vals = np.array([s[k] for s in fold_scores], dtype=float)
        out[k] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


def groups_from(X, groups: Optional[Any]) -> Optional[np.ndarray]:
    """groups may be a column name of X (it stays a feature) or an array, one per row."""
    if groups is None:
        return None
    if isinstance(groups, str):
        if not isinstance(X, pd.DataFrame) or groups not in X.columns:
            raise ValueError(f"Group column {groups!r} is not in the data")
        return X[groups].to_numpy()
    groups = np.asarray(groups)
    if len(groups) != _len(X):
        raise ValueError("groups must have one value per row")
    return groups
