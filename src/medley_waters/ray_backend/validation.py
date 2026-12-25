"""Validation schemes and out-of-fold predictions (SPEC V-1 .. V-4, V-7)."""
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


def times_from(X, times: Optional[Any]) -> Optional[np.ndarray]:
    """times may be a column name of X (it stays a feature) or an array, one per row. Returns
    numbers that order the rows (SPEC V-7)."""
    if times is None:
        return None
    from ..data.timeorder import as_time

    name = "times"
    if isinstance(times, str):
        if not isinstance(X, pd.DataFrame) or times not in X.columns:
            raise ValueError(f"Time column {times!r} is not in the data")
        name, times = f"time column {times!r}", X[times]
    elif len(times) != _len(X):
        raise ValueError("times must have one value per row")
    try:
        t = as_time(times)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None
    bad = int(np.isnan(t).sum())
    if bad:
        raise ValueError(f"{name}: {bad:,} of {len(t):,} rows have no readable date. Fill or remove those rows first")
    return t


def _time_cuts(ordered: np.ndarray, at: list[float], advice: str) -> list[int]:
    """Positions near the shares ``at`` where the sorted times change, so that rows of the
    same moment stay together."""
    changes = np.flatnonzero(np.diff(ordered) > 0) + 1
    cuts = [int(changes[np.abs(changes - share * len(ordered)).argmin()]) for share in at] if len(changes) else []
    if len(set(cuts)) < len(at):
        raise ValueError(f"The time column has only {len(changes) + 1} different value(s), or too many rows share "
                         f"one; {advice}")
    return cuts


def _check_classes(paradigm: Paradigm, y, splits, advice: str) -> None:
    enc = TargetEncoder().fit(y, paradigm.value)
    if enc.task_ not in ("binary", "multiclass"):
        return
    codes = enc.transform(y)
    for i, (tr, va) in enumerate(splits, 1):
        for part, rows in (("trains", tr), ("is tested", va)):
            if np.unique(codes[rows]).size < 2:
                raise ValueError(f"Ordered by time, part {i} {part} on rows of one class only; {advice}")


def make_time_splits(paradigm: Paradigm, y, times: np.ndarray, n_folds: int):
    """Expanding window (SPEC V-7): the rows are cut into n_folds + 1 blocks by time; fold i
    trains on blocks 0..i and is tested on block i + 1. No model sees the future, and the
    first block is never tested."""
    order = np.argsort(times, kind="stable")
    advice = f"use fewer than {n_folds} folds (cv)" if n_folds > 2 else "use a holdout (cv=0) or a random split"
    cuts = _time_cuts(times[order], [(i + 1) / (n_folds + 1) for i in range(n_folds)], advice)
    ends = cuts[1:] + [len(order)]
    splits = [(np.sort(order[:a]), np.sort(order[a:b])) for a, b in zip(cuts, ends)]
    _check_classes(paradigm, y, splits, advice)
    return splits


def latest_scores(paradigm: Paradigm, y, times: np.ndarray, n_folds: int, oof: np.ndarray, extra=()) -> dict[str, float]:
    """Scores on the last test only. Its model trained on nearly all rows and its test rows are
    the newest, so it resembles real use more than the earlier tests do."""
    _, rows = make_time_splits(paradigm, y, times, n_folds)[-1]
    return scores_from_oof(TargetEncoder().fit(y, paradigm.value), take(y, rows), oof[rows], extra)


def time_holdout(paradigm: Paradigm, y, times: np.ndarray, size: float):
    """(train_idx, valid_idx): the latest ``size`` share of the rows is the validation part."""
    order = np.argsort(times, kind="stable")
    advice = "use another validation_size or a random split"
    cut = _time_cuts(times[order], [1 - size], advice)[0]
    split = (np.sort(order[:cut]), np.sort(order[cut:]))
    _check_classes(paradigm, y, [split], advice)
    return split


def predicted_rows(oof: np.ndarray) -> np.ndarray:
    """Rows that have an out-of-fold prediction. Ordered by time the first block has none (V-7)."""
    return np.flatnonzero(~np.isnan(oof).any(axis=1))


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


def scores_from_oof(encoder: TargetEncoder, y, oof: np.ndarray, extra=()) -> dict[str, float]:
    """The same metrics as ``evaluate`` (SPEC C-4), computed from stacked predictions. Rows
    without a prediction (V-7) do not count."""
    rows = predicted_rows(oof)
    if len(rows) < len(oof):
        y, oof = take(y, rows), oof[rows]
    Y = encoder.transform(y)
    task = encoder.task_
    if task == "regression":
        from .metrics import regression_scores

        return regression_scores(Y, oof[:, 0], extra)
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
    if len(encoder.classes_) == 2:
        out["f1"] = float(skm.f1_score(Y, pred))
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
