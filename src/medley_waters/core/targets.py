"""Target handling: detect the task from the labels and encode them (SPEC C-1, C-3, D-4).

    regression   numeric values
    binary       one label per row, 2 distinct values
    multiclass   one label per row, 3+ distinct values
    multilabel   several labels per row, given either as
                   - label sets:  [["sports", "news"], [], ["tech"]]
                   - indicators:  a 0/1 matrix or DataFrame, one column per label
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

TASKS = ("regression", "binary", "multiclass", "multilabel")


def _is_label_set(v: Any) -> bool:
    return isinstance(v, (list, tuple, set, frozenset, np.ndarray)) or (
        isinstance(v, Iterable) and not isinstance(v, (str, bytes, dict))
    )


def label_format(y: Any) -> str:
    """'sets', 'indicator' or 'single'."""
    if isinstance(y, pd.DataFrame):
        return "indicator" if y.shape[1] > 1 else "single"
    if isinstance(y, np.ndarray) and y.ndim == 2:
        return "indicator" if y.shape[1] > 1 else "single"
    seq = y.tolist() if isinstance(y, (pd.Series, np.ndarray)) else y
    if isinstance(seq, (list, tuple)) and len(seq) and all(_is_label_set(v) for v in seq[:100]):
        # a list of equal-length 0/1 rows is an indicator matrix, not label sets
        arr = np.asarray(seq, dtype=object) if len({len(v) for v in seq[:100]}) == 1 else None
        if arr is not None and arr.ndim == 2 and set(np.unique(arr.astype(str))) <= {"0", "1", "True", "False"}:
            return "indicator"
        return "sets"
    return "single"


def is_multilabel(y: Any) -> bool:
    return label_format(y) != "single"


class TargetEncoder:
    """Fits on training labels; maps labels <-> what the model trains on."""

    def fit(self, y: Any, paradigm: str) -> "TargetEncoder":
        self.format_ = label_format(y)
        if paradigm != "classification":
            if self.format_ != "single":
                raise ValueError("Multi-output regression is not supported yet")
            self.task_, self.classes_ = "regression", None
            return self
        if self.format_ == "indicator":
            self.classes_ = (np.asarray([str(c) for c in y.columns]) if isinstance(y, pd.DataFrame)
                             else np.arange(np.asarray(y).shape[1]))
            self.task_ = "multilabel"
        elif self.format_ == "sets":
            seq = y.tolist() if isinstance(y, (pd.Series, np.ndarray)) else y
            self.classes_ = np.asarray(sorted({lab for row in seq for lab in row}, key=str), dtype=object)
            if len(self.classes_) == 0:
                raise ValueError("Multi-label targets contain no labels")
            self.task_ = "multilabel"
        else:
            self.classes_ = np.unique(np.asarray(y).ravel())
            self.task_ = "binary" if len(self.classes_) <= 2 else "multiclass"
        return self

    @property
    def multilabel(self) -> bool:
        return self.task_ == "multilabel"

    def transform(self, y: Any) -> np.ndarray:
        """Labels -> int codes (single) or a 0/1 indicator matrix (multi-label)."""
        if self.task_ == "regression":
            return np.asarray(y, dtype="float64").ravel()
        if self.format_ == "indicator":
            Y = np.asarray(y.values if isinstance(y, pd.DataFrame) else y, dtype=object)
            return np.where((Y == 1) | (Y == True) | (Y == "1") | (Y == "True"), 1, 0)  # noqa: E712
        if self.format_ == "sets":
            seq = y.tolist() if isinstance(y, (pd.Series, np.ndarray)) else y
            index = {c: i for i, c in enumerate(self.classes_)}
            Y = np.zeros((len(seq), len(self.classes_)), dtype=int)
            for r, row in enumerate(seq):
                for lab in row:
                    if lab in index:  # labels unseen in training are ignored
                        Y[r, index[lab]] = 1
            return Y
        y = np.asarray(y).ravel()
        codes = np.searchsorted(self.classes_, y)
        codes = np.clip(codes, 0, len(self.classes_) - 1)
        if not np.all(self.classes_[codes] == y):
            unseen = sorted(set(y[self.classes_[codes] != y].tolist()), key=str)[:5]
            raise ValueError(f"Labels not seen in training: {unseen}")
        return codes

    def inverse(self, codes: np.ndarray) -> np.ndarray:
        """Model output -> labels in the format the user trained with."""
        if self.task_ == "regression":
            return np.asarray(codes).ravel()
        if self.multilabel:
            Y = (np.asarray(codes) > 0.5).astype(int) if np.asarray(codes).dtype.kind == "f" else np.asarray(codes, dtype=int)
            if self.format_ == "indicator":
                return Y
            out = np.empty(len(Y), dtype=object)
            for i, row in enumerate(Y):
                out[i] = [self.classes_[j] for j in np.flatnonzero(row)]
            return out
        codes = np.asarray(codes).ravel()
        if codes.dtype.kind == "f":
            codes = codes.astype(int)
        return self.classes_[codes]


def infer_task(y: Any) -> str:
    """'regression' or 'classification', guessed from the labels (SPEC L-3)."""
    if is_multilabel(y):
        return "classification"
    s = pd.Series(np.asarray(y).ravel() if not isinstance(y, pd.Series) else y).dropna()
    if s.empty:
        raise ValueError("The target column is empty")
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return "classification"
    values = s.astype("float64")
    integer_valued = bool(np.all(np.mod(values, 1) == 0))
    if integer_valued and values.nunique() <= 20:
        return "classification"
    return "regression"


# ---- regression target shape (SPEC G) -----------------------------------------
ZERO_HEAVY_SHARE = 0.25  # G-1: at least this share of exact zeros (and no negatives)
HEAVY_TAIL_SHARE = 0.35  # G-1: top 1% of rows hold at least this share of the spread
RIGHT_SKEW = 1.0  # Y-4: skewness at or above this, all values >= 0, mostly non-zero
MIN_ROWS_FOR_SHAPE = 100


def tail_share(values: np.ndarray, top: float = 0.01) -> float:
    """Share of the total squared deviation from the mean held by the top ``top`` rows.

    About 0.09 for normal data, 0.2-0.25 for exponential or gamma, 0.4+ for heavy tails
    (lognormal, Student t with 3 dof, a few gross outliers).
    """
    v = np.asarray(values, dtype="float64")
    d = (v - v.mean()) ** 2
    total = d.sum()
    if len(v) == 0 or total <= 0:
        return 0.0
    k = max(1, int(np.ceil(top * len(v))))
    return float(np.sort(d)[-k:].sum() / total)


def profile_regression_target(y: Any) -> dict[str, Any]:
    """Describe a regression target's shape and the extra losses it calls for (SPEC G-1).

    zero_heavy   no negatives and >= 25% exact zeros (claims, clicks, sales) -> Tweedie
    heavy_tails  the top 1% of rows hold >= 35% of the squared spread -> Huber. On a
                 zero-heavy target this is measured on the non-zero rows only, so the
                 zeros themselves never count as "outliers".
    """
    v = pd.to_numeric(pd.Series(np.asarray(y, dtype=object).ravel()), errors="coerce").dropna()
    v = v.to_numpy(dtype="float64")
    v = v[np.isfinite(v)]
    n = len(v)
    out: dict[str, Any] = {"rows": int(n), "zero_heavy": False, "heavy_tails": False,
                           "right_skewed": False}
    if n == 0:
        return out
    zero_share = float(np.mean(v == 0))
    positive = v[v != 0]
    out.update({
        "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
        "median": float(np.median(v)), "zero_share": round(zero_share, 4),
    })
    if n < MIN_ROWS_FOR_SHAPE:
        out["note"] = f"too few rows (< {MIN_ROWS_FOR_SHAPE}) to judge the shape"
        return out
    out["zero_heavy"] = bool(v.min() >= 0 and zero_share >= ZERO_HEAVY_SHARE and len(positive) >= 10)
    tail_rows = positive if out["zero_heavy"] else v
    share = tail_share(tail_rows) if len(tail_rows) >= MIN_ROWS_FOR_SHAPE else 0.0
    out["tail_share"] = round(share, 4)
    out["tail_share_of"] = "non-zero rows" if out["zero_heavy"] else "all rows"
    out["heavy_tails"] = bool(share >= HEAVY_TAIL_SHARE)
    # SPEC Y-4: positive and right-skewed (prices, incomes, sizes). Errors on such targets
    # are usually judged relative to the value, so a log target and rmsle are suggested.
    skew = float(pd.Series(v).skew())
    out["skew"] = round(skew, 3)
    if v.min() >= 0:
        out["log_skew"] = round(float(pd.Series(np.log1p(v)).skew()), 3)
    out["right_skewed"] = bool(v.min() >= 0 and not out["zero_heavy"] and skew >= RIGHT_SKEW)
    return out


def describe_profile(profile: dict[str, Any]) -> str:
    """One line for people, e.g. for the CLI."""
    parts = []
    if profile.get("zero_heavy"):
        parts.append(f"non-negative with {profile['zero_share']:.0%} zeros")
    if profile.get("heavy_tails"):
        parts.append(f"heavy tails (top 1% of {profile['tail_share_of']} hold "
                     f"{profile['tail_share']:.0%} of the squared spread)")
    if profile.get("right_skewed"):
        parts.append(f"positive and right-skewed (skew {profile['skew']:.2f}, "
                     f"{profile.get('log_skew', 0):.2f} after log)")
    return "; ".join(parts) or "no zero-inflation or heavy tails"
