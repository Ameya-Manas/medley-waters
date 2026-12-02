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
