"""Limits on extreme values for models that extrapolate (SPEC D-3b, D-3c).

A linear or neural model multiplies its inputs, so one wrong value in a new row (a height
of 1.13 instead of 0.113) can give a prediction far outside anything seen in training. Tree
models are immune: a value beyond the last split falls into the last leaf.

Both limits leave room beyond the training data, so a model can still follow a trend.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin

TAIL = 0.01  # the middle 98% of the training values is the "usual range"
TARGET_ROOM = 0.5  # predictions may pass the training target by half its range


def wide_limits(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest accepted value per column: the usual range (1st to 99th
    percentile), extended on both sides by its own width. A column whose usual range is a
    single value (nearly always 0, for example) is limited to its training minimum and
    maximum, since the width says nothing there."""
    X = np.asarray(X, dtype="float64")
    low, high = np.quantile(X, [TAIL, 1 - TAIL], axis=0)
    width = high - low
    flat = width <= 0
    return (np.where(flat, X.min(axis=0), low - width),
            np.where(flat, X.max(axis=0), high + width))


class LimitExtremes(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Moves values outside ``wide_limits`` of the training data to the nearest limit, in
    the training rows too. Expects no missing values."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype="float64")
        self.n_features_in_ = X.shape[1]
        self.low_, self.high_ = wide_limits(X)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype="float64"), self.low_, self.high_)


def target_limits(y) -> Optional[tuple[float, float]]:
    """The range a regression prediction may take: the training target's range, extended
    on both sides by half of it."""
    y = np.asarray(y, dtype="float64").ravel()
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return None
    room = TARGET_ROOM * (y.max() - y.min())
    return float(y.min() - room), float(y.max() + room)
