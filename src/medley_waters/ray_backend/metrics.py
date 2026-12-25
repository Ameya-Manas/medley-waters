"""Evaluation metrics per paradigm, and which one Ray Tune optimises by default."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as skm

from ..core import Estimator, Paradigm

# metric name -> mode ("max" or "min")
METRIC_MODES = {
    "r2": "max", "rmse": "min", "mae": "min",
    "tweedie_deviance": "min",  # SPEC G-4, non-negative targets only
    "rmsle": "min",  # SPEC Y-3, RMSE of log(1 + y): relative errors; non-negative targets only
    "accuracy": "max", "balanced_accuracy": "max", "f1_macro": "max",
    "f1": "max",  # binary only: F1 of the second class (e.g. 1 / True / yes), SPEC C-4
    "log_loss": "min", "roc_auc": "max",
    # multi-label (SPEC C-4)
    "f1_micro": "max", "f1_samples": "max", "hamming_loss": "min",
}
REGRESSION_METRICS = ("r2", "rmse", "mae", "tweedie_deviance", "rmsle")
DEFAULT_METRIC = {Paradigm.REGRESSION: "rmse", Paradigm.CLASSIFICATION: "f1_macro"}

# Extra regression metrics, computed only when asked for (SPEC G-4)
EXTRA_REGRESSION_METRICS = ("tweedie_deviance", "rmsle")
# Metrics that need a target with no negative values
NON_NEGATIVE_METRICS = ("tweedie_deviance", "rmsle")
TWEEDIE_POWER = 1.5  # the metric's fixed power, so every model is scored on one scale
TWEEDIE_FLOOR = 0.01  # predictions below 1% of the mean target are raised to it


def tweedie_deviance(y, pred) -> float:
    """Mean Tweedie deviance (power 1.5) of non-negative targets (SPEC G-4).

    Like squared error, it is lowest when the prediction is the true mean; unlike it, it
    scales errors by the size of the value, and it punishes predicting near 0 for a row
    that turns out positive. Predictions below 1% of the mean target are raised to that
    floor (a squared-error model can predict below 0).
    """
    y = np.asarray(y, dtype="float64").ravel()
    if np.any(y < 0):
        raise ValueError("tweedie_deviance needs a non-negative target")
    floor = max(TWEEDIE_FLOOR * float(y.mean()), 1e-9)
    pred = np.maximum(np.asarray(pred, dtype="float64").ravel(), floor)
    return float(skm.mean_tweedie_deviance(y, pred, power=TWEEDIE_POWER))


def rmsle(y, pred) -> float:
    """Root mean squared error of log(1 + y) (SPEC Y-3): an error of 10% costs the same on
    a cheap row as on an expensive one. Predictions below 0 count as 0."""
    y = np.asarray(y, dtype="float64").ravel()
    if np.any(y < 0):
        raise ValueError("rmsle needs a non-negative target")
    pred = np.maximum(np.asarray(pred, dtype="float64").ravel(), 0)
    return float(np.sqrt(np.mean((np.log1p(pred) - np.log1p(y)) ** 2)))


def regression_scores(y, pred, extra=()) -> dict[str, float]:
    y = np.asarray(y, dtype="float64").ravel()
    out = {
        "r2": float(skm.r2_score(y, pred)),
        "rmse": float(np.sqrt(skm.mean_squared_error(y, pred))),
        "mae": float(skm.mean_absolute_error(y, pred)),
    }
    if "tweedie_deviance" in extra:
        out["tweedie_deviance"] = tweedie_deviance(y, pred)
    if "rmsle" in extra:
        out["rmsle"] = rmsle(y, pred)
    return out


def extra_metrics(paradigm: Paradigm, profile=None, metric=None) -> tuple[str, ...]:
    """Which extra metrics to report: the selection metric if it is one, Tweedie deviance
    for zero-heavy targets and rmsle for positive right-skewed ones. Empty for every other
    dataset (SPEC G-4, Y-4)."""
    if paradigm != Paradigm.REGRESSION:
        return ()
    wanted = {metric} | ({"tweedie_deviance"} if profile and profile.get("zero_heavy") else set())
    if profile and profile.get("right_skewed"):
        wanted.add("rmsle")
    return tuple(m for m in EXTRA_REGRESSION_METRICS if m in wanted)


def evaluate(paradigm: Paradigm, est: Estimator, X, y, extra=()) -> dict[str, float]:
    if paradigm == Paradigm.REGRESSION or getattr(est, "task", None) != "multilabel":
        y = np.asarray(y).ravel()
    if paradigm == Paradigm.REGRESSION:
        return regression_scores(y, est.predict(X), extra)
    if paradigm == Paradigm.CLASSIFICATION and getattr(est, "task", None) == "multilabel":
        return _multilabel(est, X, y)
    if paradigm == Paradigm.CLASSIFICATION:
        pred = est.predict(X)
        out = {
            "accuracy": float(skm.accuracy_score(y, pred)),
            "balanced_accuracy": float(skm.balanced_accuracy_score(y, pred)),
            "f1_macro": float(skm.f1_score(y, pred, average="macro")),
        }
        labels = getattr(est, "classes_", None)
        if labels is not None and len(labels) == 2:  # binary: F1 of the second class
            pos = labels[1]
            out["f1"] = float(skm.f1_score(np.asarray(y) == pos, np.asarray(pred) == pos))
        if est.supports_proba:
            proba = est.predict_proba(X)
            labels = getattr(est, "classes_", None)
            out["log_loss"] = float(skm.log_loss(y, proba, labels=labels))
            try:
                if proba.shape[1] == 2:
                    out["roc_auc"] = float(skm.roc_auc_score(y, proba[:, 1]))
                else:
                    out["roc_auc"] = float(skm.roc_auc_score(y, proba, multi_class="ovr", labels=labels))
            except ValueError:
                pass  # a class missing from the validation split
        return out
    raise NotImplementedError(f"No metrics for {paradigm.value} yet")


def _multilabel(est: Estimator, X, y) -> dict[str, float]:
    """Accuracy here is subset accuracy: every label of a row must be right."""
    Y = est.target_.transform(y)
    P = est.predict_encoded(X)
    out = {
        "accuracy": float(skm.accuracy_score(Y, P)),
        "hamming_loss": float(skm.hamming_loss(Y, P)),
        "f1_micro": float(skm.f1_score(Y, P, average="micro", zero_division=0)),
        "f1_macro": float(skm.f1_score(Y, P, average="macro", zero_division=0)),
        "f1_samples": float(skm.f1_score(Y, P, average="samples", zero_division=0)),
    }
    if est.supports_proba:
        try:
            out["roc_auc"] = float(skm.roc_auc_score(Y, est.predict_proba(X), average="macro"))
        except ValueError:
            pass  # a label with only one value in the validation split
    return out
