"""Evaluation metrics per paradigm, and which one Ray Tune optimises by default."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as skm

from ..core import Estimator, Paradigm

# metric name -> mode ("max" or "min")
METRIC_MODES = {
    "r2": "max", "rmse": "min", "mae": "min",
    "accuracy": "max", "balanced_accuracy": "max", "f1_macro": "max",
    "log_loss": "min", "roc_auc": "max",
    # multi-label (SPEC C-4)
    "f1_micro": "max", "f1_samples": "max", "hamming_loss": "min",
}
DEFAULT_METRIC = {Paradigm.REGRESSION: "rmse", Paradigm.CLASSIFICATION: "f1_macro"}


def evaluate(paradigm: Paradigm, est: Estimator, X, y) -> dict[str, float]:
    if paradigm == Paradigm.REGRESSION or getattr(est, "task", None) != "multilabel":
        y = np.asarray(y).ravel()
    if paradigm == Paradigm.REGRESSION:
        pred = est.predict(X)
        return {
            "r2": float(skm.r2_score(y, pred)),
            "rmse": float(np.sqrt(skm.mean_squared_error(y, pred))),
            "mae": float(skm.mean_absolute_error(y, pred)),
        }
    if paradigm == Paradigm.CLASSIFICATION and getattr(est, "task", None) == "multilabel":
        return _multilabel(est, X, y)
    if paradigm == Paradigm.CLASSIFICATION:
        pred = est.predict(X)
        out = {
            "accuracy": float(skm.accuracy_score(y, pred)),
            "balanced_accuracy": float(skm.balanced_accuracy_score(y, pred)),
            "f1_macro": float(skm.f1_score(y, pred, average="macro")),
        }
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
