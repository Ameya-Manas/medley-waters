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
}
DEFAULT_METRIC = {Paradigm.REGRESSION: "rmse", Paradigm.CLASSIFICATION: "f1_macro"}


def evaluate(paradigm: Paradigm, est: Estimator, X, y) -> dict[str, float]:
    y = np.asarray(y).ravel()
    pred = est.predict(X)
    if paradigm == Paradigm.REGRESSION:
        return {
            "r2": float(skm.r2_score(y, pred)),
            "rmse": float(np.sqrt(skm.mean_squared_error(y, pred))),
            "mae": float(skm.mean_absolute_error(y, pred)),
        }
    if paradigm == Paradigm.CLASSIFICATION:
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
