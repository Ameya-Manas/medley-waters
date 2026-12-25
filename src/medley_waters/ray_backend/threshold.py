"""Decision threshold tuning for classifiers (SPEC K-1 .. K-7).

A classifier outputs probabilities; turning them into labels needs a decision rule.
The default rule (argmax, or 0.5 per label) is rarely the one that maximises the
metric a user cares about, especially with imbalanced classes. This module picks a
better rule from out-of-fold (OOF) predictions, never from data a model trained on:

    binary      one cutoff t on P(second class):     label = 1 if P1 >= t
    multilabel  one cutoff per label:                 label j on if Pj >= t_j
    multiclass  one weight per class:                 label = argmax_k (P_k * w_k)

The tuned rule is kept only if a cross-validated estimate (tune on 4/5 of the OOF
rows, score on the other 1/5, five times) beats the default rule; otherwise the
default stays and the reason is recorded.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from ..core.targets import TargetEncoder

# Metrics that depend on the predicted labels, per task, and their direction.
LABEL_METRICS = {
    "binary": {"accuracy": "max", "balanced_accuracy": "max", "f1_macro": "max", "f1": "max"},
    "multiclass": {"accuracy": "max", "balanced_accuracy": "max", "f1_macro": "max"},
    "multilabel": {"accuracy": "max", "hamming_loss": "min", "f1_micro": "max",
                   "f1_macro": "max", "f1_samples": "max"},
}
FALLBACK_METRIC = "f1_macro"
MAX_CUTOFFS = 200                              # candidate cutoffs per probability column
LOG_WEIGHTS = np.linspace(-2.0, 2.0, 41)      # multiclass weights exp(-2) .. exp(2)
PASSES = 2                                     # coordinate-ascent sweeps (multilabel, multiclass)
HONEST_FOLDS = 5


# ---- metric resolution ------------------------------------------------------------
def resolve_metric(task: str, requested: Any, training_metric: Optional[str]) -> tuple[str, Optional[str]]:
    """Which metric to tune for. Returns (metric, note).

    requested  True / "auto": the training metric when it depends on labels, else f1_macro
               a metric name: that metric (must depend on labels for this task)
    """
    if task not in LABEL_METRICS:
        raise ValueError("Threshold tuning is for classification only (SPEC K-1)")
    options = LABEL_METRICS[task]
    if requested in (True, "auto", None):
        if training_metric in options:
            return training_metric, None
        note = (f"{training_metric} does not depend on the cutoff, so the cutoff maximises "
                f"{FALLBACK_METRIC}" if training_metric else None)
        return FALLBACK_METRIC, note
    if requested not in options:
        raise ValueError(f"Cannot tune the threshold for {requested!r} on a {task} target; "
                         f"options: {sorted(options)}")
    return str(requested), None


# ---- fast label metrics -------------------------------------------------------------
def label_scores(task: str, Y: np.ndarray, pred: np.ndarray, n_classes: int) -> dict[str, float]:
    """The label-based metrics of SPEC C-4, computed with plain NumPy (matches scikit-learn)."""
    if task == "multilabel":
        Y, pred = Y.astype(bool), pred.astype(bool)
        tp = (Y & pred).sum(axis=0).astype(float)
        fp = (~Y & pred).sum(axis=0).astype(float)
        fn = (Y & ~pred).sum(axis=0).astype(float)
        denom = 2 * tp + fp + fn
        per_label = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
        micro_denom = 2 * tp.sum() + fp.sum() + fn.sum()
        row_tp = (Y & pred).sum(axis=1).astype(float)
        row_denom = Y.sum(axis=1) + pred.sum(axis=1)
        per_row = np.divide(2 * row_tp, row_denom, out=np.zeros_like(row_tp), where=row_denom > 0)
        return {"accuracy": float((Y == pred).all(axis=1).mean()),
                "hamming_loss": float((Y != pred).mean()),
                "f1_micro": float(2 * tp.sum() / micro_denom) if micro_denom else 0.0,
                "f1_macro": float(per_label.mean()),
                "f1_samples": float(per_row.mean())}
    k = n_classes
    cm = np.bincount(Y * k + pred, minlength=k * k).reshape(k, k).astype(float)
    tp, true_n, pred_n = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    present = true_n > 0
    recall = np.divide(tp, true_n, out=np.zeros_like(tp), where=present)
    f1_denom = true_n + pred_n
    f1 = np.divide(2 * tp, f1_denom, out=np.zeros_like(tp), where=f1_denom > 0)
    out = {"accuracy": float(tp.sum() / len(Y)),
           "balanced_accuracy": float(recall[present].mean()),
           "f1_macro": float(f1[f1_denom > 0].mean())}
    if k == 2:
        out["f1"] = float(f1[1])
    return out


def _score(task: str, metric: str, Y, pred, n_classes: int) -> float:
    """Score where higher is better."""
    s = label_scores(task, Y, pred, n_classes)[metric]
    return -s if LABEL_METRICS[task][metric] == "min" else s


# ---- decision rules -------------------------------------------------------------------
def default_rule(task: str, n_classes: int) -> dict[str, Any]:
    if task == "binary":
        return {"kind": "binary", "threshold": 0.5}
    if task == "multilabel":
        return {"kind": "multilabel", "thresholds": [0.5] * n_classes}
    return {"kind": "multiclass", "class_weights": [1.0] * n_classes}


def apply_rule(rule: dict[str, Any], P: np.ndarray) -> np.ndarray:
    """Probabilities -> class codes (or a 0/1 matrix for multi-label)."""
    P = np.asarray(P, dtype=float)
    kind = rule["kind"]
    if kind == "binary":
        return (P[:, 1] >= rule["threshold"]).astype(int)
    if kind == "multilabel":
        return (P >= np.asarray(rule["thresholds"])[None, :]).astype(int)
    return (P * np.asarray(rule["class_weights"])[None, :]).argmax(axis=1)


def _cutoffs(p: np.ndarray) -> np.ndarray:
    """Midpoints between distinct probability levels (at most MAX_CUTOFFS), plus 0.5."""
    levels = np.unique(np.quantile(p, np.linspace(0, 1, MAX_CUTOFFS + 1)))
    mids = (levels[:-1] + levels[1:]) / 2 if len(levels) > 1 else levels
    return np.unique(np.clip(np.append(mids, 0.5), 1e-6, 1 - 1e-6))


def _pick(scores: list[float], values: np.ndarray, neutral: float) -> float:
    """Best value; ties go to the one closest to the default (least change)."""
    scores = np.asarray(scores)
    best = np.flatnonzero(scores >= scores.max() - 1e-12)
    return float(values[best[np.argmin(np.abs(values[best] - neutral))]])


def search(task: str, metric: str, Y: np.ndarray, P: np.ndarray) -> dict[str, Any]:
    """The rule that maximises ``metric`` on (Y, P)."""
    k = P.shape[1]
    if task == "binary":
        cands = _cutoffs(P[:, 1])
        scores = [_score(task, metric, Y, (P[:, 1] >= t).astype(int), 2) for t in cands]
        return {"kind": "binary", "threshold": _pick(scores, cands, 0.5)}
    if task == "multilabel":
        t = np.full(k, 0.5)
        pred = (P >= 0.5).astype(int)
        for _ in range(PASSES):
            for j in range(k):
                cands = _cutoffs(P[:, j])
                scores = []
                for c in cands:
                    pred[:, j] = P[:, j] >= c
                    scores.append(_score(task, metric, Y, pred, k))
                t[j] = _pick(scores, cands, 0.5)
                pred[:, j] = P[:, j] >= t[j]
        return {"kind": "multilabel", "thresholds": t.tolist()}
    logw = np.zeros(k)
    logP = np.log(np.clip(P, 1e-15, 1))
    for _ in range(PASSES):
        for j in range(k):
            scores = []
            for c in LOG_WEIGHTS:
                logw[j] = c
                scores.append(_score(task, metric, Y, (logP + logw).argmax(axis=1), k))
            logw[j] = _pick(scores, LOG_WEIGHTS, 0.0)
    w = np.exp(logw - logw.max())  # scale does not change argmax; largest weight = 1
    return {"kind": "multiclass", "class_weights": w.tolist()}


def _honest_predictions(task: str, metric: str, Y: np.ndarray, P: np.ndarray,
                        random_state: int) -> np.ndarray:
    """Each OOF row labelled by a rule tuned on the other rows (K-3)."""
    n = len(Y)
    if task != "multilabel" and np.bincount(Y).min() >= HONEST_FOLDS:
        splits = StratifiedKFold(HONEST_FOLDS, shuffle=True, random_state=random_state).split(P, Y)
    else:
        splits = KFold(HONEST_FOLDS, shuffle=True, random_state=random_state).split(P)
    out = np.zeros(Y.shape if task == "multilabel" else n, dtype=int)
    for tr, va in splits:
        out[va] = apply_rule(search(task, metric, Y[tr], P[tr]), P[va])
    return out


def tune(encoder: TargetEncoder, y, oof: np.ndarray, metric: str, *,
         note: Optional[str] = None, random_state: int = 0) -> dict[str, Any]:
    """Tune a decision rule on OOF probabilities (SPEC K-2 .. K-4).

    Returns the rule plus how it was chosen; ``applied`` says whether predictions use it.
    """
    from .validation import predicted_rows, take

    rows = predicted_rows(oof)
    if len(rows) < len(oof):  # split by time (SPEC V-7): the first block was never predicted
        y, oof = take(y, rows), oof[rows]
    task, Y = encoder.task_, encoder.transform(y)
    k = oof.shape[1]
    default = default_rule(task, k)
    before = label_scores(task, Y, apply_rule(default, oof), k)
    honest = label_scores(task, Y, _honest_predictions(task, metric, Y, oof, random_state), k)
    rule = search(task, metric, Y, oof)
    in_sample = label_scores(task, Y, apply_rule(rule, oof), k)
    sign = 1 if LABEL_METRICS[task][metric] == "max" else -1
    applied = sign * (honest[metric] - before[metric]) > 1e-12
    out: dict[str, Any] = {
        **(rule if applied else default),
        "metric": metric, "applied": bool(applied),
        "score_default": before[metric],
        "score_tuned": honest[metric],
        "score_tuned_in_sample": in_sample[metric],
        "scores_tuned": honest,
        "estimated_on": "out-of-fold predictions, cross-validated",
    }
    if not applied:
        out["note"] = ("kept the default rule: the tuned rule did not beat it on held-out "
                       "out-of-fold rows")
        out["rejected_rule"] = rule
    if note:
        out["metric_note"] = note
    return out


def tune_model(model, y, metric: str, *, note: Optional[str] = None,
               random_state: int = 0) -> dict[str, Any]:
    """Tune and attach the rule to a TrainedModel (sets ``model.decision``)."""
    if model.oof is None:
        model.decision = {"applied": False, "metric": metric,
                          "note": "threshold tuning needs out-of-fold predictions: train with "
                                  "cross-validation (cv=5 / --cv 5); the default rule is used"}
        return model.decision
    encoder = TargetEncoder().fit(y, "classification")
    model.decision = tune(encoder, y, model.oof, metric, note=note, random_state=random_state)
    return model.decision


def describe(decision: dict[str, Any], classes) -> str:
    """One line for the CLI."""
    if not decision.get("applied"):
        return decision.get("note", "default rule kept")
    classes = list(classes) if classes is not None else []
    kind = decision["kind"]
    if kind == "binary":
        positive = classes[1] if len(classes) > 1 else "class 1"
        return f"predict {positive} when P({positive}) >= {decision['threshold']:.3f}"
    if kind == "multilabel":
        return "cutoffs " + ", ".join(f"{c}: {t:.3f}" for c, t in zip(classes, decision["thresholds"]))
    return "class weights " + ", ".join(f"{c}: {w:.3f}" for c, w in zip(classes, decision["class_weights"]))
