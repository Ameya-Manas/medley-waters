"""Ensembling the best models (SPEC E-1 .. E-5).

Every candidate is trained with the same CV folds, so their out-of-fold (OOF)
predictions line up row by row. Three combiners are scored on those OOF
predictions, never on training data:

    average   plain mean of the members' probabilities / predictions
    weighted  greedy forward selection with replacement (Caruana et al., 2004)
    stack     a simple meta-model (logistic / non-negative linear regression) on the
              members' OOF outputs, itself scored with an inner cross-validation

The best combiner is kept only if it beats the best single model.
"""
from __future__ import annotations

from typing import Any, Optional

import cloudpickle
import numpy as np
import ray
from sklearn.model_selection import cross_val_predict

from ..core import REGISTRY, Estimator, Paradigm
from ..core.targets import TargetEncoder
from .metrics import METRIC_MODES
from .model import TrainedModel
from .validation import fold_predictions, predicted_rows, scores_from_oof, take

GREEDY_ROUNDS = 25


def _better(a: float, b: float, metric: str) -> bool:
    return a > b if METRIC_MODES[metric] == "max" else a < b


def _stack_features(oofs: list[np.ndarray], task: str) -> np.ndarray:
    # drop the redundant last column of binary probabilities
    cols = [o[:, 1:] if task == "binary" else o for o in oofs]
    return np.hstack(cols)


def _meta_model(task: str):
    if task == "regression":
        from sklearn.linear_model import LinearRegression

        return LinearRegression(positive=True)
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=1.0, max_iter=2000)


def _combine(method: str, preds: list[np.ndarray], weights: np.ndarray, meta, task: str) -> np.ndarray:
    if method in ("average", "weighted"):
        return np.tensordot(weights, np.stack(preds), axes=1)
    Z = _stack_features(preds, task)
    if task == "regression":
        return meta.predict(Z).reshape(-1, 1)
    return meta.predict_proba(Z)


def choose_combiner(encoder: TargetEncoder, y, oofs: list[np.ndarray], metric: str,
                    random_state: int = 0, extra=()) -> dict[str, Any]:
    """Score average / weighted / stack on OOF predictions; return the best."""
    task = encoder.task_
    k = len(oofs)
    n, known = len(oofs[0]), predicted_rows(np.hstack(oofs))
    if len(known) < n:  # split by time (SPEC V-7): the first block was never predicted
        y, oofs = take(y, known), [o[known] for o in oofs]
    candidates: list[dict[str, Any]] = []

    w = np.full(k, 1 / k)
    avg = _combine("average", oofs, w, None, task)
    candidates.append({"method": "average", "weights": w, "meta": None, "oof": avg,
                       "scores": scores_from_oof(encoder, y, avg, extra)})

    # Greedy forward selection with replacement.
    counts = np.zeros(k)
    best_score: Optional[float] = None
    for _ in range(GREEDY_ROUNDS):
        round_best = None
        for i in range(k):
            trial = counts.copy()
            trial[i] += 1
            s = scores_from_oof(encoder, y, _combine("weighted", oofs, trial / trial.sum(), None, task),
                                extra)[metric]
            if round_best is None or _better(s, round_best[0], metric):
                round_best = (s, i)
        if best_score is not None and not _better(round_best[0], best_score, metric):
            break
        best_score = round_best[0]
        counts[round_best[1]] += 1
    w = counts / counts.sum()
    mix = _combine("weighted", oofs, w, None, task)
    candidates.append({"method": "weighted", "weights": w, "meta": None, "oof": mix,
                       "scores": scores_from_oof(encoder, y, mix, extra)})

    Y = encoder.transform(y) if task != "multilabel" else None
    if task == "regression" or (Y is not None and np.unique(Y).size == len(encoder.classes_)):
        Z = _stack_features(oofs, task)
        meta = _meta_model(task)
        method = "predict" if task == "regression" else "predict_proba"
        inner = cross_val_predict(meta, Z, Y, cv=5, method=method)
        inner = inner.reshape(-1, 1) if task == "regression" else inner
        meta.fit(Z, Y)
        candidates.append({"method": "stack", "weights": None, "meta": meta, "oof": inner,
                           "scores": scores_from_oof(encoder, y, inner, extra)})

    best = candidates[0]
    for c in candidates[1:]:
        if _better(c["scores"][metric], best["scores"][metric], metric):
            best = c
    if len(known) < n:
        full = np.full((n, best["oof"].shape[1]), np.nan)
        full[known] = best["oof"]
        best["oof"] = full
    best["all_scores"] = {c["method"]: c["scores"][metric] for c in candidates}
    return best


class EnsembleEstimator(Estimator):
    """Several fitted estimators behind the standard Estimator interface."""

    def __init__(self, members: list[Estimator], names: list[str], method: str,
                 weights: Optional[np.ndarray], meta, encoder: TargetEncoder) -> None:
        super().__init__()
        self.members, self.names, self.method = members, names, method
        self.weights, self.meta, self.encoder = weights, meta, encoder
        first = members[0]
        self.paradigm = getattr(first, "paradigm", None)
        self.feature_names_ = first.feature_names_
        self.schema_ = first.schema_
        self.target_ = getattr(first, "target_", None) or encoder
        self.device_used_ = "gpu" if any(m.device_used_ == "gpu" for m in members) else "cpu"

    @property
    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"method": self.method, "members": self.names}
        if self.weights is not None:
            out["weights"] = [round(float(w), 4) for w in self.weights]
        return out

    @property
    def task(self) -> str:
        return self.encoder.task_

    @property
    def classes_(self):
        return self.encoder.classes_

    @property
    def supports_proba(self) -> bool:
        return self.task != "regression"

    def fit(self, X, y=None):
        raise NotImplementedError("Ensembles are built by medley_waters.auto_train(..., ensemble=True)")

    def _raw(self, X) -> np.ndarray:
        preds = [fold_predictions(m, X, self.encoder) for m in self.members]
        return _combine(self.method, preds, self.weights, self.meta, self.task)

    def predict_proba(self, X) -> np.ndarray:
        if self.task == "regression":
            return super().predict_proba(X)
        return self._raw(X)

    def predict_encoded(self, X) -> np.ndarray:
        raw = self._raw(X)
        if self.task == "regression":
            return raw[:, 0]
        if self.task == "multilabel":
            return (raw >= 0.5).astype(int)
        return raw.argmax(axis=1)

    def predict(self, X) -> np.ndarray:
        return self.encoder.inverse(self.predict_encoded(X))


class FoldBagEstimator(EnsembleEstimator):
    """The k models cross-validation trained, one per fold, averaged (SPEC V-6).

    Each saw (k-1)/k of the rows, and together they saw every row k-1 times. Averaging
    them smooths their individual errors, like a small bagging ensemble, at k times the
    prediction cost of one model. No refit on all rows is needed.
    """

    def __init__(self, members: list[Estimator], algorithm: str, encoder: TargetEncoder) -> None:
        k = len(members)
        super().__init__(members, [algorithm] * k, "average", np.full(k, 1 / k), None, encoder)
        self.algorithm = algorithm
        self.target_ = encoder  # a fold may not have seen every class

    @property
    def summary(self) -> None:  # a single algorithm, not an ensemble (info()["validation"])
        return None

    @property
    def folds(self) -> int:
        return len(self.members)

    @property
    def target_transform(self):
        return getattr(self.members[0], "target_transform", None)

    @property
    def builder_(self):
        return getattr(self.members[0], "builder_", None)

    @property
    def text_features(self):
        return getattr(self.members[0], "text_features", "tfidf")

    @property
    def embedding_model(self):
        return getattr(self.members[0], "embedding_model", None)

    @property
    def device_note_(self):
        return getattr(self.members[0], "device_note_", None)


@ray.remote
def _refit_member(spec, params: dict, build_opts: dict, X, y) -> bytes:
    from .train import build_estimator

    return cloudpickle.dumps(build_estimator(spec, params, build_opts).fit(X, y))


def build_ensemble(paradigm: Paradigm, candidates: list[TrainedModel], X, y, *, metric: str,
                   build_opts: dict, random_state: int = 0, extra=(),
                   refit_members: bool = True) -> Optional[tuple[TrainedModel, dict]]:
    """Combine candidates that carry OOF predictions; refit members on all data in parallel.
    With ``refit_members=False`` the candidates' own estimators are used as they are (their
    fold-model averages, SPEC V-6).

    Returns (ensemble model, choice details), or None when fewer than two candidates
    have OOF predictions.
    """
    usable = [m for m in candidates if m.oof is not None]
    if len(usable) < 2:
        return None
    encoder = TargetEncoder().fit(y, paradigm.value)
    choice = choose_combiner(encoder, y, [m.oof for m in usable], metric, random_state, extra)

    keep = list(range(len(usable)))
    if choice["method"] == "weighted":  # drop members the greedy search never picked
        keep = [i for i, w in enumerate(choice["weights"]) if w > 0]
    members = [usable[i] for i in keep]
    weights = choice["weights"][keep] if choice["weights"] is not None else None
    if weights is not None:
        weights = weights / weights.sum()
    if len(members) == 1:  # the search settled on one model: no ensemble needed
        return None

    from .train import refit_resources

    if refit_members:
        specs = [REGISTRY.get(paradigm, m.algorithm) for m in members]
        refs = [_refit_member.options(**refit_resources(spec, build_opts)).remote(
                    spec, m.params, build_opts, X, y) for spec, m in zip(specs, members)]
        fitted = [cloudpickle.loads(b) for b in ray.get(refs)]
    else:
        fitted = [m.estimator for m in members]
    est = EnsembleEstimator(fitted, [m.algorithm for m in members], choice["method"],
                            weights, choice["meta"], encoder)
    # OOF predictions of the chosen combiner (stack: its inner cross-validation), used
    # e.g. for threshold tuning (SPEC K-6)
    oof = choice["oof"]
    first = members[0]
    model = TrainedModel(
        paradigm=paradigm, algorithm="ensemble", estimator=est,
        params={"method": choice["method"], "members": {m.algorithm: m.params for m in members}},
        metrics=choice["scores"], trials=[], tier="in-memory", target=first.target,
        id_columns=first.id_columns, validation={**(first.validation or {}), "metrics": "out-of-fold"},
        oof=oof,
    )
    return model, choice
