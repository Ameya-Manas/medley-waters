"""Pick the best algorithm automatically (SPEC L-4).

compare a shortlist (cross-validated) -> optionally tune the winner -> optionally
ensemble the top models -> refit the final model on all data.
"""
from __future__ import annotations

from typing import Any, Optional

from dataclasses import replace

import cloudpickle
import pandas as pd
import ray

from ..core import REGISTRY, Paradigm
from .metrics import DEFAULT_METRIC, METRIC_MODES, extra_metrics
from .model import TrainedModel
from .ensemble import build_ensemble
from .train import TuneOptions, _is_distributed_input, add_importance, check_metric, train
from .validation import scores_from_oof

SHORTLIST = {
    Paradigm.CLASSIFICATION: ["logistic_regression", "random_forest", "lightgbm", "xgboost"],
    Paradigm.REGRESSION: ["ridge", "random_forest", "lightgbm", "xgboost"],
}
# Extra regression candidates, added only when the target's shape calls for them (SPEC G-2)
LOSS_CANDIDATES = {
    "zero_heavy": ["lightgbm_tweedie", "xgboost_tweedie"],
    "heavy_tails": ["lightgbm_huber", "xgboost_huber"],
}


def loss_candidates(profile: Optional[dict]) -> list[str]:
    """The extra loss variants for a regression target profile; [] for ordinary targets."""
    out: list[str] = []
    for flag, names in LOSS_CANDIDATES.items():
        if profile and profile.get(flag):
            out += [n for n in names if n not in out]
    return out


def _better(a: float, b: float, metric: str) -> bool:
    return a > b if METRIC_MODES[metric] == "max" else a < b


def _features(model: TrainedModel, X):
    """X as the models receive it: id columns stay, the model handles them (SPEC F-3)."""
    return X


@ray.remote
def _refit_one(spec, params: dict, build_opts: dict, X, y) -> bytes:
    return cloudpickle.dumps(spec.build(params, **build_opts).fit(X, y))


def auto_train(
    paradigm: str | Paradigm,
    X,
    y=None,
    *,
    candidates: Optional[list[str]] = None,
    tune_samples: int = 0,
    metric: Optional[str] = None,
    ensemble: bool = True,
    ensemble_size: int = 3,
    **train_kwargs: Any,
) -> tuple[TrainedModel, pd.DataFrame]:
    """Compare a shortlist, optionally tune the winner, optionally ensemble the top
    models, and return (final model refit on all data, leaderboard).

    With cross-validation (the default up to 50k rows) every candidate shares the same
    folds, so their out-of-fold predictions can be ensembled (SPEC E). The ensemble is
    kept only if its out-of-fold score beats the best single model's.
    """
    paradigm = Paradigm.parse(paradigm)
    if metric is not None and METRIC_MODES.get(metric) is None:
        raise ValueError(f"Unknown metric {metric!r}; options: {sorted(METRIC_MODES)}")
    train_kwargs.pop("refit", None)
    explain = bool(train_kwargs.pop("explain", False))
    tune_threshold = train_kwargs.pop("tune_threshold", False)
    if tune_threshold and paradigm != Paradigm.CLASSIFICATION:
        raise ValueError("tune_threshold is for classification only (SPEC K-1)")

    distributed = train_kwargs.get("distributed") or (
        train_kwargs.get("distributed") is None and _is_distributed_input(X))
    if distributed:
        names = candidates or [s.name for s in REGISTRY.list(paradigm, available_only=True) if s.distributed]
        if not names:
            raise ValueError("No installed algorithm supports the distributed tier; "
                             'pip install "medley-waters[boosting]"')
        model = train(paradigm, names[0], X, y, explain=explain, tune_threshold=tune_threshold,
                      metric=metric, **train_kwargs)
        board = pd.DataFrame([{"algorithm": names[0], **model.metrics}])
        return model, board

    target = train_kwargs.pop("target", None)
    if target is not None:
        cols = [target] if isinstance(target, str) else list(target)
        X, y = X.drop(columns=cols), (X[cols[0]] if len(cols) == 1 else X[cols])

    # SPEC G: the target's shape decides the extra losses and the extra reported metric.
    profile = None
    if paradigm == Paradigm.REGRESSION:
        from ..core.targets import profile_regression_target

        profile = profile_regression_target(y)
    metric = metric or DEFAULT_METRIC[paradigm]
    check_metric(paradigm, metric, profile)
    extra = extra_metrics(paradigm, profile, metric)

    threshold_metric = None
    if tune_threshold:  # validate before the (long) comparison
        from ..core.targets import TargetEncoder
        from .threshold import resolve_metric

        threshold_metric = resolve_metric(TargetEncoder().fit(y, paradigm.value).task_,
                                          tune_threshold, metric)

    available = {s.name for s in REGISTRY.list(paradigm, available_only=True)}
    names = [n for n in (candidates or SHORTLIST[paradigm]) if candidates or n in available]
    extra_losses: list[str] = []
    if not candidates and paradigm == Paradigm.REGRESSION:
        extra_losses = [n for n in loss_candidates(profile) if n in available]
        names += extra_losses

    # 1. Compare with default hyperparameters on the same validation scheme.
    models: dict[str, TrainedModel] = {}
    rows = []
    for name in names:
        try:
            m = train(paradigm, name, X, y, refit=False, metric=metric, **train_kwargs)
            models[name] = m
            rows.append({"algorithm": name, **m.metrics, "device": m.estimator.device_used_})
        except Exception as exc:  # keep the leaderboard going
            rows.append({"algorithm": name, "error": str(exc)[:200]})
    if not models:
        errors = "; ".join(f"{r['algorithm']}: {r.get('error')}" for r in rows)
        raise RuntimeError(f"Every candidate failed. {errors}")

    def rank(name: str) -> float:
        v = models[name].metrics.get(metric)
        return -v if METRIC_MODES[metric] == "max" else v

    winner = min(models, key=rank)

    # 2. Optional search on the winner.
    if tune_samples > 1:
        tuned = train(paradigm, winner, X, y, refit=False,
                      tune_options=TuneOptions(num_samples=tune_samples, metric=metric), **train_kwargs)
        rows.append({"algorithm": f"{winner} (tuned)", **tuned.metrics, "device": tuned.estimator.device_used_})
        if _better(tuned.metrics[metric], models[winner].metrics[metric], metric):
            models[winner] = tuned

    build_opts = {"device": train_kwargs.get("device", "auto"),
                  "column_types": train_kwargs.get("column_types"),
                  "id_columns": models[winner].id_columns,
                  "feature_engineering": train_kwargs.get("feature_engineering", True)}
    best_single = models[winner]
    final: Optional[TrainedModel] = None

    # 3. Optional ensemble of the top models, judged on out-of-fold predictions.
    if ensemble and ensemble_size > 1 and best_single.oof is not None:
        from ..core.targets import TargetEncoder

        top = sorted(models, key=rank)[:ensemble_size]
        encoder = TargetEncoder().fit(y, paradigm.value)
        single_oof = scores_from_oof(encoder, y, best_single.oof, extra)[metric]
        result = build_ensemble(paradigm, [models[n] for n in top], _features(best_single, X), y,
                                metric=metric, build_opts=build_opts, extra=extra)
        if result is None:
            rows.append({"algorithm": "ensemble (no gain: the best mix was a single model)"})
        else:
            ens, choice = result
            rows.append({"algorithm": f"ensemble ({choice['method']}: {', '.join(ens.estimator.names)})",
                         **ens.metrics, "device": ens.estimator.device_used_})
            if _better(ens.metrics[metric], single_oof, metric):
                final = ens

    # 4. Refit the chosen single model on all data.
    if final is None:
        spec = REGISTRY.get(paradigm, winner)
        est = cloudpickle.loads(ray.get(_refit_one.remote(
            spec, best_single.params, build_opts, _features(best_single, X), y)))
        final = replace(best_single, estimator=est)

    if profile is not None:  # SPEC G-5
        tried = sorted({REGISTRY.get(paradigm, n).loss or "unknown" for n in models}
                       | {REGISTRY.get(paradigm, n).loss or "unknown" for n in names
                          if n in available})
        final.target_profile = {**profile, "selection_metric": metric,
                                "extra_candidates": extra_losses, "losses_tried": tried}

    if threshold_metric is not None:  # SPEC K, on the final model (single or ensemble)
        from .threshold import tune_model

        d = tune_model(final, y, threshold_metric[0], note=threshold_metric[1],
                       random_state=train_kwargs.get("random_state", 0))
        if "scores_tuned" in d:
            rows.append({"algorithm": f"{final.algorithm} + tuned threshold"
                         + ("" if d["applied"] else " (not kept: no gain)"), **d["scores_tuned"]})

    if explain:  # SPEC X-5, on the final model only
        add_importance(final, X)

    board = pd.DataFrame(rows)
    if metric in board:
        board = board.sort_values(metric, ascending=METRIC_MODES[metric] == "min", na_position="last")
    return final, board.reset_index(drop=True)
