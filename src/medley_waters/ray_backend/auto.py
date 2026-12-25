"""Pick the best algorithm automatically (SPEC L-4).

compare a shortlist (cross-validated) -> optionally tune the winner -> optionally
ensemble the top models -> refit the final model on all data.
"""
from __future__ import annotations

from typing import Any, Optional

from dataclasses import replace

import cloudpickle
import numpy as np
import pandas as pd
import ray

from ..core import REGISTRY, Paradigm
from .metrics import DEFAULT_METRIC, METRIC_MODES, extra_metrics
from .model import TrainedModel
from .ensemble import build_ensemble
from .train import (TuneOptions, _is_distributed_input, add_importance, build_estimator, check_times,
                    check_metric, refit_resources, resolve_target_transform, text_build_opts,
                    train)
from .validation import latest_scores, scores_from_oof, times_from

LINEAR_TUNE_SAMPLES = 20  # linear models have one or two hyperparameters

SHORTLIST = {  # each is skipped when its library is not installed
    Paradigm.CLASSIFICATION: ["logistic_regression", "random_forest", "lightgbm", "xgboost",
                              "catboost"],
    Paradigm.REGRESSION: ["ridge", "random_forest", "lightgbm", "xgboost", "catboost"],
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


# Reference models for the feature check (SPEC F-10): one tree model and one linear model,
# because engineered features help the two kinds differently.
TREE_REFERENCES = ("lightgbm", "xgboost", "hist_gradient_boosting", "random_forest")
LINEAR_REFERENCE = {Paradigm.CLASSIFICATION: "logistic_regression", Paradigm.REGRESSION: "ridge"}
CHECKED_GROUPS = ("ordinal", "years", "sums", "arithmetic", "target_encoding", "group_stats")
TARGET_AWARE_GROUPS = ("arithmetic", "target_encoding", "group_stats")  # SPEC F-11..F-13


def target_aware_groups(X, y, paradigm: Paradigm, builder, column_types=None) -> list[str]:
    """The target-aware groups (F-11..F-13) that can produce features on this data."""
    from ..core.targets import TargetEncoder
    from ..data import infer_schema

    schema = infer_schema(builder.transform(X), column_types)
    kinds = list(schema.values())
    nums, cats = kinds.count("numeric"), kinds.count("categorical")
    task = TargetEncoder().fit(y, paradigm.value).task_
    found = []
    if nums >= 2:
        found.append("arithmetic")
    if cats and task != "multilabel":
        found.append("target_encoding")
    if nums and cats:
        found.append("group_stats")
    return found


def _relative_gain(new: float, old: float, metric: str) -> float:
    """Positive when ``new`` is better than ``old``, relative to the size of ``old``."""
    scale = abs(old) if abs(old) > 1e-12 else 1.0
    return (new - old) / scale if METRIC_MODES[metric] == "max" else (old - new) / scale


def feature_check(paradigm: Paradigm, X, y, *, metric: str, available: set[str],
                  train_kwargs: dict) -> tuple[Any, Optional[dict]]:
    """SPEC F-10: keep each optional feature group only if it helps on held-out data.

    Each group that produces features on this data (ordered scales, years, name-based
    sums) is switched away from its default, one at a time, and scored on the same folds
    with a tree reference model and a linear one. A switch is kept when the average
    relative change of the two scores is an improvement. Groups the user set explicitly
    are left alone. Returns (feature_engineering option for every later fit, report).
    """
    from ..data import detect_id_columns
    from ..data.features import DEFAULT_GROUPS, FeatureBuilder, feature_options

    given = train_kwargs.get("feature_engineering", True)
    if given is False or not isinstance(X, pd.DataFrame):
        return given, None
    explicit = set(given) if isinstance(given, dict) else set()
    base = feature_options(given)
    ids = train_kwargs.get("id_columns")
    ids = list(ids) if ids is not None else detect_id_columns(X)
    probe = FeatureBuilder.from_options(ids, {**base, **{g: True for g in CHECKED_GROUPS}}).fit(X)
    found = probe.groups_found() + target_aware_groups(X, y, paradigm, probe,
                                                       train_kwargs.get("column_types"))
    groups = [g for g in found if g in CHECKED_GROUPS and g not in explicit]
    tree = next((n for n in TREE_REFERENCES if n in available), None)
    refs = [n for n in (tree, LINEAR_REFERENCE[paradigm]) if n and n in available]
    if not groups or not refs:
        return given, None

    opts = {k: v for k, v in train_kwargs.items() if k not in ("feature_engineering", "final")}

    def score(fe: dict) -> dict[str, float]:
        out = {}
        for name in refs:
            m = train(paradigm, name, X, y, refit=False, metric=metric, feature_engineering=fe,
                      **opts)
            out[name] = float(m.metrics[metric])
        return out

    base_scores = score(base)
    chosen = dict(base)
    report: dict[str, Any] = {"metric": metric, "reference_models": refs,
                              "default_scores": base_scores, "groups": {}}
    for g in groups:
        variant = {**base, g: not base[g]}
        scores = score(variant)
        gains = {n: _relative_gain(scores[n], base_scores[n], metric) for n in refs}
        gain = float(np.mean(list(gains.values())))
        entry = {"default": bool(base[g]), "tried": bool(variant[g]), "scores": scores,
                 "relative_gain": round(gain, 5)}
        if g in TARGET_AWARE_GROUPS:
            # SPEC F-14: decided per kind of model. Trees and scaled models (linear, kernel,
            # neural) gain from different features, so each keeps a group only if its own
            # reference model scored better with it.
            tree_gain = gains.get(tree, 0.0) if tree else 0.0
            lin = LINEAR_REFERENCE[paradigm]
            lin_gain = gains.get(lin, 0.0) if lin in gains else 0.0
            on = {"trees": tree_gain > 0, "scaled": lin_gain > 0}
            chosen[g] = True if all(on.values()) else "trees" if on["trees"] else \
                "scaled" if on["scaled"] else False
            entry.update(gains={n: round(v, 5) for n, v in gains.items()}, on=chosen[g])
        else:
            if gain > 0:
                chosen[g] = variant[g]
            entry["on"] = bool(chosen[g])
        report["groups"][g] = entry
    report["chosen"] = {g: chosen[g] if g in TARGET_AWARE_GROUPS else bool(chosen[g])
                        for g in DEFAULT_GROUPS}
    return chosen, report


TEXT_VARIANTS = ("both", "embeddings")  # tried against "tfidf" (SPEC N-2)
TEXT_MODEL_ALGORITHM = "text_transformer"


def text_check(paradigm: Paradigm, X, y, *, metric: str, available: set[str],
               train_kwargs: dict) -> tuple[str, Optional[dict]]:
    """SPEC N-2: keep sentence embeddings for free-text columns only if they help.

    When the data has a free-text column and the ``text`` extra is installed, the
    representations "both" (TF-IDF + embeddings) and "embeddings" are scored against
    "tfidf" on the same folds with the reference models of F-10. The best is kept when
    the average relative change of the two scores is an improvement; otherwise TF-IDF
    stays. Returns (text_features for every later fit, report).
    """
    from ..data import detect_id_columns, infer_schema
    from ..text.embed import default_model, embeddings_installed

    if not isinstance(X, pd.DataFrame):
        return "tfidf", None
    model_name = train_kwargs.get("embedding_model") or default_model()
    schema = infer_schema(X, train_kwargs.get("column_types"))
    ids = train_kwargs.get("id_columns")
    ids = set(ids if ids is not None else detect_id_columns(X))
    texts = [c for c, t in schema.items() if t == "text" and c not in ids]
    if not texts:
        return "tfidf", None
    if not embeddings_installed():
        return "tfidf", {"chosen": "tfidf", "text_columns": texts,
                         "note": 'sentence embeddings not installed: pip install "medley-waters[text]"'}
    tree = next((n for n in TREE_REFERENCES if n in available), None)
    refs = [n for n in (tree, LINEAR_REFERENCE[paradigm]) if n and n in available]
    if not refs:
        return "tfidf", None
    opts = {k: v for k, v in train_kwargs.items()
            if k not in ("text_features", "embedding_model", "final")}

    def score(tf: str) -> dict[str, float]:
        return {name: float(train(paradigm, name, X, y, refit=False, metric=metric,
                                  text_features=tf, embedding_model=model_name,
                                  **opts).metrics[metric]) for name in refs}

    base = score("tfidf")
    report: dict[str, Any] = {"metric": metric, "text_columns": texts, "embedding_model": model_name,
                              "reference_models": refs, "scores": {"tfidf": base}, "gains": {}}
    chosen, best_gain = "tfidf", 0.0
    for tf in TEXT_VARIANTS:
        scores = score(tf)
        gain = float(np.mean([_relative_gain(scores[n], base[n], metric) for n in refs]))
        report["scores"][tf] = scores
        report["gains"][tf] = round(gain, 5)
        if gain > best_gain:
            chosen, best_gain = tf, gain
    report["chosen"] = chosen
    return chosen, report


def _n_rows(X) -> int:
    try:
        return int(X.shape[0])
    except AttributeError:
        return len(X)


def _better(a: float, b: float, metric: str) -> bool:
    return a > b if METRIC_MODES[metric] == "max" else a < b


def _features(model: TrainedModel, X):
    """X as the models receive it: id columns stay, the model handles them (SPEC F-3)."""
    return X


@ray.remote
def _refit_one(spec, params: dict, build_opts: dict, X, y) -> bytes:
    return cloudpickle.dumps(build_estimator(spec, params, build_opts).fit(X, y))


def refit_on(model: TrainedModel, X, y) -> TrainedModel:
    """The model that ``auto_train`` just returned, with the same settings, trained on other
    rows: for example on all of them, after a test on some (SPEC AG-9)."""
    from ..core.targets import TargetEncoder
    from .ensemble import EnsembleEstimator

    opts = model.recipe["build_opts"]
    fitted = [cloudpickle.loads(b) for b in ray.get([
        _refit_one.options(**refit_resources(REGISTRY.get(model.paradigm, name), opts)).remote(
            REGISTRY.get(model.paradigm, name), params, opts, X, y) for name, params in model.recipe["members"]])]
    old = model.estimator
    est = fitted[0] if len(fitted) == 1 else EnsembleEstimator(
        fitted, old.names, old.method, old.weights, old.meta, TargetEncoder().fit(y, model.paradigm.value))
    new = replace(model, estimator=est, oof=None)  # out-of-fold rows belong to the earlier table
    new.recipe = model.recipe
    return new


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
    text_model: Optional[str | bool] = None,
    neural: Any = None,
    search: str = "auto",
    also: Optional[list[str]] = None,
    tune_seconds: Optional[float] = None,
    **train_kwargs: Any,
) -> tuple[TrainedModel, pd.DataFrame]:
    """Compare a shortlist, optionally tune the winner, optionally ensemble the top
    models, and return (final model refit on all data, leaderboard).

    With cross-validation (the default up to 50k rows) every candidate shares the same
    folds, so their out-of-fold predictions can be ensembled (SPEC E). The ensemble is
    kept only if its out-of-fold score beats the best single model's.

    text_model    also fine-tune a pretrained language model (SPEC N-6): True for the
                  default model, or a Hugging Face model name. Off by default (slow on CPU)
    neural        neural tabular models TabICL and TabM (SPEC M-4): "auto" adds each one up
                  to its row limit, "on" adds them whatever the size, "off" never. None
                  (default): env MW_NEURAL, else "auto"
    also          algorithms to compare in addition to the shortlist
    tune_seconds  stop starting new search trials after this time (each search)
    search        how tune_samples picks settings (SPEC T-7): "auto", "tpe" or "random"
    """
    paradigm = Paradigm.parse(paradigm)
    if metric is not None and METRIC_MODES.get(metric) is None:
        raise ValueError(f"Unknown metric {metric!r}; options: {sorted(METRIC_MODES)}")
    train_kwargs.pop("refit", None)
    run_feature_check = train_kwargs.pop("feature_check", True)
    explain = bool(train_kwargs.pop("explain", False))
    tune_threshold = train_kwargs.pop("tune_threshold", False)
    if tune_threshold and paradigm != Paradigm.CLASSIFICATION:
        raise ValueError("tune_threshold is for classification only (SPEC K-1)")

    check_times(train_kwargs.get("times"), train_kwargs.get("groups"), train_kwargs.get("validation_data"))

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
    # An unreadable date column fails here, not in every candidate
    time_values = times_from(X, train_kwargs.get("times"))

    # SPEC G: the target's shape decides the extra losses and the extra reported metric.
    profile = None
    if paradigm == Paradigm.REGRESSION:
        from ..core.targets import profile_regression_target

        profile = profile_regression_target(y)
    metric = metric or DEFAULT_METRIC[paradigm]
    check_metric(paradigm, metric, profile, y)
    extra = extra_metrics(paradigm, profile, metric)
    # SPEC Y: resolve once, so every candidate trains on the same target scale
    transform = resolve_target_transform(paradigm, train_kwargs.pop("target_transform", "auto"),
                                         metric, profile)
    train_kwargs["target_transform"] = transform or "none"

    threshold_metric = None
    if tune_threshold:  # validate before the (long) comparison
        from ..core.targets import TargetEncoder
        from .threshold import resolve_metric

        threshold_metric = resolve_metric(TargetEncoder().fit(y, paradigm.value).task_,
                                          tune_threshold, metric)

    available = {s.name for s in REGISTRY.list(paradigm, available_only=True)}
    names = [n for n in (candidates or SHORTLIST[paradigm]) if candidates or n in available]
    for n in also or []:
        REGISTRY.get(paradigm, n).build()  # an unknown name or a missing library fails here
        if n not in names:
            names.append(n)
    candidate_params: dict[str, dict] = {}
    if text_model:  # SPEC N-6: opt-in, competes like any other candidate
        REGISTRY.get(paradigm, TEXT_MODEL_ALGORITHM).build()  # fail fast without the extra
        if TEXT_MODEL_ALGORITHM not in names:
            names.append(TEXT_MODEL_ALGORITHM)
        if isinstance(text_model, str):
            candidate_params[TEXT_MODEL_ALGORITHM] = {"model_name": text_model}
    neural_notes: list[dict] = []
    if not candidates:  # SPEC M-4: the neural tabular models compete like any other
        from ..devices import cluster_gpus, device_policy
        from ..neural import neural_candidates

        on_gpu = device_policy(train_kwargs.get("device", "auto")) != "cpu" and cluster_gpus() > 0
        extra_neural, neural_notes = neural_candidates(neural, _n_rows(X), on_gpu=on_gpu,
                                                       available=available)
        names += [n for n in extra_neural if n not in names]
    extra_losses: list[str] = []
    if not candidates and paradigm == Paradigm.REGRESSION:
        extra_losses = [n for n in loss_candidates(profile) if n in available]
        names += extra_losses

    # 0. Optional feature groups, kept only if they help (SPEC F-10).
    check_report = None
    if run_feature_check:
        chosen, check_report = feature_check(paradigm, X, y, metric=metric, available=available,
                                             train_kwargs=train_kwargs)
        train_kwargs["feature_engineering"] = chosen

    # 0b. Free-text columns: TF-IDF, sentence embeddings or both (SPEC N-2).
    from ..text.embed import resolve_text_features

    text_report = None
    tf = resolve_text_features(train_kwargs.get("text_features", "auto"))
    if tf == "auto":
        tf, text_report = text_check(paradigm, X, y, metric=metric, available=available,
                                     train_kwargs=train_kwargs)
    train_kwargs["text_features"] = tf

    # 1. Compare with default hyperparameters on the same validation scheme.
    models: dict[str, TrainedModel] = {}
    rows = list(neural_notes)
    for name in names:
        try:
            m = train(paradigm, name, X, y, refit=False, metric=metric,
                      params=candidate_params.get(name), **train_kwargs)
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

    # 2. Optional search on the winner. A pretrained model has nothing to tune (TabICL,
    # SPEC M-2), so the search goes to the best model that has a search space.
    tunable = [n for n in sorted(models, key=rank) if REGISTRY.get(paradigm, n).search_space]
    tune_name = tunable[0] if tunable else None
    if tune_samples > 1 and tune_name:
        tuned = train(paradigm, tune_name, X, y, refit=False, params=candidate_params.get(tune_name),
                      tune_options=TuneOptions(num_samples=tune_samples, metric=metric, search=search,
                                               time_budget_s=tune_seconds),
                      **train_kwargs)
        rows.append({"algorithm": f"{tune_name} (tuned)", **tuned.metrics,
                     "device": tuned.estimator.device_used_})
        if _better(tuned.metrics[metric], models[tune_name].metrics[metric], metric):
            models[tune_name] = tuned
            winner = min(models, key=rank)

    # 2b. SPEC E-6: the best linear model always joins the ensemble candidates, because
    # its errors differ most from the trees'. Tuned too when the winner is.
    linear = [n for n in sorted(models, key=rank) if REGISTRY.get(paradigm, n).family == "linear"]
    blend_linear = linear[0] if linear and ensemble and ensemble_size > 1 else None
    if blend_linear and tune_samples > 1 and blend_linear != tune_name:
        try:
            tuned = train(paradigm, blend_linear, X, y, refit=False,
                          tune_options=TuneOptions(num_samples=min(tune_samples, LINEAR_TUNE_SAMPLES),
                                                   metric=metric, search=search,
                                                   time_budget_s=tune_seconds), **train_kwargs)
            rows.append({"algorithm": f"{blend_linear} (tuned)", **tuned.metrics,
                         "device": tuned.estimator.device_used_})
            if _better(tuned.metrics[metric], models[blend_linear].metrics[metric], metric):
                models[blend_linear] = tuned
        except Exception as exc:  # keep going with the untuned linear model
            rows.append({"algorithm": f"{blend_linear} (tuned)", "error": str(exc)[:200]})

    build_opts = {"device": train_kwargs.get("device", "auto"),
                  "column_types": train_kwargs.get("column_types"),
                  "id_columns": models[winner].id_columns,
                  "feature_engineering": train_kwargs.get("feature_engineering", True),
                  "target_transform": transform,
                  **text_build_opts(X, train_kwargs.get("text_features"),
                                    train_kwargs.get("embedding_model"),
                                    train_kwargs.get("column_types"))}
    best_single = models[winner]
    final: Optional[TrainedModel] = None
    # SPEC V-6: with final="bag" every candidate already holds its averaged fold models
    bagged = (best_single.validation or {}).get("final") == "bag"

    # 3. Optional ensemble of the top models, judged on out-of-fold predictions.
    if ensemble and ensemble_size > 1 and best_single.oof is not None:
        from ..core.targets import TargetEncoder

        top = sorted(models, key=rank)[:ensemble_size]
        if blend_linear and blend_linear not in top:
            top.append(blend_linear)
        encoder = TargetEncoder().fit(y, paradigm.value)
        single_oof = scores_from_oof(encoder, y, best_single.oof, extra)[metric]
        result = build_ensemble(paradigm, [models[n] for n in top], _features(best_single, X), y,
                                metric=metric, build_opts=build_opts, extra=extra,
                                refit_members=not bagged)
        if result is None:
            rows.append({"algorithm": "ensemble (no gain: the best mix was a single model)"})
        else:
            ens, choice = result
            rows.append({"algorithm": f"ensemble ({choice['method']}: {', '.join(ens.estimator.names)})",
                         **ens.metrics, "device": ens.estimator.device_used_})
            if _better(ens.metrics[metric], single_oof, metric):
                final = ens
                if "latest" in (ens.validation or {}):  # SPEC V-7: the ensemble's own, not its first member's
                    ens.validation["latest"] = latest_scores(paradigm, y, time_values, ens.validation["folds"],
                                                             ens.oof, extra)

    # 4. Refit the chosen single model on all data (a fold-model average needs none).
    if final is None and bagged:
        final = best_single
    if final is None:
        spec = REGISTRY.get(paradigm, winner)
        est = cloudpickle.loads(ray.get(_refit_one.options(**refit_resources(spec, build_opts)).remote(
            spec, best_single.params, build_opts, _features(best_single, X), y)))
        final = replace(best_single, estimator=est)

    if profile is not None:  # SPEC G-5
        tried = sorted({REGISTRY.get(paradigm, n).loss or "unknown" for n in models}
                       | {REGISTRY.get(paradigm, n).loss or "unknown" for n in names
                          if n in available})
        final.target_profile = {**profile, "selection_metric": metric,
                                "extra_candidates": extra_losses, "losses_tried": tried,
                                "target_transform": transform or "none"}
    final.recipe = {"build_opts": build_opts,
                    "members": [(m, final.params["members"][m]) for m in final.estimator.names]
                    if final.algorithm == "ensemble" else [(final.algorithm, final.params)]}
    final.feature_check = check_report
    final.text_check = text_report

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
