"""Training on Ray (SPEC T, D-6, H-3).

In-memory tier: every fit is a Ray Tune trial, even a plain single fit, so
"train once", "hyperparameter search" and "run on a cluster" share one path:

    driver ──ray.put(data)──▶ Ray Tune ──▶ N trials (Ray actors, CPU or GPU each)
                                         └─ preprocess → fit → score on holdout → checkpoint
           ◀── best trial ── refit on train+val (Ray task) ──▶ TrainedModel

Distributed tier (Ray Dataset, files, or data above the memory limit): see
``distributed.py``.
"""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cloudpickle
import numpy as np
import pandas as pd
import ray
import scipy.sparse as sp
from ray import tune
from sklearn.model_selection import train_test_split

from ..core import REGISTRY, AlgorithmSpec, Estimator, Paradigm
from ..devices import cluster_gpus, device_policy
from ._compat import patch_tune_snapshot_race
from .metrics import DEFAULT_METRIC, METRIC_MODES, NON_NEGATIVE_METRICS, REGRESSION_METRICS, evaluate, extra_metrics
from .model import TrainedModel
from .validation import (fold_predictions, groups_from, latest_scores, make_splits, make_time_splits, oof_columns,
                         resolve_cv, scores_from_oof, summarize_folds, take, time_holdout, times_from)

OOF_FILE = "oof.npy"
FOLDS_DIR = "folds"
FINAL_MODES = ("refit", "bag")

DEFAULT_MEMORY_LIMIT = 2 * 1024**3  # 2 GB (SPEC D-6)
CPU_RELEASE_WAIT_S = 2.0


@dataclass
class TuneOptions:
    """Hyperparameter search settings. ``num_samples=1`` means a single fit."""

    num_samples: int = 10
    metric: Optional[str] = None  # defaults per paradigm (rmse / f1_macro)
    search_space: Optional[dict[str, Any]] = None  # overrides the algorithm's own
    max_concurrent_trials: Optional[int] = None
    cpus_per_trial: float = 1
    gpus_per_trial: Optional[float] = None  # None = 1 when a GPU is usable, else 0 (SPEC H-3)
    time_budget_s: Optional[float] = None
    # SPEC T-7: "auto" = "tpe" when Optuna is installed, else "random". "tpe" (Optuna's
    # Tree-structured Parzen Estimator) learns from finished trials which regions score
    # well; "random" samples independently. Both evaluate the default settings first.
    search: str = "auto"
    extra: dict[str, Any] = field(default_factory=dict)  # passed to tune.TuneConfig


def _trial(config: dict[str, Any], spec: AlgorithmSpec, build_opts: dict, data: dict) -> None:
    """One Ray Tune trial: build, fit, evaluate, checkpoint."""
    if "splits" in data:
        return _cv_trial(config, spec, build_opts, data)
    est = build_estimator(spec, config, build_opts)
    est.fit(data["X_train"], data["y_train"])
    scores, _ = _score_part(spec, est, data["X_val"], data["y_val"], data)
    with tempfile.TemporaryDirectory() as tmp:
        est.save(tmp)
        tune.report({**scores, "gpu": float(est.device_used_ == "gpu")},
                    checkpoint=tune.Checkpoint.from_directory(tmp))


def _score_part(spec: AlgorithmSpec, est: Estimator, X, y, data: dict) -> tuple[dict, Optional[np.ndarray]]:
    """Metrics of one held-out part, and its predictions in the global class order."""
    encoder, extra = data.get("encoder"), data.get("extra", ())
    P = fold_predictions(est, X, encoder) if encoder is not None else None
    if data.get("ordered") and encoder.task_ != "regression" and len(est.classes_) < len(encoder.classes_):
        # A class that first appears later (SPEC V-7): this model cannot name it, which counts as an error
        return scores_from_oof(encoder, y, P, extra), P
    return evaluate(spec.paradigm, est, X, y, extra), P


def _cv_trial(config: dict[str, Any], spec: AlgorithmSpec, build_opts: dict, data: dict) -> None:
    """K-fold trial (SPEC V-1/V-2): fit on each fold, score its held-out part, and keep
    the out-of-fold predictions for ensembling (V-4)."""
    X, y, encoder = data["X"], data["y"], data["encoder"]
    # NaN = never predicted: the earliest block of a split by time (SPEC V-7)
    oof = np.full((_rows(X), oof_columns(spec.paradigm, encoder)), np.nan)
    fold_scores, est, fold_models = [], None, []
    for tr, va in data["splits"]:
        est = build_estimator(spec, config, build_opts)
        est.fit(take(X, tr), take(y, tr))
        if data.get("keep_folds"):
            fold_models.append(est)
        scores, oof[va] = _score_part(spec, est, take(X, va), take(y, va), data)
        fold_scores.append(scores)
    scores = summarize_folds(fold_scores)
    with tempfile.TemporaryDirectory() as tmp:
        est.save(tmp)  # last fold's model, used only when refit=False
        np.save(Path(tmp) / OOF_FILE, oof)
        for i, fold_est in enumerate(fold_models):  # SPEC V-6: final="bag"
            fold_est.save(Path(tmp) / FOLDS_DIR / str(i))
        tune.report({**scores, "gpu": float(est.device_used_ == "gpu")},
                    checkpoint=tune.Checkpoint.from_directory(tmp))


def _rows(X) -> int:
    return X.shape[0] if hasattr(X, "shape") else len(X)


def _metric_keys(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items()
            if k in METRIC_MODES or (k.endswith("_std") and k[:-4] in METRIC_MODES)}


@ray.remote
def _refit(spec: AlgorithmSpec, params: dict, build_opts: dict, X, y) -> bytes:
    # Return bytes: numpy arrays handed back by ray.get are read-only (zero-copy),
    # and some libraries (libsvm) need writable model buffers at predict time.
    return cloudpickle.dumps(build_estimator(spec, params, build_opts).fit(X, y))


def build_estimator(spec: AlgorithmSpec, params: dict, build_opts: dict) -> Estimator:
    """spec.build, after installing the driver's pre-computed text embeddings (SPEC N-3)."""
    opts = dict(build_opts)
    cache = opts.pop("text_cache", None)
    if cache is not None:
        from ..text.embed import install

        install(ray.get(cache) if isinstance(cache, ray.ObjectRef) else cache)
    threads = getattr(spec, "threads_param", "")
    if threads and threads not in params:  # SPEC B-2: every CPU the Ray task holds
        n = assigned_cpus()
        if n:
            params = {**params, threads: n}
    return spec.build(params, **opts)


def assigned_cpus() -> int:
    """Whole CPUs Ray assigned to the current task or actor; 0 outside Ray."""
    try:
        if not ray.is_initialized():
            return 0
        return max(1, int(ray.get_runtime_context().get_assigned_resources().get("CPU", 0)))
    except Exception:
        return 0


def refit_resources(spec: AlgorithmSpec, build_opts: dict) -> dict:
    """Ray resources for a refit task: a GPU when the trials had one (SPEC H-3), and the
    CPUs a heavy model asks for (SPEC N-7)."""
    gpu = (build_opts.get("device", "auto") != "cpu" and bool(spec.gpu and spec.gpu.installed)
           and cluster_gpus() > 0)
    return {"num_gpus": 1 if gpu else 0, "num_cpus": trial_cpus(spec, single=True)}


def trial_cpus(spec: AlgorithmSpec, requested: float = 1, single: bool = False) -> float:
    """CPUs per trial. A model that declares ``whole_node`` (a language model) gets the
    CPUs of the largest node that are free now (all of them on an idle machine), since its
    threads would otherwise be capped at one. So does a multi-threaded model (boosted
    trees, SPEC B-2) when it is the only trial (``single``: a plain fit or a refit): a
    search runs many one-CPU trials side by side instead. Asking only for free CPUs means
    a serving replica or another job holding some never leaves the trial waiting forever."""
    whole = getattr(spec, "whole_node", False) or (single and bool(getattr(spec, "threads_param", "")))
    if not whole:
        return requested
    try:
        node_cpus = [n["Resources"].get("CPU", 0) for n in ray.nodes() if n.get("Alive")]
        most = max(node_cpus) if node_cpus else 1
        free = int(ray.available_resources().get("CPU", 0))
        # Ray Tune releases a finished trial's CPUs a moment after fit() returns: wait
        # briefly for them rather than give a refit one thread.
        deadline = time.monotonic() + CPU_RELEASE_WAIT_S
        while free < most and time.monotonic() < deadline:
            time.sleep(0.1)
            free = int(ray.available_resources().get("CPU", 0))
        return max(requested, min(most, free))
    except Exception:
        return requested


def _is_distributed_input(X) -> bool:
    if isinstance(X, (str, Path)):
        return True
    return type(X).__module__.startswith("ray.data") and type(X).__name__ == "Dataset"


def _nbytes(X) -> int:
    if isinstance(X, pd.DataFrame):
        return int(X.memory_usage(deep=True).sum())
    if isinstance(X, np.ndarray):
        return int(X.nbytes)
    if sp.issparse(X):
        return int(X.data.nbytes + X.indices.nbytes + X.indptr.nbytes)
    return 0


def train(
    paradigm: str | Paradigm,
    algorithm: str,
    X,
    y=None,
    *,
    target: Optional[str | list[str]] = None,
    params: Optional[dict[str, Any]] = None,
    tune_options: Optional[TuneOptions] = None,
    metric: Optional[str] = None,
    device: str = "auto",
    column_types: Optional[dict[str, str]] = None,
    id_columns: Optional[list[str]] = None,
    cv: int | str | None = "auto",
    feature_engineering: Any = True,
    target_transform: Optional[str] = "auto",
    groups: Any = None,
    times: Any = None,
    validation_size: float = 0.2,
    validation_data: Optional[tuple[Any, Any]] = None,
    refit: bool = True,
    final: str = "refit",
    distributed: Optional[bool] = None,
    num_workers: Optional[int] = None,
    memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT,
    storage_path: Optional[str] = None,
    random_state: int = 0,
    verbose: int = 0,
    explain: bool = False,
    tune_threshold: bool | str = False,
    text_features: Optional[str] = "auto",
    embedding_model: Optional[str] = None,
) -> TrainedModel:
    """Train one algorithm on Ray and return the best model.

    X             array, sparse matrix, DataFrame, list of rows/dicts/strings,
                  ray.data.Dataset, or a Parquet/CSV/JSON path (SPEC D-1)
    y / target    labels, or the label column name(s) inside X. Several columns, a 0/1
                  matrix, or a list of label lists means multi-label (SPEC C-1)
    params        fixed hyperparameters (merged over the algorithm defaults)
    tune_options  set to run a hyperparameter search; omit for a single fit
    metric        metric that picks the best trial (tune_options.metric wins). Default:
                  rmse / f1_macro
    device        "auto" (GPU if present), "gpu" (require), "cpu" (SPEC H-2)
    column_types  override inferred column types, e.g. {"review": "text"}
    id_columns    row-id columns to leave out of the features; None = detect (SPEC D-8)
    cv            "auto" (5 folds up to 50k rows, else holdout), N folds, or 0 = holdout
    groups        column name or array: rows of one group stay in the same fold
    times         column name or array of dates or numbers: every model is tested on rows
                  later than those it trained on (SPEC V-7)
    feature_engineering  engineered features (SPEC F): True, False, or a dict of groups,
                  e.g. {"sums": True, "ordinal_skip": ["Grade"]}
    target_transform  regression: "log" trains on log(1 + y) and predicts back in target
                  units; "none"; "auto" (default) = "log" when metric is rmsle (SPEC Y)
    distributed   force (True) or forbid (False) the Ray Train tier; None = by size
    explain       also compute SHAP feature importance (SPEC X); off by default
    tune_threshold  classification: tune the decision cutoff(s) on out-of-fold
                  predictions (SPEC K). True = for the training metric (f1_macro when that
                  metric ignores the cutoff), or a metric name. Off by default
    text_features free-text columns as "tfidf" (D-3), "embeddings" (sentence embeddings),
                  or "both" (SPEC N-1). "auto" = tfidf here; auto_train chooses on held-out
                  data (N-2)
    embedding_model  sentence-embedding model for text_features (default bge-small-en-v1.5)
    final         the model returned after cross-validation (SPEC V-5, V-6): "refit" (default)
                  trains the best configuration once more on all rows; "bag" keeps the k
                  fold models and averages their predictions. "bag" needs CV; with a
                  holdout it falls back to "refit"
    """
    paradigm = Paradigm.parse(paradigm)
    if final not in FINAL_MODES:
        raise ValueError(f"Unknown final {final!r}; options: {FINAL_MODES}")
    spec = REGISTRY.get(paradigm, algorithm)
    spec.build()  # fail fast on a missing optional dependency, before starting Ray
    policy = device_policy(device)
    params = dict(params or {})
    if tune_threshold and paradigm != Paradigm.CLASSIFICATION:
        raise ValueError("tune_threshold is for classification only (SPEC K-1)")
    check_times(times, groups, validation_data)

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, log_to_driver=verbose > 0)
    gpus_in_cluster = cluster_gpus()
    if policy == "gpu" and gpus_in_cluster == 0:
        raise RuntimeError("device='gpu' was requested but the Ray cluster has no GPUs")
    use_gpu = policy != "cpu" and gpus_in_cluster > 0 and bool(spec.gpu and spec.gpu.installed)

    # ---- pick the tier (SPEC D-6) -------------------------------------------
    go_distributed = distributed
    if go_distributed is None:
        go_distributed = _is_distributed_input(X) or _nbytes(X) > memory_limit_bytes
    if go_distributed:
        from .distributed import train_distributed

        if tune_options is not None and tune_options.num_samples > 1:
            raise NotImplementedError("Hyperparameter search on the distributed tier is not built yet")
        if times is not None:
            raise NotImplementedError("Validation by time (times) is not built for the distributed tier yet")
        if target_transform == "log":
            raise NotImplementedError("target_transform='log' is not built for the distributed tier yet")
        model = train_distributed(
            spec, X, y, target=target, params=params, use_gpu=use_gpu, policy=policy,
            column_types=column_types, validation_size=validation_size, num_workers=num_workers,
            storage_path=storage_path, random_state=random_state, id_columns=id_columns,
        )
        if tune_threshold:  # no out-of-fold predictions on this tier yet (SPEC K-7)
            from .threshold import tune_model

            tune_model(model, None, "auto" if tune_threshold is True else str(tune_threshold))
        return add_importance(model, X, target) if explain else model

    if target is not None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("target= needs X to be a DataFrame (or a Ray Dataset / file path)")
        cols = [target] if isinstance(target, str) else list(target)
        X, y = X.drop(columns=cols), (X[cols[0]] if len(cols) == 1 else X[cols])
    if y is None:
        raise ValueError(f"{paradigm.value} needs labels: pass y=... or target='column'")
    target_names = ([target] if isinstance(target, str) else list(target)) if target is not None else (
        [str(y.name)] if isinstance(y, pd.Series) and y.name is not None else
        [str(c) for c in y.columns] if isinstance(y, pd.DataFrame) else None)

    profile = None
    if paradigm == Paradigm.REGRESSION:  # SPEC G-1
        from ..core.targets import profile_regression_target

        profile = profile_regression_target(y)
        check_loss_fits(spec, profile)
    metric = (tune_options.metric if tune_options else None) or metric or DEFAULT_METRIC[paradigm]
    check_metric(paradigm, metric, profile, y)
    transform = resolve_target_transform(paradigm, target_transform, metric, profile)

    from ..data import detect_id_columns

    group_values, time_values = groups_from(X, groups), times_from(X, times)
    ids = list(id_columns) if id_columns is not None else detect_id_columns(X)
    if not isinstance(X, pd.DataFrame):
        ids = []
    # Id columns stay in X: the model drops them as features and derives group
    # features from them (SPEC D-8, F-3).

    threshold_metric = None
    if tune_threshold and refit:
        from ..core.targets import TargetEncoder
        from .threshold import resolve_metric

        threshold_metric = resolve_metric(TargetEncoder().fit(y, paradigm.value).task_, tune_threshold,
                                          metric)

    n_folds = 0 if validation_data is not None else resolve_cv(cv, _rows(X))
    if n_folds:
        from ..core.targets import TargetEncoder

        splits = make_time_splits(paradigm, y, time_values, n_folds) if time_values is not None else \
            make_splits(paradigm, y, n_folds, group_values, random_state)
        data = {"X": X, "y": y, "splits": splits,
                "encoder": TargetEncoder().fit(y, paradigm.value)}
        validation = {"scheme": "cv", "folds": n_folds, "grouped": group_values is not None}
        # Ordered by time the first fold models saw little data, so their average is no final model
        bag = final == "bag" and time_values is None
        data["keep_folds"] = bag
    elif validation_data is not None:
        X_tr, y_tr = X, y
        X_val, y_val = validation_data
    elif time_values is not None:
        tr, va = time_holdout(paradigm, y, time_values, validation_size)
        X_tr, X_val, y_tr, y_val = take(X, tr), take(X, va), take(y, tr), take(y, va)
    else:
        stratify = y if paradigm == Paradigm.CLASSIFICATION and _can_stratify(y) else None
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=validation_size, random_state=random_state, stratify=stratify
        )

    if not n_folds:
        data = {"X_train": X_tr, "y_train": y_tr, "X_val": X_val, "y_val": y_val}
        validation = {"scheme": "validation_data" if validation_data is not None else "holdout",
                      "size": None if validation_data is not None else validation_size}
        bag = False
    if time_values is not None:
        from ..core.targets import TargetEncoder

        data.update(ordered=True, encoder=TargetEncoder().fit(y, paradigm.value))
        validation["ordered_by"] = times if isinstance(times, str) else getattr(times, "name", None) or "times"

    data["extra"] = extra_metrics(paradigm, profile, metric)  # SPEC G-4
    opts = tune_options or TuneOptions(num_samples=1)
    mode = METRIC_MODES[metric]
    gpus_per_trial = opts.gpus_per_trial if opts.gpus_per_trial is not None else (1 if use_gpu else 0)
    build_opts = {"device": policy if gpus_per_trial else "cpu", "column_types": column_types,
                  "id_columns": ids, "feature_engineering": feature_engineering,
                  "target_transform": transform,
                  **text_build_opts(X, text_features, embedding_model, column_types)}

    space = dict(params)
    if tune_options is not None:
        search = opts.search_space if opts.search_space is not None else (
            spec.search_space() if spec.search_space else {}
        )
        space = {**search, **params}  # fixed params win over the search space

    search_alg = None
    if tune_options is not None and space != dict(params) and "search_alg" not in opts.extra:
        search_alg = make_search_alg(opts.search, space, {**spec.default_params, **params},
                                     metric, mode, random_state)

    trainable = tune.with_resources(
        tune.with_parameters(
            _trial, spec=spec, build_opts=build_opts, data=data,
        ),
        {"cpu": trial_cpus(spec, opts.cpus_per_trial, single=tune_options is None),
         "gpu": gpus_per_trial},
    )
    tuner = tune.Tuner(
        trainable,
        param_space=space,
        tune_config=tune.TuneConfig(
            metric=metric, mode=mode,
            # nothing to search (a pretrained model, SPEC M-2): one trial, not N identical ones
            num_samples=opts.num_samples if space != dict(params) or tune_options is None else 1,
            max_concurrent_trials=opts.max_concurrent_trials,
            time_budget_s=opts.time_budget_s, search_alg=search_alg, **opts.extra,
        ),
        run_config=tune.RunConfig(
            name=f"mw-{paradigm.value}-{algorithm}", storage_path=storage_path, verbose=verbose,
        ),
    )
    patch_tune_snapshot_race()  # SPEC T-6: Windows snapshot lock
    results = tuner.fit()
    errors = [r.error for r in results if r.error]
    if len(errors) == len(results):
        raise RuntimeError(f"All {len(results)} trials failed; first error: {errors[0]}")

    best = results.get_best_result(metric=metric, mode=mode)
    trials = [{"config": r.config, "metrics": _metric_keys(r.metrics)}
              for r in results if not r.error and r.metrics]
    metrics = _metric_keys(best.metrics)
    oof = None
    if n_folds and best.checkpoint:
        with best.checkpoint.as_directory() as ckpt:
            oof = np.load(Path(ckpt) / OOF_FILE)
        if time_values is not None:
            latest = latest_scores(paradigm, y, time_values, n_folds, oof, data["extra"])
            validation["latest"] = {k: v for k, v in latest.items() if k in metrics}
    if final == "bag":
        validation["final"] = "bag" if bag else "refit"
        if not bag:
            validation["final_note"] = (
                "bag would average models that never saw the latest rows; refit on all rows instead" if n_folds else
                "bag needs cross-validation; refit on all rows instead")
    if bag:  # SPEC V-6: average the fold models, no refit
        from ..core.targets import TargetEncoder
        from .ensemble import FoldBagEstimator

        with best.checkpoint.as_directory() as ckpt:
            fold_dirs = sorted((Path(ckpt) / FOLDS_DIR).iterdir(), key=lambda p: int(p.name))
            members = [Estimator.load(d) for d in fold_dirs]
        estimator = FoldBagEstimator(members, algorithm, TargetEncoder().fit(y, paradigm.value))
    elif refit:
        X_all, y_all = (X, y) if n_folds else (_concat(X_tr, X_val), _concat(y_tr, y_val))
        estimator = cloudpickle.loads(ray.get(
            _refit.options(num_gpus=gpus_per_trial,
                           num_cpus=trial_cpus(spec, opts.cpus_per_trial, single=True)).remote(
                spec, best.config, build_opts, X_all, y_all
            )
        ))
    else:
        estimator = Estimator.load(best.checkpoint.to_directory())

    model = TrainedModel(
        paradigm=paradigm, algorithm=algorithm, estimator=estimator,
        params={**spec.default_params, **best.config}, metrics=metrics, trials=trials,
        checkpoint_path=best.checkpoint.path if best.checkpoint else None, tier="in-memory",
        target=target_names, id_columns=ids if isinstance(X, pd.DataFrame) else [],
        validation=validation, oof=oof,
        target_profile=None if profile is None else {**profile, "selection_metric": metric,
                                                     "target_transform": transform or "none"},
    )
    if threshold_metric is not None:
        from .threshold import tune_model

        tune_model(model, y, threshold_metric[0], note=threshold_metric[1], random_state=random_state)
    if explain and refit:
        add_importance(model, X, None)
    return model


SEARCHES = ("auto", "tpe", "random")


def resolve_search(search: str) -> str:
    """SPEC T-7: "tpe" or "random"."""
    if search not in SEARCHES:
        raise ValueError(f"Unknown search {search!r}; options: {SEARCHES}")
    if search == "auto":
        import importlib.util

        return "tpe" if importlib.util.find_spec("optuna") is not None else "random"
    return search


def seed_point(space: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """SPEC T-7: the first configuration a search evaluates. For each searched setting:
    the algorithm's default when it lies in the searched range, else the middle of the
    range (geometric middle on a log scale) or the first choice."""
    from ray.tune.search.sample import Categorical, Domain, Float, Integer

    point = {}
    for key, dom in space.items():
        if not isinstance(dom, Domain):
            continue
        d = defaults.get(key, None)
        if isinstance(dom, Categorical):
            point[key] = d if key in defaults and d in dom.categories else dom.categories[0]
        elif isinstance(dom, (Float, Integer)):
            lo, hi = dom.lower, dom.upper
            top = hi - 1 if isinstance(dom, Integer) else hi  # randint excludes its upper bound
            ok = isinstance(d, (int, float)) and not isinstance(d, bool) and lo <= d <= top
            if ok:
                point[key] = int(d) if isinstance(dom, Integer) else float(d)
            else:
                log = type(dom.get_sampler()).__name__ == "LogUniform"
                mid = float(np.sqrt(lo * top)) if log and lo > 0 else (lo + top) / 2
                point[key] = int(round(mid)) if isinstance(dom, Integer) else mid
        else:  # an unknown domain: let the search sample it, so no seed point
            return {}
    return point


def make_search_alg(search: str, space: dict[str, Any], defaults: dict[str, Any], metric: str,
                    mode: str, random_state: int = 0):
    """Ray Tune search algorithm for SPEC T-7: Optuna TPE or random sampling, both starting
    from the default settings."""
    kind = resolve_search(search)
    point = seed_point(space, defaults)
    points = [point] if point else None
    if kind == "tpe":
        import optuna
        from ray.tune.search.optuna import OptunaSearch

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        return OptunaSearch(points_to_evaluate=points, seed=random_state)  # metric/mode: TuneConfig
    from ray.tune.search.basic_variant import BasicVariantGenerator

    return BasicVariantGenerator(points_to_evaluate=points, random_state=random_state)


def text_build_opts(X, text_features: Optional[str], embedding_model: Optional[str],
                    column_types: Optional[dict] = None) -> dict:
    """Estimator options for SPEC N-1, plus the pre-computed embeddings of every training
    text (N-3) in the Ray object store, so workers never re-encode them."""
    from ..text.embed import default_model, frame_texts, prime, resolve_text_features

    tf = resolve_text_features(text_features)
    if tf in ("auto", "tfidf"):
        return {}
    model = embedding_model or default_model()
    out = {"text_features": tf, "embedding_model": model}
    if isinstance(X, pd.DataFrame):
        from ..data import infer_schema

        snapshot = prime(frame_texts(X, infer_schema(X, column_types)), model)
        if snapshot:
            out["text_cache"] = ray.put(snapshot)
    return out


def check_metric(paradigm: Paradigm, metric: str, profile: Optional[dict] = None, y=None) -> None:
    """Refuse an unknown metric, or one that cannot apply, before any training."""
    if metric not in METRIC_MODES:
        raise ValueError(f"Unknown metric {metric!r}; options: {sorted(METRIC_MODES)}")
    if (metric in REGRESSION_METRICS) != (paradigm == Paradigm.REGRESSION):
        fits = [m for m in METRIC_MODES if (m in REGRESSION_METRICS) == (paradigm == Paradigm.REGRESSION)]
        raise ValueError(f"{metric} is not for {paradigm.value}; options: {', '.join(fits)}")
    if metric == "f1" and y is not None:  # F1 of the second class: binary targets only
        from ..core.targets import TargetEncoder

        task = TargetEncoder().fit(y, paradigm.value).task_ if paradigm == Paradigm.CLASSIFICATION \
            else "regression"
        if task != "binary":
            raise ValueError(f"f1 is for binary targets (this one is {task}); use f1_macro")

    if metric in NON_NEGATIVE_METRICS and (paradigm != Paradigm.REGRESSION or (
            profile and profile.get("min", 0) < 0)):
        raise ValueError(f"{metric} needs a regression target with no negative values")


TARGET_TRANSFORMS = ("auto", "log", "none")


def resolve_target_transform(paradigm: Paradigm, transform: Optional[str], metric: str,
                             profile: Optional[dict] = None) -> Optional[str]:
    """SPEC Y-1: "log" or None. "auto" means log exactly when the metric is rmsle, since
    a model trained on log(1 + y) with squared error minimises rmsle directly."""
    transform = "none" if transform in (None, False) else str(transform)
    if transform not in TARGET_TRANSFORMS:
        raise ValueError(f"Unknown target_transform {transform!r}; options: {TARGET_TRANSFORMS}")
    if transform == "auto":
        transform = "log" if paradigm == Paradigm.REGRESSION and metric == "rmsle" else "none"
    if transform == "none":
        return None
    if paradigm != Paradigm.REGRESSION:
        raise ValueError("target_transform is for regression targets only")
    if profile and profile.get("min", 0) < 0:
        raise ValueError("target_transform='log' needs a target with no negative values "
                         f"(the smallest is {profile['min']:g})")
    return transform


def check_loss_fits(spec: AlgorithmSpec, profile: Optional[dict]) -> None:
    """SPEC G-2: a Tweedie loss needs a target with no negative values."""
    if spec.loss == "tweedie" and profile and profile.get("min", 0) < 0:
        raise ValueError(f"{spec.name} uses a Tweedie loss, which needs a target with no "
                         f"negative values (the smallest is {profile['min']:g})")


def add_importance(model: TrainedModel, X, target=None) -> TrainedModel:
    """SPEC X-5: global SHAP importance on the training features (a sample for big data)."""
    from ..explain import IMPORTANCE_ROWS, require_shap

    require_shap()
    if _is_distributed_input(X):
        from .distributed import read_any

        X = read_any(X).limit(IMPORTANCE_ROWS * 5).to_pandas()
    if target is not None and isinstance(X, pd.DataFrame):
        X = X.drop(columns=[target] if isinstance(target, str) else list(target), errors="ignore")
    model.compute_importance(X)
    return model


def compare(
    paradigm: str | Paradigm, X, y=None, algorithms: Optional[list[str]] = None, *,
    metric: Optional[str] = None, **train_kwargs: Any,
) -> pd.DataFrame:
    """Train several algorithms and return a leaderboard (one row per algorithm)."""
    paradigm = Paradigm.parse(paradigm)
    names = algorithms or [s.name for s in REGISTRY.list(paradigm, available_only=True)]
    train_kwargs.setdefault("refit", False)
    rows = []
    for name in names:
        try:
            m = train(paradigm, name, X, y, **train_kwargs)
            rows.append({"algorithm": name, **m.metrics, "device": m.estimator.device_used_})
        except Exception as exc:  # keep the leaderboard going
            rows.append({"algorithm": name, "error": str(exc)[:200]})
    df = pd.DataFrame(rows)
    metric = metric or (train_kwargs.get("tune_options") or TuneOptions()).metric or DEFAULT_METRIC[paradigm]
    if metric in df:
        df = df.sort_values(metric, ascending=METRIC_MODES[metric] == "min")
    return df.reset_index(drop=True)


def check_times(times, groups, validation_data) -> None:
    if times is None:
        return
    if groups is not None:
        raise ValueError("Give either times or groups, not both: choose the one that matches how the model will "
                         "be used (SPEC V-7)")
    if validation_data is not None:
        raise ValueError("times decides which rows validate, so it cannot go together with validation_data")


def _can_stratify(y) -> bool:
    from ..core.targets import is_multilabel

    if is_multilabel(y):
        return False
    counts = pd.Series(np.asarray(y).ravel()).value_counts()
    return len(counts) > 1 and counts.min() >= 2


def _concat(a, b):
    if isinstance(a, (pd.DataFrame, pd.Series)):
        return pd.concat([a, b])
    if sp.issparse(a):
        return sp.vstack([a, b]).tocsr()
    if isinstance(a, list):
        return list(a) + list(b)
    return np.concatenate([np.asarray(a), np.asarray(b)])
