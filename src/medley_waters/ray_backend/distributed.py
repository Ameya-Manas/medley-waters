"""Distributed tier (SPEC D-6): data that does not fit on one machine.

    files / ray.data.Dataset
        │ sample (≤100k rows) → infer schema, fit preprocessing, collect labels
        │ split train/valid
        │ map_batches(preprocess)  ── runs on every node, streaming
        ▼
    Ray Train XGBoostTrainer, N workers (GPU per worker when present)
        ▼
    Booster + preprocessing → TrainedModel (serves raw records like any other model)

XGBoost is the first distributed algorithm. LightGBM follows the same pattern.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import ray

from ..core import REGISTRY, AlgorithmSpec, Paradigm, SklearnStyleEstimator
from .metrics import evaluate
from .model import TrainedModel

LABEL = "__label__"
SAMPLE_ROWS = 100_000
EVAL_ROWS = 200_000
MODEL_FILENAME = "model.ubj"


def read_any(source: Any):
    """Path, glob, list of paths, DataFrame or Dataset -> ray.data.Dataset."""
    import ray.data as rd

    if isinstance(source, pd.DataFrame):
        return rd.from_pandas(source)
    if not isinstance(source, (str, Path, list)):
        return source  # already a Dataset
    first = str(source[0] if isinstance(source, list) else source).lower()
    if ".csv" in first:
        return rd.read_csv(source)
    if ".json" in first:
        return rd.read_json(source)
    return rd.read_parquet(source)


class XGBoostRayEstimator(SklearnStyleEstimator):
    """Preprocessing fitted on a sample + an XGBoost booster trained with Ray Train."""

    booster_ = None

    @property
    def task(self):
        if self.paradigm != "classification":
            return "regression"
        return "binary" if len(self.labels_) <= 2 else "multiclass"

    def prepare(self, sample: pd.DataFrame, labels: Optional[np.ndarray]) -> None:
        self.accepts_sparse = False  # map_batches emits dense columns
        self._transform(sample, fitting=True)
        self.labels_ = labels

    def transform_batch(self, batch: pd.DataFrame, target: str) -> pd.DataFrame:
        Xt = np.asarray(self._transform(batch.drop(columns=[target])), dtype="float32")
        out = pd.DataFrame(Xt, columns=[f"f{i}" for i in range(Xt.shape[1])])
        y = batch[target].to_numpy()
        out[LABEL] = np.searchsorted(self.labels_, y) if self.labels_ is not None else y.astype("float32")
        return out

    def xgb_params(self, use_gpu: bool) -> tuple[dict[str, Any], int]:
        p = dict(self.params)
        rounds = int(p.pop("n_estimators", 400))
        p.pop("n_jobs", None)
        if self.paradigm == "classification":
            if len(self.labels_) > 2:
                p.update(objective="multi:softprob", num_class=len(self.labels_), eval_metric="mlogloss")
            else:
                p.update(objective="binary:logistic", eval_metric="logloss")
        else:
            p.setdefault("objective", "reg:squarederror")
            p.setdefault("eval_metric", "rmse")
        if use_gpu:
            p["device"] = "cuda"
        return p, rounds

    def fit(self, X, y=None):
        raise NotImplementedError("Train through medley_waters.train(..., distributed=True)")

    def _raw_scores(self, X):
        import xgboost as xgb

        Xt = np.asarray(self._transform(X), dtype="float32")
        cols = [f"f{i}" for i in range(Xt.shape[1])]  # names the booster was trained with
        return self.booster_.predict(xgb.DMatrix(pd.DataFrame(Xt, columns=cols)))

    def predict(self, X) -> np.ndarray:
        s = self._raw_scores(X)
        if self.paradigm != "classification":
            return s.ravel()
        idx = s.argmax(axis=1) if s.ndim == 2 else (s > 0.5).astype(int)
        return self.labels_[idx]

    @property
    def supports_proba(self) -> bool:
        return self.paradigm == "classification"

    def predict_proba(self, X) -> np.ndarray:
        s = self._raw_scores(X)
        return s if s.ndim == 2 else np.column_stack([1 - s, s])


def _xgb_loop(config: dict[str, Any]) -> None:
    """Runs on every Ray Train worker. Reports once at the end: per-round reports
    cost about a second each and would dominate small and medium jobs."""
    import tempfile

    import xgboost as xgb
    from ray import train as rt

    def dmatrix(name):
        df = rt.get_dataset_shard(name).materialize().to_pandas()
        return xgb.DMatrix(df.drop(columns=[LABEL]), label=df[LABEL])

    dtrain, dvalid = dmatrix("train"), dmatrix("valid")
    history: dict = {}
    booster = xgb.train(
        config["params"], dtrain, num_boost_round=config["rounds"],
        evals=[(dtrain, "train"), (dvalid, "valid")], evals_result=history,
        early_stopping_rounds=config.get("early_stopping_rounds"), verbose_eval=False,
    )
    metrics = {f"{split}-{m}": float(v[-1]) for split, ms in history.items() for m, v in ms.items()}
    metrics["best_iteration"] = int(getattr(booster, "best_iteration", config["rounds"] - 1))
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = None
        if rt.get_context().get_world_rank() == 0:
            booster.save_model(f"{tmp}/{MODEL_FILENAME}")
            checkpoint = rt.Checkpoint.from_directory(tmp)
        rt.report(metrics, checkpoint=checkpoint)


def train_distributed(
    spec: AlgorithmSpec, X, y=None, *, target: Optional[str], params: dict, use_gpu: bool,
    policy: str, column_types, validation_size: float, num_workers: Optional[int],
    storage_path: Optional[str], random_state: int, id_columns: Optional[list[str]] = None,
) -> TrainedModel:
    if not spec.distributed:
        options = [s.name for s in REGISTRY.list(spec.paradigm) if s.distributed]
        raise ValueError(f"{spec.key} has no distributed tier yet. Distributed options: {options}")
    from ..core.targets import is_multilabel

    if not isinstance(target, (str, type(None))) or (y is not None and is_multilabel(y)):
        raise ValueError("The distributed tier supports binary and multi-class labels; "
                         "multi-label needs the in-memory tier for now (SPEC C-5)")
    if target is None:
        if y is None:
            raise ValueError("The distributed tier needs target='label_column'")
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X).rename(columns=str)
        X = X.assign(**{"__target__": np.asarray(y)})
        target = "__target__"

    from ray.train import RunConfig, ScalingConfig
    import xgboost as xgb
    from ray.train.xgboost import XGBoostTrainer

    ds = read_any(X)
    sample = ds.limit(SAMPLE_ROWS).to_pandas()
    labels = None
    if spec.paradigm == Paradigm.CLASSIFICATION:
        labels = np.array(sorted(ds.unique(target)))

    est = XGBoostRayEstimator(spec, "xgboost.XGBModel", device=policy, column_types=column_types, **{
        **spec.default_params, **params})
    from ..data import detect_id_columns

    features = sample.drop(columns=[target])
    ids = list(id_columns) if id_columns is not None else detect_id_columns(features)
    # Batches are reduced to the fitted feature names, so id columns are ignored later too.
    est.prepare(features.drop(columns=[c for c in ids if c in features.columns]), labels)

    train_raw, valid_raw = ds.train_test_split(validation_size, shuffle=True, seed=random_state)
    tf = lambda b: est.transform_batch(b, target)  # noqa: E731
    xgb_params, rounds = est.xgb_params(use_gpu)

    if num_workers is None:
        res = ray.cluster_resources()
        num_workers = max(1, int(res.get("GPU", 0)) if use_gpu else min(4, int(res.get("CPU", 2)) // 2))
    trainer = XGBoostTrainer(
        _xgb_loop,
        train_loop_config={"params": xgb_params, "rounds": rounds, "early_stopping_rounds": 50},
        scaling_config=ScalingConfig(num_workers=num_workers, use_gpu=use_gpu),
        datasets={"train": train_raw.map_batches(tf, batch_format="pandas"),
                  "valid": valid_raw.map_batches(tf, batch_format="pandas")},
        run_config=RunConfig(name=f"mw-dist-{spec.paradigm.value}-{spec.name}", storage_path=storage_path),
    )
    result = trainer.fit()
    est.booster_ = xgb.Booster()
    with result.checkpoint.as_directory() as ckpt:
        est.booster_.load_model(f"{ckpt}/{MODEL_FILENAME}")
    est.device_used_ = "gpu" if use_gpu else "cpu"

    val = valid_raw.limit(EVAL_ROWS).to_pandas()
    metrics = evaluate(spec.paradigm, est, val.drop(columns=[target]), val[target])
    return TrainedModel(
        paradigm=spec.paradigm, algorithm=spec.name, estimator=est,
        params={**spec.default_params, **params}, metrics=metrics,
        trials=[{"config": params, "metrics": metrics, "num_workers": num_workers}],
        checkpoint_path=result.checkpoint.path if result.checkpoint else None, tier="distributed",
        target=[target] if target != "__target__" else None, id_columns=ids,
        validation={"scheme": "holdout", "size": validation_size},
    )
