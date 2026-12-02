"""TrainedModel: what ``train`` returns and what ``serve`` deploys (SPEC T-5)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..core import Estimator, Paradigm

META_FILE = "medley_meta.json"
_VERSIONED = ("medley-waters", "ray", "scikit-learn", "xgboost", "lightgbm", "catboost", "numpy", "pandas")


def _versions() -> dict[str, str]:
    out = {}
    for pkg in _VERSIONED:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


@dataclass
class TrainedModel:
    paradigm: Paradigm
    algorithm: str
    estimator: Estimator
    params: dict[str, Any]
    metrics: dict[str, float]
    trials: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_path: Optional[str] = None
    tier: str = "in-memory"
    target: Optional[list[str]] = None  # label column name(s), for prediction output
    id_columns: list[str] = field(default_factory=list)  # SPEC D-8
    validation: Optional[dict[str, Any]] = None  # how metrics were measured (SPEC V-1)
    # Out-of-fold predictions from CV (SPEC V-4): kept in memory for ensembling, saved as oof.npy
    oof: Optional[np.ndarray] = field(default=None, repr=False)
    versions: dict[str, str] = field(default_factory=_versions)

    @property
    def key(self) -> str:
        return f"{self.paradigm.value}/{self.algorithm}"

    def predict(self, X) -> np.ndarray:
        return self.estimator.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.estimator.predict_proba(X)

    def predict_frame(self, df, *, keep: str | list[str] = "all", proba: bool = False,
                      label_sep: str = "|"):
        """Predictions as a table ready to save or submit (SPEC L-8).

        keep   "all" (default): every input column, then the prediction column(s)
               "ids": only the id columns; "none"; or a list of column names
               An input column with the target's name is replaced by the prediction.
        The prediction column is named after the training target and holds labels in
        their original type, so e.g. bool targets come back as True/False.
        """
        import pandas as pd

        df = df.reset_index(drop=True)
        pred = self.predict(df)
        out = pd.DataFrame(index=df.index)
        target = self.target or []
        if np.ndim(pred) == 2:  # multi-label indicators: one column per label
            for j, c in enumerate(self.classes):
                out[str(c)] = pred[:, j]
        elif pred.dtype == object and len(pred) and isinstance(pred[0], list):
            out[target[0] if len(target) == 1 else "prediction"] = [
                label_sep.join(map(str, p)) for p in pred]
        else:
            out[target[0] if len(target) == 1 else "prediction"] = pred
        if proba:
            P = np.asarray(self.predict_proba(df))
            if P.ndim == 2:
                for j, c in enumerate(self.classes):
                    out[f"proba_{c}"] = P[:, j]
        if keep == "all":
            cols = [c for c in df.columns if c not in out.columns]
        elif keep == "ids":
            cols = [c for c in self.id_columns if c in df.columns]
        elif keep == "none":
            cols = []
        else:
            cols = [c for c in keep if c in df.columns]
        return pd.concat([df[cols], out], axis=1)

    @property
    def classes(self) -> Optional[list]:
        c = self.estimator.classes_
        return None if c is None else np.asarray(c).tolist()

    def info(self) -> dict[str, Any]:
        return _jsonable({
            "algorithm": self.key,
            "tier": self.tier,
            "task": getattr(self.estimator, "task", None),
            "target": self.target,
            "id_columns": self.id_columns,
            "validation": self.validation,
            "ensemble": getattr(self.estimator, "summary", None),
            "params": self.params,
            "metrics": self.metrics,
            "features": self.estimator.feature_names_,
            "schema": self.estimator.schema_,
            "engineered_features": _engineered(self.estimator),
            "classes": self.classes,
            "supports_proba": self.estimator.supports_proba,
            "device_used": self.estimator.device_used_,
            "device_note": self.estimator.device_note_,
            "versions": self.versions,
        })

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        self.estimator.save(directory)
        meta = {**self.info(), "paradigm": self.paradigm.value, "name": self.algorithm,
                "trials": _jsonable(self.trials)}
        (directory / META_FILE).write_text(json.dumps(meta, indent=2))
        if self.oof is not None:
            np.save(directory / "oof.npy", self.oof)
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "TrainedModel":
        directory = Path(directory)
        meta = json.loads((directory / META_FILE).read_text())
        return cls(
            paradigm=Paradigm.parse(meta["paradigm"]), algorithm=meta["name"],
            estimator=Estimator.load(directory), params=meta["params"],
            metrics=meta["metrics"], trials=meta.get("trials", []),
            checkpoint_path=str(directory), tier=meta.get("tier", "in-memory"),
            target=meta.get("target"), id_columns=meta.get("id_columns") or [],
            validation=meta.get("validation"),
            oof=np.load(directory / "oof.npy") if (directory / "oof.npy").exists() else None,
            versions=meta.get("versions", {}),
        )


def _engineered(est) -> Optional[dict[str, Any]]:
    members = getattr(est, "members", None)
    builder = getattr(members[0] if members else est, "builder_", None)
    return builder.describe() if builder is not None else None


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))
