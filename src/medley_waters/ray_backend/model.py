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
    versions: dict[str, str] = field(default_factory=_versions)

    @property
    def key(self) -> str:
        return f"{self.paradigm.value}/{self.algorithm}"

    def predict(self, X) -> np.ndarray:
        return self.estimator.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.estimator.predict_proba(X)

    @property
    def classes(self) -> Optional[list]:
        c = self.estimator.classes_
        return None if c is None else np.asarray(c).tolist()

    def info(self) -> dict[str, Any]:
        return _jsonable({
            "algorithm": self.key,
            "tier": self.tier,
            "task": getattr(self.estimator, "task", None),
            "params": self.params,
            "metrics": self.metrics,
            "features": self.estimator.feature_names_,
            "schema": self.estimator.schema_,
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
            versions=meta.get("versions", {}),
        )


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))
