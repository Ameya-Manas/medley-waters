"""The common estimator interface every algorithm implements.

Every algorithm, whatever library it comes from, is wrapped as an ``Estimator``
with the same small surface: ``fit``, ``predict``, optional ``predict_proba``,
``save`` and ``load``. Ray training and Ray Serve only talk to this interface,
so adding a new algorithm never touches the Ray code.

``SklearnStyleEstimator`` adds the cross-cutting rules from SPEC.md:
raw data in any format (D-1), automatic preprocessing (D-3), any label type
(D-4), and GPU-when-present with CPU fallback (H-2, H-4).
"""
from __future__ import annotations

import abc
import importlib
import inspect
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import cloudpickle
import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:
    from .registry import AlgorithmSpec

log = logging.getLogger("medley_waters")
MODEL_FILE = "model.pkl"


class Estimator(abc.ABC):
    """Minimal, library-agnostic estimator contract."""

    feature_names_: Optional[list[str]] = None
    schema_: Optional[dict[str, str]] = None
    device_used_: str = "cpu"
    device_note_: Optional[str] = None

    def __init__(self, **params: Any) -> None:
        self.params = params

    @abc.abstractmethod
    def fit(self, X, y=None) -> "Estimator": ...

    @abc.abstractmethod
    def predict(self, X) -> np.ndarray: ...

    def predict_proba(self, X) -> np.ndarray:  # classification only
        raise NotImplementedError(f"{type(self).__name__} does not support predict_proba")

    @property
    def supports_proba(self) -> bool:
        return False

    classes_ = None

    # Persistence: one directory per model, so it maps 1:1 to a Ray checkpoint.
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / MODEL_FILE, "wb") as f:
            cloudpickle.dump(self, f)
        return directory

    @staticmethod
    def load(directory: str | Path) -> "Estimator":
        with open(Path(directory) / MODEL_FILE, "rb") as f:
            return cloudpickle.load(f)


def import_path(path: str) -> Any:
    module_name, attr = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attr)


def _accepted(cls: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Drop params a class does not accept (e.g. sklearn-only args passed to cuML)."""
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return params
    if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        return params
    return {k: v for k, v in params.items() if k in sig.parameters}


class SklearnStyleEstimator(Estimator):
    """Preprocessing + any scikit-learn style model.

    Covers scikit-learn, XGBoost, LightGBM, CatBoost, cuML and most tabular
    deep-learning libraries (which ship sklearn-compatible wrappers).
    """

    def __init__(
        self,
        spec: "AlgorithmSpec",
        factory: str | Callable[..., Any],
        *,
        device: str = "auto",
        column_types: Optional[dict[str, str]] = None,
        preprocess: bool = True,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        self.paradigm = spec.paradigm.value
        self.needs_scaling = spec.needs_scaling
        self.accepts_sparse = spec.accepts_sparse
        self.gpu = spec.gpu
        self.factory = factory
        self.device = device
        self.column_types = column_types
        self.preprocess = preprocess
        self.model_ = None
        self.prep_ = None
        self.labels_ = None

    # ---- data ---------------------------------------------------------------
    def _transform(self, X, fitting: bool = False):
        from ..data import build_preprocessor, infer_schema, to_frame

        X = to_frame(X, None if fitting else self.feature_names_)
        if sp.issparse(X):
            if not self.accepts_sparse:
                X = X.toarray()
            return X
        if fitting:
            self.feature_names_ = list(X.columns)
            self.schema_ = infer_schema(X, self.column_types)
            if not self.preprocess:
                return X
            self.prep_ = build_preprocessor(
                self.schema_, needs_scaling=self.needs_scaling, accepts_sparse=self.accepts_sparse
            )
            return self.prep_.fit_transform(X)
        return self.prep_.transform(X) if self.prep_ is not None else X

    def _encode_y(self, y):
        y = np.asarray(y).ravel()
        if self.paradigm != "classification":
            return y.astype("float64")
        self.labels_, codes = np.unique(y, return_inverse=True)
        return codes

    # ---- device -------------------------------------------------------------
    def _resolve_device(self) -> str:
        from ..devices import device_policy, gpu_available_here

        policy = device_policy(self.device)
        if policy == "cpu":
            return "cpu"
        here = gpu_available_here()
        if policy == "gpu" and not here:
            raise RuntimeError("device='gpu' was requested but no GPU is available to this process")
        if not here:
            return "cpu"
        if self.gpu is None or not self.gpu.installed:
            msg = "GPU available but this algorithm has no GPU implementation installed"
            if policy == "gpu":
                raise RuntimeError(msg)
            self.device_note_ = msg
            return "cpu"
        return "gpu"

    def _make(self, device: str):
        if device == "gpu" and self.gpu.factory:
            cls = import_path(self.gpu.factory)
            return cls(**_accepted(cls, {**self.params, **self.gpu.params}))
        cls = import_path(self.factory) if isinstance(self.factory, str) else self.factory
        params = {**self.params, **(self.gpu.params if device == "gpu" else {})}
        return cls(**params)

    # ---- estimator API ------------------------------------------------------
    def fit(self, X, y=None) -> "SklearnStyleEstimator":
        Xt = self._transform(X, fitting=True)
        yt = self._encode_y(y) if y is not None else None
        device = self._resolve_device()
        if device == "gpu":
            try:
                self.model_ = self._make("gpu")
                self.model_.fit(Xt, yt)
                self.device_used_ = "gpu"
                return self
            except Exception as exc:  # SPEC H-4: never fail only because of the GPU
                if self.device == "gpu" and _strict_gpu():
                    raise
                self.device_note_ = f"GPU fit failed, fell back to CPU: {exc}"[:300]
                log.warning(self.device_note_)
        self.model_ = self._make("cpu")
        self.model_.fit(Xt, yt)
        self.device_used_ = "cpu"
        return self

    def predict(self, X) -> np.ndarray:
        pred = np.asarray(self.model_.predict(self._transform(X)))
        if self.paradigm == "classification":
            pred = pred.ravel()
            if pred.dtype.kind == "f":
                pred = pred.astype(int)
            return self.labels_[pred]
        return pred.ravel()

    @property
    def supports_proba(self) -> bool:
        return self.paradigm == "classification" and hasattr(self.model_, "predict_proba")

    def predict_proba(self, X) -> np.ndarray:
        if not self.supports_proba:
            return super().predict_proba(X)
        return np.asarray(self.model_.predict_proba(self._transform(X)))

    @property
    def classes_(self):
        return self.labels_


def _strict_gpu() -> bool:
    import os

    return os.environ.get("MW_STRICT_GPU", "0") == "1"
