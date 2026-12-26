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
import pandas as pd
import scipy.sparse as sp

if TYPE_CHECKING:
    from .registry import AlgorithmSpec

log = logging.getLogger("medley_waters")
MODEL_FILE = "model.pkl"
DEFAULT_MAX_ROUNDS = 5000  # SPEC B-1: the most boosting rounds early stopping may reach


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
        id_columns: Optional[list[str]] = None,
        feature_engineering: Any = True,
        target_transform: Optional[str] = None,
        text_features: str = "tfidf",
        embedding_model: Optional[str] = None,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        self.paradigm = spec.paradigm.value
        self.needs_scaling = spec.needs_scaling
        self.accepts_sparse = spec.accepts_sparse
        self.gpu = spec.gpu
        self.native_multilabel = spec.native_multilabel
        self.factory = factory
        self.device = device
        self.column_types = column_types
        self.preprocess = preprocess
        self.id_columns = list(id_columns or [])
        self.feature_engineering = feature_engineering
        self.target_transform = target_transform  # "log": train on log1p(y) (SPEC Y)
        # SPEC N-1: "tfidf" (D-3), "embeddings" or "both"; "auto" is resolved by auto_train
        self.text_features = "tfidf" if text_features in (None, "auto") else text_features
        self.embedding_model = embedding_model
        # SPEC B-1: early stopping for gradient-boosted trees. Taken out of the params, which
        # go to the library's constructor.
        self.es_library = getattr(spec, "early_stopping", "") or ""
        self.early_stopping = bool(self.params.pop("early_stopping", True)) if self.es_library else False
        self.max_rounds = int(self.params.pop("max_rounds", DEFAULT_MAX_ROUNDS)) if self.es_library else None
        self.best_rounds_ = None
        self.native_categorical = bool(getattr(spec, "native_categorical", False))  # SPEC B-3
        self.cat_features_: list[int] = []
        self.builder_ = None
        self.model_ = None
        self.prep_ = None
        self.labels_ = None
        self.target_ = None
        self.y_limits_ = None

    # ---- data ---------------------------------------------------------------
    def _transform(self, X, fitting: bool = False, y=None):
        from ..data import build_preprocessor, infer_schema, to_frame
        from ..data.features import FeatureBuilder

        ids = getattr(self, "id_columns", [])
        if fitting:
            X = to_frame(X)
        else:
            if isinstance(X, pd.DataFrame) or (isinstance(X, list) and X and isinstance(X[0], dict)):
                X = to_frame(X)
                for c in ids:  # id columns are optional when predicting (SPEC F-3)
                    if c not in X.columns:
                        X[c] = np.nan
            X = to_frame(X, self.feature_names_)
        if sp.issparse(X):
            if not self.accepts_sparse:
                X = X.toarray()
            return X
        if fitting:
            self.feature_names_ = list(X.columns)
            self.builder_ = FeatureBuilder.from_options(
                ids, getattr(self, "feature_engineering", True)).fit(X)
        if getattr(self, "builder_", None) is not None:
            X = self.builder_.transform(X)
        if fitting:
            self.schema_ = infer_schema(X, self.column_types)
            if not self.preprocess:
                return X
            from ..data.features import feature_options, group_applies

            fe = feature_options(getattr(self, "feature_engineering", True))
            skew = fe["skew"]
            native = getattr(self, "native_categorical", False)
            self.prep_ = build_preprocessor(
                self.schema_, needs_scaling=self.needs_scaling, accepts_sparse=self.accepts_sparse,
                skew_fix=skew, text_features=getattr(self, "text_features", "tfidf"),
                embedding_model=getattr(self, "embedding_model", None),
                native_categorical=native, task=self.task if y is not None else None,
                arithmetic=y is not None and group_applies(fe["arithmetic"], self.needs_scaling),
                target_encoding=y is not None and group_applies(fe["target_encoding"],
                                                                self.needs_scaling),
                group_stats=y is not None and group_applies(fe["group_stats"], self.needs_scaling),
                limit_extremes=fe["limits"],
            )
            out = self.prep_.fit_transform(X, y) if y is not None else self.prep_.fit_transform(X)
            self.cat_features_ = []
            if native and "categorical" in getattr(self.prep_, "output_indices_", {}):
                sl = self.prep_.output_indices_["categorical"]
                self.cat_features_ = list(range(sl.start, sl.stop))
            return self._native_frame(out)
        return self._native_frame(self.prep_.transform(X)) if self.prep_ is not None else X

    def _native_frame(self, Xt):
        """SPEC B-3: categories as strings and every other feature as a float, in a
        DataFrame, so CatBoost encodes the categories itself."""
        cats = getattr(self, "cat_features_", None)
        if not cats:
            return Xt
        df = pd.DataFrame(np.asarray(Xt, dtype=object))
        df.columns = [f"f{i}" for i in range(df.shape[1])]
        cat_cols = set(cats)
        for i, c in enumerate(df.columns):
            df[c] = df[c].astype(str) if i in cat_cols else pd.to_numeric(df[c], errors="coerce")
        return df

    def _encode_y(self, y):
        from .targets import TargetEncoder

        self.target_ = TargetEncoder().fit(y, self.paradigm)
        self.labels_ = self.target_.classes_
        yt = self.target_.transform(y)
        if self.log_target:
            yt = forward_target(yt, "log")
        return yt

    def _target_limits(self, y):
        """SPEC D-3c: only for models that extrapolate; trees cannot leave the range."""
        from ..data.features import feature_options
        from ..data.limits import target_limits

        if y is None or self.paradigm != "regression" or not self.needs_scaling:
            return None
        if not feature_options(getattr(self, "feature_engineering", True))["limits"]:
            return None
        return target_limits(y)

    @property
    def log_target(self) -> bool:
        return getattr(self, "target_transform", None) == "log" and self.paradigm == "regression"

    @property
    def task(self) -> Optional[str]:
        return self.target_.task_ if self.target_ is not None else None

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

    def _make(self, device: str, overrides: Optional[dict[str, Any]] = None):
        extra = dict(overrides or {})
        if getattr(self, "cat_features_", None):
            extra.setdefault("cat_features", list(self.cat_features_))
        if device == "gpu" and self.gpu.factory:
            cls = import_path(self.gpu.factory)
            return self._wrap(cls(**_accepted(cls, {**self.params, **self.gpu.params, **extra})))
        cls = import_path(self.factory) if isinstance(self.factory, str) else self.factory
        params = {**self.params, **(self.gpu.params if device == "gpu" else {}), **extra}
        return self._wrap(cls(**params))

    def _fit_on(self, device: str, Xt, yt):
        """Build and fit the library model on one device. Gradient-boosted trees choose
        their number of rounds by early stopping (SPEC B-1)."""
        if yt is not None and getattr(self, "early_stopping", False):
            from ..algorithms.boosting import fit_with_early_stopping, can_early_stop

            if can_early_stop(self, yt):
                return fit_with_early_stopping(self, device, Xt, yt)
        model = self._make(device)
        model.fit(Xt, yt)
        return model

    def _wrap(self, model):
        """SPEC C-2: one model per label for algorithms without native multi-label."""
        if self.task == "multilabel" and not self.native_multilabel:
            from sklearn.multioutput import MultiOutputClassifier

            return MultiOutputClassifier(model)
        return model

    # ---- estimator API ------------------------------------------------------
    def fit(self, X, y=None) -> "SklearnStyleEstimator":
        yt = self._encode_y(y) if y is not None else None
        self.y_limits_ = self._target_limits(y)
        # the labels reach preprocessing for the target-aware features (SPEC F-11..F-13)
        Xt = self._transform(X, fitting=True, y=yt)
        device = self._resolve_device()
        if device == "gpu":
            try:
                self.model_ = self._fit_on("gpu", Xt, yt)
                self.device_used_ = "gpu"
                return self
            except Exception as exc:  # SPEC H-4: never fail only because of the GPU
                if self.device == "gpu" and _strict_gpu():
                    raise
                self.device_note_ = f"GPU fit failed, fell back to CPU: {exc}"[:300]
                log.warning(self.device_note_)
        self.model_ = self._fit_on("cpu", Xt, yt)
        self.device_used_ = "cpu"
        return self

    def predict_encoded(self, X) -> np.ndarray:
        """Class codes, or a 0/1 indicator matrix for multi-label."""
        pred = np.asarray(self.model_.predict(self._transform(X)))
        if self.log_target:  # back from log1p units to the target's own (SPEC Y-2)
            pred = inverse_target(pred, "log")
        limits = getattr(self, "y_limits_", None)  # absent in models saved before D-3c
        if limits is not None:
            pred = np.clip(pred, *limits)
        if self.task == "multilabel":
            return pred.reshape(len(pred), -1).astype(int)
        pred = pred.ravel()
        return pred.astype(int) if pred.dtype.kind == "f" and self.paradigm == "classification" else pred

    def predict(self, X) -> np.ndarray:
        return self.target_.inverse(self.predict_encoded(X))

    @property
    def supports_proba(self) -> bool:
        return self.paradigm == "classification" and hasattr(self.model_, "predict_proba")

    def predict_proba(self, X) -> np.ndarray:
        if not self.supports_proba:
            return super().predict_proba(X)
        proba = self.model_.predict_proba(self._transform(X))
        if self.task == "multilabel":
            # SPEC C-3: one probability per label, shape (n_rows, n_labels)
            if isinstance(proba, list):
                proba = np.column_stack([p[:, -1] if p.ndim == 2 else p for p in proba])
            return np.asarray(proba)
        return np.asarray(proba)

    @property
    def classes_(self):
        return self.labels_


def forward_target(y, transform: Optional[str]):
    """SPEC Y-1: the values a model trains on. "log" is log(1 + y), for y >= 0."""
    y = np.asarray(y, dtype="float64")
    if transform != "log":
        return y
    if np.nanmin(y) < 0:
        raise ValueError("target_transform='log' needs a target with no negative values "
                         f"(the smallest is {np.nanmin(y):g})")
    return np.log1p(y)


def inverse_target(pred, transform: Optional[str]):
    pred = np.asarray(pred, dtype="float64")
    if transform != "log":
        return pred
    return np.expm1(np.clip(pred, -50, 700))


def _strict_gpu() -> bool:
    import os

    return os.environ.get("MW_STRICT_GPU", "0") == "1"
