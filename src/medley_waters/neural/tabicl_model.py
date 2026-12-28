"""TabICL: a pretrained tabular foundation model (SPEC M-2).

TabICL (Inria, BSD-3-Clause code and weights) predicts by in-context learning: ``fit``
stores the training rows, and each prediction runs one forward pass of a transformer
pretrained on millions of synthetic tables, with the training rows as context. Nothing
is trained, so there are no hyperparameters to tune.

The checkpoint (about 100 MB) downloads once from Hugging Face into the local cache. A
saved model stores the training context but not the weights, which reload from that
cache (SPEC M-5).
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .common import device_on_load, torch_device, torch_threads

# SPEC M-6: the cache TabICL keeps of its training context, by rows x ensemble views.
# Measured on a CPU (3,000 Spaceship rows, 4 views): "kv" took about 800 MB and cut a
# 10-row prediction from 30 s to 0.15 s; "repr" took 230 MB and 3.7 s.
KV_CACHE_MAX = 20_000  # rows x views for the full key-value cache (~5,000 rows at 4 views)
REPR_CACHE_MAX = 80_000  # rows x views for the smaller representation cache
PREDICT_CHUNK = 500  # rows scored per forward pass when the context is cached


class TabICLModel:
    """scikit-learn style wrapper: picks the classifier or regressor from ``task``, and
    controls the device and threads the way every medley-waters model does (SPEC H)."""

    def __init__(self, n_estimators: Optional[int] = None, device: str = "cpu",
                 random_state: int = 0, task: Optional[str] = None,
                 checkpoint_version: Optional[str] = None, kv_cache: Any = "auto", **kwargs: Any):
        self.n_estimators = n_estimators
        self.kv_cache = kv_cache  # SPEC M-6: "auto", "kv", "repr" or False
        self.device = device
        self.random_state = random_state
        self.task = task
        self.checkpoint_version = checkpoint_version
        self.kwargs = kwargs
        self._model = None
        self._blob: Optional[bytes] = None

    def _views(self) -> int:
        # SPEC M-2: 4 ensemble views on a CPU (as accurate as 8 in our checks, half the time)
        if self.n_estimators:
            return int(self.n_estimators)
        return 8 if self.device in ("cuda", "gpu") else 4

    def fit(self, X, y):
        import torch
        from tabicl import TabICLClassifier, TabICLRegressor

        torch.set_num_threads(torch_threads())
        dev = torch_device(self.device)
        cls = TabICLRegressor if self.task == "regression" else TabICLClassifier
        opts = dict(self.kwargs)
        if dev.type == "cpu":  # SPEC M-6: one ensemble view at a time bounds CPU memory
            opts.setdefault("batch_size", 1)
        if self.checkpoint_version:
            opts["checkpoint_version"] = self.checkpoint_version
        # The cache is built at the first prediction instead (M-6), so it is never saved
        self._model = cls(n_estimators=self._views(), device=str(dev), kv_cache=False,
                          random_state=self.random_state, verbose=False, **opts)
        y = np.asarray(y)
        self._rows = len(y)
        self._model.fit(np.asarray(X, dtype="float32"),
                        y.astype("float64").ravel() if self.task == "regression" else y.ravel())
        if self.task != "regression":
            self.classes_ = self._model.classes_
        self._blob = None
        return self

    def _ensure_loaded(self):
        if self._model is not None:
            return
        if self._blob is None:
            raise RuntimeError("TabICLModel is not fitted")
        import pickle

        self.device = device_on_load(self.device)
        # The pickled TabICL estimator reloads its weights from the local cache on load,
        # onto the device it names; it was saved naming the CPU.
        self._model = pickle.loads(self._blob)
        if self.device == "cuda":
            self._model.device = "cuda"
            self._model._resolve_device()
            self._model.model_.to(self._model.device_)
            self._model._build_inference_config()

    def cache_mode(self) -> Optional[str]:
        """SPEC M-6: which context cache to keep ("kv", "repr") or None."""
        mode = getattr(self, "kv_cache", "auto")
        if mode in (False, None, "off", "none"):
            return None
        if mode in ("kv", "repr"):
            return mode
        if mode is True:
            return "kv"
        size = getattr(self, "_rows", 0) * self._views()
        return "kv" if size <= KV_CACHE_MAX else "repr" if size <= REPR_CACHE_MAX else None

    def _ensure_cache(self) -> None:
        """Build the context cache at the first prediction. Building it costs about one
        prediction's worth of work, so a single prediction costs the same and every later
        one (serving, batches) skips the training rows."""
        model = self._model
        if getattr(model, "model_kv_cache_", None) is not None or not hasattr(model, "_build_kv_cache"):
            return
        mode = self.cache_mode()
        most = getattr(getattr(model, "model_", None), "max_classes", None)
        if mode is None or self.task != "regression" and most and len(self.classes_) > most:
            return                                         # TabICL has no cache for more classes than it knows at once (10)
        model.cache_mode_ = mode
        model._build_kv_cache()

    def predict(self, X):
        import torch

        self._ensure_loaded()
        torch.set_num_threads(torch_threads())
        self._ensure_cache()
        return self._chunked(self._model.predict, X)

    def predict_proba(self, X):
        import torch

        self._ensure_loaded()
        torch.set_num_threads(torch_threads())
        self._ensure_cache()
        return self._chunked(self._model.predict_proba, X)

    def _chunked(self, fn, X):
        """With a context cache, predict in chunks of PREDICT_CHUNK rows: each chunk then
        costs little, and memory stays bounded however many rows are scored (M-6)."""
        X = np.asarray(X, dtype="float32")
        if getattr(self._model, "model_kv_cache_", None) is None or len(X) <= PREDICT_CHUNK:
            return fn(X)
        return np.concatenate([fn(X[i:i + PREDICT_CHUNK]) for i in range(0, len(X), PREDICT_CHUNK)])

    # ---- pickling: the context (training rows) travels, the weights do not ----------
    def __getstate__(self):
        state = self.__dict__.copy()
        if self._model is not None:
            import pickle

            model = self._model
            saved_device, cache = model.device, getattr(model, "model_kv_cache_", None)
            model.device = "cpu"  # reload on the CPU; _ensure_loaded moves it if it can
            model.model_kv_cache_ = None  # rebuilt at the first prediction after loading (M-6)
            try:
                state["_blob"] = pickle.dumps(model)
            finally:
                model.device, model.model_kv_cache_ = saved_device, cache
        state["_model"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
