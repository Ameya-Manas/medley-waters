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


class TabICLModel:
    """scikit-learn style wrapper: picks the classifier or regressor from ``task``, and
    controls the device and threads the way every medley-waters model does (SPEC H)."""

    def __init__(self, n_estimators: Optional[int] = None, device: str = "cpu",
                 random_state: int = 0, task: Optional[str] = None,
                 checkpoint_version: Optional[str] = None, **kwargs: Any):
        self.n_estimators = n_estimators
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
        if self.checkpoint_version:
            opts["checkpoint_version"] = self.checkpoint_version
        self._model = cls(n_estimators=self._views(), device=str(dev),
                          random_state=self.random_state, verbose=False, **opts)
        y = np.asarray(y)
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

    def predict(self, X):
        import torch

        self._ensure_loaded()
        torch.set_num_threads(torch_threads())
        return self._model.predict(np.asarray(X, dtype="float32"))

    def predict_proba(self, X):
        import torch

        self._ensure_loaded()
        torch.set_num_threads(torch_threads())
        return self._model.predict_proba(np.asarray(X, dtype="float32"))

    # ---- pickling: the context (training rows) travels, the weights do not ----------
    def __getstate__(self):
        state = self.__dict__.copy()
        if self._model is not None:
            import pickle

            model = self._model
            saved_device = model.device
            model.device = "cpu"  # reload on the CPU; _ensure_loaded moves it if it can
            state["_blob"] = pickle.dumps(model)
            model.device = saved_device
        state["_model"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
