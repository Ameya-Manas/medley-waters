"""Fine-tuned pretrained language models as a regular algorithm (SPEC N-6 .. N-9).

``text_transformer`` fine-tunes a Hugging Face encoder (default ``distilroberta-base``)
end to end on the task. Every row becomes one string: a single input column is used as
is; several are written as ``"col: value | col: value"``, free-text columns first, so
keywords, locations, categories and numbers reach the model next to the text.

It runs through the same Ray paths as every other algorithm (Tune trials, CV folds,
refit, ensembles, serving) and uses a GPU when the trial has one (SPEC H-2), with mixed
precision. On a CPU it is slow, which is why ``auto_train`` only adds it on request.
"""
from __future__ import annotations

import io
import logging
import math
import os
import tarfile
import tempfile
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..core.base import SklearnStyleEstimator

log = logging.getLogger("medley_waters")

DEFAULT_TEXT_MODEL = "distilroberta-base"
TEXT_MODEL_ENV = "MW_TEXT_MODEL"


def default_text_model() -> str:
    return os.environ.get(TEXT_MODEL_ENV) or DEFAULT_TEXT_MODEL


def _threads() -> int:
    """The CPUs Ray assigned to this worker (all of them on the driver)."""
    try:
        import ray

        if ray.is_initialized():
            cpus = ray.get_runtime_context().get_assigned_resources().get("CPU")
            if cpus:
                return max(1, int(cpus))
    except Exception:
        pass
    return os.cpu_count() or 1


class TextTransformerModel:
    """scikit-learn style wrapper around a Hugging Face sequence classifier.

    ``fit(texts, y)`` with y as class codes (binary, multiclass), a 0/1 matrix
    (multi-label) or floats (regression); ``task`` says which.
    """

    def __init__(self, model_name: Optional[str] = None, epochs: int = 2,
                 learning_rate: float = 3e-5, batch_size: int = 32, max_length: int = 128,
                 weight_decay: float = 0.01, warmup_ratio: float = 0.1,
                 device: str = "cpu", random_state: int = 0, task: Optional[str] = None):
        self.model_name = model_name or default_text_model()
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_length = max_length
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.device = device
        self.random_state = random_state
        self.task = task
        self._model = None
        self._tok = None
        self._blob: Optional[bytes] = None

    # ---- helpers ---------------------------------------------------------------
    def _torch_device(self):
        import torch

        if self.device in ("cuda", "gpu") and torch.cuda.is_available():
            return torch.device("cuda")
        if self.device in ("cuda", "gpu"):
            raise RuntimeError("CUDA is not available to this process")
        return torch.device("cpu")

    def _encode(self, texts: list[str]):
        return self._tok(list(texts), truncation=True, max_length=self.max_length)["input_ids"]

    def _batch(self, ids: list[list[int]], device):
        import torch

        pad = self._tok.pad_token_id
        width = max(len(r) for r in ids)
        arr = np.full((len(ids), width), pad, dtype=np.int64)
        mask = np.zeros((len(ids), width), dtype=np.int64)
        for i, r in enumerate(ids):
            arr[i, :len(r)] = r
            mask[i, :len(r)] = 1
        return torch.from_numpy(arr).to(device), torch.from_numpy(mask).to(device)

    def _autocast(self, device):
        import contextlib

        import torch

        if device.type != "cuda":
            return contextlib.nullcontext(), None
        if torch.cuda.is_bf16_supported():
            return torch.autocast("cuda", dtype=torch.bfloat16), None
        return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")

    # ---- fit / predict ---------------------------------------------------------
    def fit(self, texts, y):
        import torch
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                                  get_linear_schedule_with_warmup)

        torch.set_num_threads(_threads())
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        device = self._torch_device()
        y = np.asarray(y)
        if self.task == "regression":
            y = y.astype("float64").ravel()
            self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() or 1.0)
            target = ((y - self.y_mean_) / self.y_std_).astype("float32")
            n_out, problem = 1, "regression"
        elif self.task == "multilabel":
            target = y.astype("float32").reshape(len(y), -1)
            n_out, problem = target.shape[1], "multi_label_classification"
        else:
            target = y.astype("int64").ravel()
            n_out, problem = int(target.max()) + 1, "single_label_classification"
            n_out = max(n_out, 2)
        self.n_outputs_ = n_out

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        if self._tok.pad_token is None:  # decoder-style models have no pad token
            self._tok.pad_token = self._tok.eos_token
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=n_out, problem_type=problem,
            ignore_mismatched_sizes=True)  # a checkpoint with another head gets a new one
        model.config.pad_token_id = self._tok.pad_token_id
        model.to(device).train()

        ids = self._encode([str(t) for t in texts])
        steps_per_epoch = math.ceil(len(ids) / self.batch_size)
        total = steps_per_epoch * self.epochs
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
        groups = [
            {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
             "weight_decay": self.weight_decay},
            {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
             "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(groups, lr=self.learning_rate)
        sched = get_linear_schedule_with_warmup(opt, int(self.warmup_ratio * total), total)
        autocast, scaler = self._autocast(device)
        for _ in range(self.epochs):
            order = rng.permutation(len(ids))
            for start in range(0, len(ids), self.batch_size):
                idx = order[start:start + self.batch_size]
                input_ids, mask = self._batch([ids[i] for i in idx], device)
                labels = torch.as_tensor(target[idx]).to(device)
                with autocast:
                    loss = model(input_ids=input_ids, attention_mask=mask, labels=labels).loss
                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
        model.eval()
        self._model = model
        self._blob = None
        return self

    def _ensure_loaded(self):
        if self._model is not None:
            return
        if self._blob is None:
            raise RuntimeError("TextTransformerModel is not fitted")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from ..devices import device_policy, gpu_available_here

        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(fileobj=io.BytesIO(self._blob)) as tar:
                tar.extractall(tmp, filter="data")
            self._tok = AutoTokenizer.from_pretrained(tmp)
            self._model = AutoModelForSequenceClassification.from_pretrained(tmp)
        # Serving or predicting on another machine: GPU only where there is one (SPEC S-3)
        use_gpu = self.device in ("cuda", "gpu") and device_policy() != "cpu" and gpu_available_here()
        self.device = "cuda" if use_gpu else "cpu"
        self._model.to(self._torch_device()).eval()

    def _raw(self, texts) -> np.ndarray:
        import torch

        self._ensure_loaded()
        device = next(self._model.parameters()).device
        if device.type == "cpu":
            torch.set_num_threads(_threads())
        ids = self._encode([str(t) for t in texts])
        order = np.argsort([len(r) for r in ids])  # similar lengths per batch: less padding
        out = np.zeros((len(ids), self.n_outputs_), dtype="float64")
        autocast, _ = self._autocast(device)
        with torch.inference_mode(), autocast:
            for start in range(0, len(ids), 128):
                idx = order[start:start + 128]
                input_ids, mask = self._batch([ids[i] for i in idx], device)
                out[idx] = self._model(input_ids=input_ids, attention_mask=mask).logits.float().cpu().numpy()
        return out

    def predict_proba(self, texts) -> np.ndarray:
        z = self._raw(texts)
        if self.task == "multilabel":
            return 1.0 / (1.0 + np.exp(-z))
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, texts) -> np.ndarray:
        if self.task == "regression":
            return self._raw(texts)[:, 0] * self.y_std_ + self.y_mean_
        p = self.predict_proba(texts)
        if self.task == "multilabel":
            return (p >= 0.5).astype(int)
        return p.argmax(axis=1)

    # ---- pickling: weights travel as a compact archive, not as live torch objects ----
    def __getstate__(self):
        state = self.__dict__.copy()
        if self._model is not None:
            buf = io.BytesIO()
            with tempfile.TemporaryDirectory() as tmp:
                self._model.to("cpu").save_pretrained(tmp)
                self._tok.save_pretrained(tmp)
                with tarfile.open(fileobj=buf, mode="w") as tar:
                    tar.add(tmp, arcname=".")
            self._model.to(self._torch_device())
            state["_blob"] = buf.getvalue()
        state["_model"] = None
        state["_tok"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


class TextModelEstimator(SklearnStyleEstimator):
    """Rows in, one string per row, a fine-tuned language model out (SPEC N-6)."""

    def _transform(self, X, fitting: bool = False, y=None):  # y: unused (no F-11..F-13 here)
        import scipy.sparse as sp

        from ..data import infer_schema, to_frame

        ids = getattr(self, "id_columns", [])
        if fitting:
            X = to_frame(X)
        else:
            if isinstance(X, pd.DataFrame) or (isinstance(X, list) and X and isinstance(X[0], dict)):
                X = to_frame(X)
                for c in ids:
                    if c not in X.columns:
                        X[c] = np.nan
            X = to_frame(X, self.feature_names_)
        if sp.issparse(X):
            raise TypeError("text_transformer needs text or a table, not a sparse matrix")
        if fitting:
            self.feature_names_ = list(X.columns)
            used = [c for c in X.columns if c not in ids]
            self.schema_ = infer_schema(X[used], self.column_types)
            text = [c for c in used if self.schema_[c] == "text"]
            self.text_columns_ = text + [c for c in used if c not in text]
        return rows_as_text(X, self.text_columns_)

    def _make(self, device: str):
        model = super()._make(device)
        model.task = self.task
        return model

    @property
    def language_model(self) -> Optional[str]:
        return getattr(self.model_, "model_name", None) or self.params.get("model_name")


def rows_as_text(X: pd.DataFrame, columns: list[str]) -> list[str]:
    """One string per row. One column: its value. Several: "col: value | col: value",
    skipping missing values (SPEC N-6)."""
    if len(columns) == 1:
        s = X[columns[0]]
        return s.where(s.notna(), "").astype(str).tolist()
    parts = []
    for c in columns:
        s = X[c]
        parts.append(np.where(s.notna(), f"{c}: " + s.astype(str), ""))
    out = []
    for row in zip(*parts):
        out.append(" | ".join(p for p in row if p))
    return out


def text_model_builder(spec, params: dict[str, Any], **options: Any) -> TextModelEstimator:
    options.pop("text_features", None)  # the model reads raw text; no TF-IDF or embeddings
    options.pop("embedding_model", None)
    return TextModelEstimator(spec, "medley_waters.text.finetune.TextTransformerModel",
                              **options, **params)
