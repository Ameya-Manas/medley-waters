"""Embedding models for dense retrieval (SPEC Q-6).

``EmbeddingConfig.model`` picks one:
- any sentence-transformers / Hugging Face name (default ``BAAI/bge-small-en-v1.5``),
  run on a GPU when this process has one (H-2);
- ``openai:<model>`` (e.g. ``openai:text-embedding-3-small``), needs ``OPENAI_API_KEY``;
- ``hashing``: a hashed bag of words and word pairs. No download and no model, but
  lexical only; meant for tests and air-gapped machines.

Vectors are float32 and L2-normalised, so inner product = cosine similarity.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

import numpy as np

log = logging.getLogger("medley_waters")

_MODELS: dict[tuple, Any] = {}
_LOCK = threading.Lock()


def resolve_device(policy: str = "auto") -> str:
    from ..devices import device_policy, gpu_available_here

    policy = device_policy(policy)
    if policy == "cpu":
        return "cpu"
    if gpu_available_here():
        return "cuda"
    if policy == "gpu":
        raise RuntimeError("device='gpu' was requested but no GPU is available to this process")
    return "cpu"


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms


def _auto_instruction(name: str) -> tuple[str, str]:
    """(query prefix, passage prefix) that a model family was trained with."""
    low = name.lower()
    if "bge" in low and "m3" not in low and ("-en" in low or "-zh" in low):
        return "Represent this sentence for searching relevant passages: ", ""
    if "qwen3-embedding" in low:  # instruction on queries only, as in the model card
        return ("Instruct: Given a web search query, retrieve relevant passages that answer the "
                "query\nQuery: "), ""
    if "e5" in low and "instruct" not in low:
        return "query: ", "passage: "
    return "", ""


class Embedder:
    name: str = ""

    def encode_documents(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode_documents(texts)


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, name: str, batch_size: int = 64, query_instruction: Optional[str] = "auto",
                 device: str = "auto") -> None:
        self.name = name
        self.batch_size = batch_size
        q, p = _auto_instruction(name)
        if query_instruction not in (None, "auto"):
            q = query_instruction
        elif query_instruction is None:
            q, p = "", ""
        self.query_prefix, self.passage_prefix = q, p
        self._own_prompts = query_instruction == "auto" and not (q or p)     # those that come with the model
        self.device_policy = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            device = resolve_device(self.device_policy)
            key = ("st", self.name, device)
            with _LOCK:
                if key not in _MODELS:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as exc:  # SPEC I-4
                        raise ImportError('Dense retrieval needs the "rag" extra: '
                                          'pip install "medley-waters[rag]" (or use '
                                          'embedding model "hashing")') from exc
                    model = SentenceTransformer(self.name, device=device)
                    # some models are stored as bfloat16, which most processors only imitate, very slowly
                    _MODELS[key] = model.float() if device == "cpu" else model
                self._model = _MODELS[key]
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                show_progress_bar=False, convert_to_numpy=True)
        return np.asarray(out, dtype=np.float32)

    @property
    def dim(self) -> int:
        get = getattr(self.model, "get_sentence_embedding_dimension", None)
        return int(get()) if get else int(self._encode(["x"]).shape[1])

    def _prompt(self, *names: str) -> str:
        """What the makers of the model put before a question or a passage, where they say so."""
        prompts = getattr(self.model, "prompts", None) or {} if self._own_prompts else {}
        return next((prompts[n] for n in names if prompts.get(n)), "")

    def encode_documents(self, texts):
        before = self.passage_prefix or self._prompt("document", "passage")
        return self._encode([before + t for t in texts])

    def encode_queries(self, texts):
        before = self.query_prefix or self._prompt("query")
        return self._encode([before + t for t in texts])


class OpenAIEmbedder(Embedder):
    def __init__(self, model: str, batch_size: int = 256) -> None:
        self.name = f"openai:{model}"
        self.model = model
        self.batch_size = batch_size

    def encode_documents(self, texts):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError('OpenAI embeddings need the openai package: pip install openai') from exc
        client = OpenAI()
        vecs = []
        for i in range(0, len(texts), self.batch_size):
            resp = client.embeddings.create(model=self.model, input=list(texts[i:i + self.batch_size]))
            vecs.extend(d.embedding for d in resp.data)
        return _normalise(np.asarray(vecs, dtype=np.float32).reshape(len(vecs), -1))


class HashingEmbedder(Embedder):
    def __init__(self, n_features: int = 4096) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = "hashing"
        self._vec = HashingVectorizer(n_features=n_features, alternate_sign=False, ngram_range=(1, 2),
                                      norm="l2", lowercase=True)

    def encode_documents(self, texts):
        if not len(texts):
            return np.zeros((0, self._vec.n_features), dtype=np.float32)
        return _normalise(self._vec.transform(list(texts)).toarray())


def make_embedder(model: str, batch_size: int = 64, query_instruction: Optional[str] = "auto",
                  device: str = "auto") -> Embedder:
    if model == "hashing":
        return HashingEmbedder()
    if model.startswith("openai:"):
        return OpenAIEmbedder(model.split(":", 1)[1])
    return SentenceTransformerEmbedder(model, batch_size, query_instruction, device)


def embedder_from_config(cfg) -> Embedder:
    e = cfg.embedding
    return make_embedder(e.model, e.batch_size,
                         e.query_instruction, e.device)


class RayEmbedActor:
    """Ray Data callable: one embedding model per actor, reused across batches (Q-8)."""

    def __init__(self, model: str, batch_size: int, query_instruction, device: str) -> None:
        self.embedder = make_embedder(model, batch_size, query_instruction, device)

    def __call__(self, batch: dict) -> dict:
        texts = [str(t) for t in batch["text"]]
        vecs = self.embedder.encode_documents(texts)
        return {"key": batch["key"], "vector": list(vecs)}
