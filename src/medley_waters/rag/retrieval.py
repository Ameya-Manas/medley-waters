"""Hybrid retrieval: BM25 + dense vectors, fused, then reranked (SPEC Q-10).

1. Each retriever returns its best ``candidates`` chunks.
2. Fusion merges the two lists. ``rrf`` (default) scores a chunk by the sum of
   1 / (rrf_k + rank) over the lists it appears in; it needs no score calibration.
   ``weighted`` min-max scales each list and mixes them with ``dense_weight``.
3. A cross-encoder reranker (default ``BAAI/bge-reranker-base``) reads the question and
   each of the best ``rerank_candidates`` fused chunks together and scores relevance in
   0..1. The best ``top_k`` are returned.

``confidence`` is the best reranker score: a calibrated "is this passage relevant?"
estimate that ``--mode auto`` uses to decide whether to escalate (Q-11). Without a
reranker it is None and auto mode relies on the LLM's own judgement.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .embedders import resolve_device

log = logging.getLogger("medley_waters")

_RERANKERS: dict[tuple, Any] = {}
_LOCK = threading.Lock()


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    meta: dict[str, Any]
    score: float                 # final score (reranker if on, else fused)
    dense: Optional[float] = None
    bm25: Optional[float] = None
    fused: Optional[float] = None
    rerank: Optional[float] = None

    def to_dict(self, max_chars: Optional[int] = None) -> dict[str, Any]:
        text = self.text if max_chars is None or len(self.text) <= max_chars else self.text[:max_chars] + "..."
        return {"chunk_id": self.chunk_id, "source": self.meta.get("source", self.doc_id),
                **{k: self.meta[k] for k in ("page", "row", "rows", "item", "heading", "title")
                   if k in self.meta},
                "score": round(float(self.score), 4), "text": text,
                "scores": {k: (None if v is None else round(float(v), 4))
                           for k, v in (("dense", self.dense), ("bm25", self.bm25),
                                        ("fused", self.fused), ("rerank", self.rerank))}}


@dataclass
class SearchResult:
    query: str
    hits: list[Hit] = field(default_factory=list)
    confidence: Optional[float] = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class Reranker:
    def __init__(self, name: str, device: str = "auto") -> None:
        self.name = name
        self.device_policy = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            device = resolve_device(self.device_policy)
            key = (self.name, device)
            with _LOCK:
                if key not in _RERANKERS:
                    try:
                        from sentence_transformers import CrossEncoder
                    except ImportError as exc:
                        raise ImportError('The reranker needs the "rag" extra: pip install '
                                          '"medley-waters[rag]" (or turn it off with --reranker none)') from exc
                    _RERANKERS[key] = CrossEncoder(self.name, device=device, max_length=512)
                self._model = _RERANKERS[key]
        return self._model

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0, dtype=np.float32)
        raw = np.asarray(self.model.predict([(query, t) for t in texts], show_progress_bar=False,
                                            batch_size=32), dtype=np.float32).reshape(len(texts), -1)
        raw = raw[:, -1]
        # Some versions return logits, others probabilities: map both to 0..1.
        if raw.min() < 0 or raw.max() > 1:
            raw = _sigmoid(raw)
        return raw


class Retriever:
    def __init__(self, index, config=None) -> None:
        self.index = index
        self.config = config or index.config
        r = self.config.retrieval
        self.reranker = Reranker(r.reranker, self.config.embedding.device) if r.reranker else None

    def search(self, query: str, top_k: Optional[int] = None, exclude: set[str] = frozenset()) -> SearchResult:
        r = self.config.retrieval
        top_k = top_k or r.top_k
        idx = self.index
        lists: dict[str, list[tuple[int, float]]] = {}
        if r.dense and idx.store is not None and len(idx.store):
            q = idx.embedder.encode_queries([query])[0]
            lists["dense"] = idx.store.search(q, r.candidates)
        if r.bm25 and idx.bm25 is not None:
            lists["bm25"] = idx.bm25.search(query, r.candidates)
        fused = self._fuse(lists)
        fused = [(i, s) for i, s in fused if idx.chunks[i].chunk_id not in exclude]
        raw = {name: dict(lst) for name, lst in lists.items()}
        hits = []
        for i, s in fused[: max(r.rerank_candidates if self.reranker else top_k, top_k)]:
            c = idx.chunks[i]
            hits.append(Hit(c.chunk_id, c.doc_id, c.text, c.meta, score=s, fused=s,
                            dense=raw.get("dense", {}).get(i), bm25=raw.get("bm25", {}).get(i)))
        confidence = None
        if self.reranker and hits:
            scores = self.reranker.score(query, [self._rerank_text(h) for h in hits])
            for h, s in zip(hits, scores):
                h.rerank = float(s)
                h.score = float(s)
            hits.sort(key=lambda h: -h.score)
            confidence = hits[0].score
        return SearchResult(query, hits[:top_k], confidence)

    @staticmethod
    def _rerank_text(h: Hit) -> str:
        head = h.meta.get("heading") or ""
        title = h.meta.get("title") or ""
        prefix = " > ".join(p for p in (title, head) if p and p not in h.text[:200])
        return f"{prefix}\n{h.text}" if prefix else h.text

    def _fuse(self, lists: dict[str, list[tuple[int, float]]]) -> list[tuple[int, float]]:
        r = self.config.retrieval
        scores: dict[int, float] = {}
        if len(lists) == 1:
            return list(next(iter(lists.values())))
        if r.fusion == "rrf":
            for lst in lists.values():
                for rank, (i, _) in enumerate(lst):
                    scores[i] = scores.get(i, 0.0) + 1.0 / (r.rrf_k + rank + 1)
        else:
            weights = {"dense": r.dense_weight, "bm25": 1.0 - r.dense_weight}
            for name, lst in lists.items():
                if not lst:
                    continue
                vals = np.array([s for _, s in lst], dtype=np.float64)
                lo, hi = vals.min(), vals.max()
                for (i, s) in lst:
                    norm = (s - lo) / (hi - lo) if hi > lo else 1.0
                    scores[i] = scores.get(i, 0.0) + weights[name] * norm
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
