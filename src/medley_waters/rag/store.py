"""Vector store (SPEC Q-6): FAISS when installed, NumPy otherwise.

Vectors live in ``vectors.npy`` next to the chunks, row i = chunk i. The search index is
built from them when the RAG index loads: an exact inner-product index (vectors are
normalised, so scores are cosine similarities). Exact search keeps results identical
across machines; FAISS makes it fast, NumPy needs nothing extra.
"""
from __future__ import annotations

import importlib.util
import logging

import numpy as np

log = logging.getLogger("medley_waters")


def faiss_installed() -> bool:
    return importlib.util.find_spec("faiss") is not None


class VectorStore:
    def __init__(self, vectors: np.ndarray, kind: str = "auto") -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if kind == "auto":
            kind = "faiss" if faiss_installed() else "numpy"
        if kind == "faiss" and not faiss_installed():
            raise ImportError('vector_store "faiss" needs faiss-cpu: pip install "medley-waters[rag]"')
        self.kind = kind
        self._faiss = None
        if kind == "faiss" and len(self.vectors):
            import faiss

            self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
            self._faiss.add(self.vectors)

    def __len__(self) -> int:
        return len(self.vectors)

    def search(self, query: np.ndarray, top: int) -> list[tuple[int, float]]:
        if not len(self.vectors):
            return []
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        top = min(top, len(self.vectors))
        if self._faiss is not None:
            scores, idx = self._faiss.search(q, top)
            return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        s = self.vectors @ q[0]
        idx = np.argpartition(-s, top - 1)[:top]
        idx = idx[np.argsort(-s[idx], kind="stable")]
        return [(int(i), float(s[i])) for i in idx]
