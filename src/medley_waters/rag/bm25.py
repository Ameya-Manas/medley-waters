"""BM25 keyword search (SPEC Q-7), Okapi BM25 with k1=1.5, b=0.75.

Exact words matter where embeddings are weak: names, codes, error messages, numbers.
The index is a sparse term-frequency matrix; it is rebuilt from the stored chunk
texts whenever chunks change (tokenising is fast next to embedding), so incremental
indexing (Q-9) needs no special BM25 bookkeeping.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import scipy.sparse as sp

from .chunking import tokenize
from .storage import atomic_write_json, read_json


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.matrix: Optional[sp.csc_matrix] = None  # docs x terms, BM25 weights
        self.n_docs = 0

    def fit(self, texts: list[str]) -> "BM25Index":
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(texts), dtype=np.float32)
        vocab: dict[str, int] = {}
        for i, text in enumerate(texts):
            counts: dict[int, int] = {}
            toks = tokenize(text)
            lengths[i] = len(toks)
            for t in toks:
                j = vocab.setdefault(t, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            rows.extend([i] * len(counts))
            cols.extend(counts.keys())
            vals.extend(counts.values())
        self.vocab = vocab
        self.n_docs = len(texts)
        tf = sp.csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)),
                           shape=(len(texts), max(len(vocab), 1)))
        df = np.bincount(np.asarray(cols, dtype=np.int64), minlength=max(len(vocab), 1)).astype(np.float32)
        idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        avg = float(lengths.mean()) if len(lengths) else 1.0
        norm = self.k1 * (1 - self.b + self.b * lengths / max(avg, 1e-9))
        tf = tf.tocoo()
        w = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        self.matrix = sp.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        return self

    def scores(self, query: str) -> np.ndarray:
        if self.matrix is None or self.n_docs == 0:
            return np.zeros(0, dtype=np.float32)
        ids = [self.vocab[t] for t in set(tokenize(query)) if t in self.vocab]
        if not ids:
            return np.zeros(self.n_docs, dtype=np.float32)
        return np.asarray(self.matrix[:, ids].sum(axis=1)).ravel()

    def search(self, query: str, top: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        if not len(s):
            return []
        top = min(top, len(s))
        idx = np.argpartition(-s, top - 1)[:top]
        idx = idx[np.argsort(-s[idx], kind="stable")]
        return [(int(i), float(s[i])) for i in idx if s[i] > 0]

    # ---- persistence ----------------------------------------------------------
    def save(self, folder: Path) -> None:
        from .storage import atomic_write_bytes
        import io

        buf = io.BytesIO()
        sp.save_npz(buf, self.matrix.tocsr() if self.matrix is not None else sp.csr_matrix((0, 1)))
        atomic_write_bytes(Path(folder) / "bm25.npz", buf.getvalue())
        atomic_write_json(Path(folder) / "bm25_vocab.json", {"k1": self.k1, "b": self.b, "vocab": self.vocab})

    @classmethod
    def load(cls, folder: Path) -> Optional["BM25Index"]:
        meta = read_json(Path(folder) / "bm25_vocab.json")
        if meta is None:
            return None
        self = cls(meta["k1"], meta["b"])
        self.vocab = meta["vocab"]
        with open(Path(folder) / "bm25.npz", "rb") as fh:
            self.matrix = sp.load_npz(fh).tocsc()
        self.n_docs = self.matrix.shape[0]
        return self
