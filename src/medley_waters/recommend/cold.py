"""Cold start: items and users with no history (SPEC U-12, U-13).

A collaborative model knows an item only from who interacted with it, so a new item
gets no score. When an item file describes the items (title, description, genres,
brand...), every item gets a *content vector*: a sentence embedding of its text (the
same bge model as text features, SPEC N) or, without the ``text`` extra, TF-IDF. A new
item then borrows the scores of the k known items closest to it in content, weighted by
similarity. This works with every algorithm, because it only needs the scores the
algorithm gives known items.

A new user with no history gets the most popular items; with a user file, the items
popular among the most similar known users (same age band, country, plan...).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import ITEM_NAMES, USER_NAMES, _find

log = logging.getLogger("medley_waters")

ITEM_TEXT = ("auto", "embeddings", "tfidf", "off")
MAX_AUTO_EMBED_ITEMS = 200_000  # above this, auto uses TF-IDF (embedding on a CPU takes hours)


def feature_id_column(df: pd.DataFrame, interaction_col: str, kind: str, given: Optional[str] = None) -> str:
    cols = [str(c) for c in df.columns]
    if given:
        if given not in cols:
            raise KeyError(f"Column {given!r} not found in the {kind} file; columns are {cols}")
        return given
    if interaction_col in cols:
        return interaction_col
    found = _find(cols, ITEM_NAMES if kind == "item" else USER_NAMES, set())
    if found is None:
        found = cols[0]
    return found


def item_texts(df: pd.DataFrame, id_col: str) -> pd.Series:
    """One text per item: 'column: value' for every non-empty column but the id."""
    cols = [c for c in df.columns if c != id_col]

    def row_text(row) -> str:
        parts = []
        for c in cols:
            v = row[c]
            if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
                continue
            parts.append(f"{c}: {str(v).replace('|', ', ')}")
        return ". ".join(parts)

    return df.apply(row_text, axis=1)


class ItemContent:
    """Content vectors (L2-normalised) for every item code; zero rows = no description."""

    def __init__(self, vectors, method: str, model: Optional[str] = None) -> None:
        self.vectors = vectors  # np.ndarray (dense) or csr (TF-IDF)
        self.method = method
        self.model = model

    @property
    def has(self) -> np.ndarray:
        if sp.issparse(self.vectors):
            return np.diff(self.vectors.indptr) > 0
        return np.abs(self.vectors).sum(1) > 0

    def sims(self, rows: np.ndarray, cols: Optional[np.ndarray] = None) -> np.ndarray:
        A = self.vectors[rows]
        B = self.vectors if cols is None else self.vectors[cols]
        out = A @ B.T
        return np.asarray(out.todense() if sp.issparse(out) else out, dtype=np.float32)

    def describe(self) -> dict[str, Any]:
        return {"method": self.method, "model": self.model, "items_described": int(self.has.sum())}


EMBEDDER_ALIASES = {"qwen3": "Qwen/Qwen3-Embedding-0.6B", "qwen3-4b": "Qwen/Qwen3-Embedding-4B",
                    "qwen3-8b": "Qwen/Qwen3-Embedding-8B"}


def resolve_embedder(name: Optional[str]) -> Optional[str]:
    """U-30: an embedding model for item texts by short name (qwen3) or any
    sentence-transformers name; None = the default (bge-small, SPEC N)."""
    if not name:
        return None
    return EMBEDDER_ALIASES.get(str(name).lower(), str(name))


def build_item_content(df: pd.DataFrame, id_col: str, code_of: dict[str, int], n_items: int,
                       method: str = "auto", model: Optional[str] = None) -> Optional[ItemContent]:
    if method not in ITEM_TEXT:
        raise ValueError(f"item_text must be one of {ITEM_TEXT}, got {method!r}")
    if method == "off" or df is None or len(df.columns) < 2:
        return None
    df = df.drop_duplicates(subset=[id_col], keep="last")
    codes = df[id_col].map(lambda v: code_of.get(str(v), -1)).to_numpy()
    df, codes = df[codes >= 0], codes[codes >= 0]
    if not len(df):
        log.warning("No id in the item file matches an item in the interactions")
        return None
    texts = item_texts(df, id_col).tolist()
    from ..text.embed import embeddings_installed

    model = resolve_embedder(model)
    if method == "auto":
        method = "embeddings" if embeddings_installed() and (model or len(texts) <= MAX_AUTO_EMBED_ITEMS) else "tfidf"
    if method == "embeddings":
        from ..text.embed import default_model, embed

        name = model or default_model()
        vecs = embed(texts, name)
        full = np.zeros((n_items, vecs.shape[1]), dtype=np.float32)
        full[codes] = vecs
        return ItemContent(full, "embeddings", name)
    from sklearn.feature_extraction.text import TfidfVectorizer

    tf = TfidfVectorizer(sublinear_tf=True, min_df=1, max_features=200_000, dtype=np.float32)
    M = tf.fit_transform(texts).tocoo()
    full = sp.csr_matrix((M.data, (codes[M.row], M.col)), shape=(n_items, M.shape[1]), dtype=np.float32)
    return ItemContent(full, "tfidf")


class ColdItems:
    """Maps items without training events to their nearest described known items."""

    def __init__(self, content: ItemContent, warm: np.ndarray, neighbors: int = 20,
                 weight: float = 1.0) -> None:
        self.weight = float(weight)
        has = content.has
        self.items = np.where(~warm & has)[0]
        warm_idx = np.where(warm & has)[0]
        rows, cols, vals = [], [], []
        k = min(neighbors, len(warm_idx))
        if len(self.items) and k:
            for s in range(0, len(self.items), 1024):
                block = self.items[s:s + 1024]
                sim = content.sims(block, warm_idx)
                top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
                v = np.clip(np.take_along_axis(sim, top, axis=1), 0, None)
                v = v / np.maximum(v.sum(1, keepdims=True), 1e-9)
                rows.append(np.repeat(np.arange(s, s + len(block)), k))
                cols.append(warm_idx[top].ravel())
                vals.append(v.ravel())
        n_items = len(warm)
        self.M = sp.csr_matrix(
            (np.concatenate(vals) if vals else np.zeros(0, np.float32),
             (np.concatenate(rows) if rows else np.zeros(0, int), np.concatenate(cols) if cols else np.zeros(0, int))),
            shape=(len(self.items), n_items), dtype=np.float32)

    def apply(self, S: np.ndarray) -> np.ndarray:
        """Fill in cold items' scores (in place) from their neighbours' scores."""
        if len(self.items):
            S[:, self.items] = np.asarray(self.M @ S.T).T * self.weight
        return S


class UserFeatures:
    """Feature vectors for users from a user file: one-hot categories, scaled numbers."""

    MAX_LEVELS = 50

    def __init__(self, df: pd.DataFrame, id_col: str) -> None:
        df = df.drop_duplicates(subset=[id_col], keep="last").reset_index(drop=True)
        self.ids = df[id_col].map(str).tolist()
        self.row_of = {u: i for i, u in enumerate(self.ids)}
        parts = []
        self.columns: list[str] = []
        for c in df.columns:
            if c == id_col:
                continue
            s = df[c]
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
                v = s.astype("float64")
                v = ((v - v.mean()) / (v.std() or 1.0)).fillna(0.0).to_numpy()
                parts.append(v[:, None])
            else:
                top = s.astype(str).value_counts().index[: self.MAX_LEVELS]
                parts.append(pd.get_dummies(s.astype(str).where(s.astype(str).isin(top), "other"))
                             .to_numpy(dtype="float64"))
            self.columns.append(str(c))
        M = np.hstack(parts) if parts else np.zeros((len(df), 0))
        M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
        self.M = M.astype(np.float32)

    def describe(self) -> dict[str, Any]:
        return {"users_described": len(self.ids), "columns": self.columns}


def neighbour_popularity(feats: UserFeatures, user: str, X: sp.csr_matrix, user_code: dict[str, int],
                         neighbors: int = 50) -> Optional[np.ndarray]:
    """Item scores for a user with no history: popularity among the most similar users
    (by the user file) that do have a history."""
    row = feats.row_of.get(str(user))
    if row is None or feats.M.shape[1] == 0:
        return None
    key = (id(X), X.shape, X.nnz)
    if getattr(feats, "_known_key", None) != key:
        has = np.diff(X.indptr) > 0
        rows = [r for r, u in enumerate(feats.ids) if u in user_code and has[user_code[u]]]
        feats._known = (np.asarray(rows, dtype=int),
                        np.asarray([user_code[feats.ids[r]] for r in rows], dtype=int))
        feats._known_key = key
    known_rows, known_codes = feats._known
    if not len(known_rows):
        return None
    sims = feats.M[known_rows] @ feats.M[row]
    k = min(neighbors, len(known_rows))
    top = np.argpartition(-sims, k - 1)[:k]
    w = np.clip(sims[top], 0, None) + 1e-6
    Xb = (X[known_codes[top]] > 0).astype(np.float32)
    return np.asarray(Xb.T @ w).ravel().astype(np.float32)
