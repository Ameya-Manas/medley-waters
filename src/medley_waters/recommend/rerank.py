"""Diversity and calibration re-ranking (SPEC U-27).

Accurate lists are often narrow: ten sequels of the film you just watched. Two dials,
both 0 (off) by default, re-order each user's best candidates (the top 100) greedily:

- ``diversity`` (MMR, Carbonell & Goldstein 1998): each next pick maximises
  ``(1 - d) * relevance - d * (highest similarity to an item already picked)``.
  Similarity: the item file's content vectors, else the model's item vectors, else
  co-occurrence (users who had both).
- ``calibrate`` (Steck 2018): the genres of the list should match the genres of the
  user's history in proportion. Each next pick maximises
  ``(1 - c) * relevance - c * KL(history genres || list genres)``.
  Genres come from an item file column such as genre, genres, category or tags (values
  separated by | , or ;).

Relevance is the model score scaled to 0..1 among the candidates.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

GENRE_NAMES = ("genre", "genres", "category", "categories", "tag", "tags", "department", "section", "type")
CANDIDATES = 100
_SPLIT = re.compile(r"\s*[|,;]\s*")


def find_genre_column(df: Optional[pd.DataFrame], id_col: Optional[str], requested: Optional[str] = None) -> Optional[str]:
    if df is None:
        return None
    if requested:
        if requested not in df.columns:
            raise KeyError(f"Genre column {requested!r} is not in the item file; columns: {list(df.columns)}")
        return requested
    for c in df.columns:
        if c != id_col and str(c).strip().lower().replace(" ", "_") in GENRE_NAMES:
            return c
    return None


def genre_matrix(df: pd.DataFrame, id_col: str, col: str, code_of: dict[str, int], n_items: int
                 ) -> tuple[sp.csr_matrix, list[str]]:
    """Items x genres, each row summing to 1 (an item in 3 genres counts 1/3 to each)."""
    df = df.drop_duplicates(subset=[id_col], keep="last")
    rows, cols, names = [], [], {}
    for item, val in zip(df[id_col], df[col]):
        code = code_of.get(str(item))
        if code is None or val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        for g in {g for g in _SPLIT.split(str(val)) if g}:
            rows.append(code)
            cols.append(names.setdefault(g, len(names)))
    M = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_items, max(1, len(names))))
    sums = np.asarray(M.sum(axis=1)).ravel()
    M = sp.diags(1.0 / np.maximum(sums, 1e-9)).dot(M).tocsr().astype(np.float32)
    return M, list(names)


class Reranker:
    """Holds what the two dials need: item vectors (or co-occurrence) and genres."""

    def __init__(self, vectors: Optional[np.ndarray] = None, X: Optional[sp.csr_matrix] = None,
                 genres: Optional[sp.csr_matrix] = None, genre_names: Optional[list[str]] = None,
                 genre_col: Optional[str] = None) -> None:
        self.V = None
        if vectors is not None:
            if sp.issparse(vectors):
                V = vectors.tocsr().astype(np.float32)
                norms = np.sqrt(np.asarray(V.multiply(V).sum(axis=1)).ravel())
                self.V = sp.diags(1.0 / np.maximum(norms, 1e-9)).dot(V).tocsr()
            else:
                V = np.asarray(vectors, dtype=np.float32)
                self.V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
        self.Xc = (X > 0).astype(np.float32).tocsc() if (X is not None and self.V is None) else None
        if self.Xc is not None:
            self.counts = np.asarray(self.Xc.sum(axis=0)).ravel()
        self.genres = genres
        self.genre_names = genre_names or []
        self.genre_col = genre_col

    @property
    def can_calibrate(self) -> bool:
        return self.genres is not None

    def sims(self, items: np.ndarray) -> np.ndarray:
        if self.V is not None:
            Vi = self.V[items]
            S = (Vi @ Vi.T).toarray() if sp.issparse(Vi) else Vi @ Vi.T
        else:
            Xi = self.Xc[:, items]
            co = (Xi.T @ Xi).toarray()
            n = np.sqrt(self.counts[items])
            S = co / np.maximum(n[:, None] * n[None, :], 1e-9)
        return np.asarray(S, dtype=np.float32)

    def profile(self, history: sp.csr_matrix) -> Optional[np.ndarray]:
        """Genre shares of a history row (weights = interaction strength)."""
        if self.genres is None:
            return None
        p = np.asarray((history @ self.genres).todense()).ravel()
        s = p.sum()
        return p / s if s > 0 else None

    def rerank(self, items: np.ndarray, scores: np.ndarray, k: int, diversity: float = 0.0,
               calibrate: float = 0.0, history: Optional[sp.csr_matrix] = None) -> tuple[np.ndarray, np.ndarray]:
        """Pick k of the candidate ``items`` (best first by score) greedily; returns the
        picked items and their original scores."""
        ok = np.isfinite(scores)
        items, scores = items[ok], scores[ok]
        k = min(k, len(items))
        if k == 0 or (diversity <= 0 and calibrate <= 0):
            return items[:k], scores[:k]
        lo, hi = float(scores.min()), float(scores.max())
        rel = (scores - lo) / (hi - lo) if hi > lo else np.ones_like(scores)
        S = self.sims(items) if diversity > 0 else None
        p = self.profile(history) if (calibrate > 0 and history is not None) else None
        G = self.genres[items].toarray() if p is not None else None
        picked: list[int] = []
        max_sim = np.zeros(len(items), dtype=np.float32)
        q_sum = np.zeros(G.shape[1]) if G is not None else None
        free = np.ones(len(items), dtype=bool)
        a = 0.01  # Steck: smooth the list distribution with a bit of the history one
        for _ in range(k):
            obj = rel.astype(np.float64).copy()
            if diversity > 0:
                obj = (1 - diversity) * obj - diversity * (max_sim if picked else 0.0)
            if p is not None:
                n = len(picked) + 1
                q = (q_sum[None, :] + G) / n           # list genres if each candidate were added
                q = (1 - a) * q + a * p[None, :]
                nz = p > 0
                kl = (p[nz][None, :] * np.log(p[nz][None, :] / np.maximum(q[:, nz], 1e-12))).sum(1)
                obj = (1 - calibrate) * obj - calibrate * kl
            obj[~free] = -np.inf
            j = int(np.argmax(obj))
            picked.append(j)
            free[j] = False
            if S is not None:
                max_sim = np.maximum(max_sim, S[j])
            if G is not None:
                q_sum += G[j]
        idx = np.array(picked)
        return items[idx], scores[idx]

    # ---- measures for the report ---------------------------------------------------------------
    def intra_list_diversity(self, items: np.ndarray) -> float:
        items = items[items >= 0]
        if len(items) < 2:
            return 0.0
        S = self.sims(items)
        n = len(items)
        return float(1.0 - (S.sum() - np.trace(S)) / (n * (n - 1)))

    def miscalibration(self, items: np.ndarray, history: sp.csr_matrix) -> Optional[float]:
        p = self.profile(history)
        items = items[items >= 0]
        if p is None or not len(items):
            return None
        q = np.asarray(self.genres[items].sum(axis=0)).ravel() / len(items)
        q = 0.99 * q + 0.01 * p
        nz = p > 0
        return float((p[nz] * np.log(p[nz] / np.maximum(q[nz], 1e-12))).sum())


def tradeoff(rr: Reranker, cands, truth: sp.csr_matrix, H: sp.csr_matrix, k: int, n_allowed: int,
             metric: str, max_users: int = 1000, seed: int = 0) -> dict[str, list[dict]]:
    """What each dial setting costs in accuracy and buys in diversity / calibration, on
    the first-stage candidates of the evaluation users (U-27)."""
    from .evaluate import ranking_metrics

    n = cands.idx.shape[0]
    rng = np.random.default_rng(seed)
    users = np.sort(rng.choice(n, min(n, max_users), replace=False))
    out: dict[str, list[dict]] = {}
    dials = [("diversity", True)] + ([("calibrate", True)] if rr.can_calibrate else [])
    for dial, _ in dials:
        rows = []
        for lam in (0.0, 0.1, 0.3, 0.5, 0.7):
            top = np.full((len(users), k), -1, dtype=np.int64)
            ild, mis = [], []
            for j, r in enumerate(users):
                kw = {"diversity": lam} if dial == "diversity" else {"calibrate": lam, "history": H[r]}
                it, _ = rr.rerank(cands.idx[r], cands.val[r], k, **kw)
                top[j, :len(it)] = it
                ild.append(rr.intra_list_diversity(it))
                if rr.can_calibrate:
                    m = rr.miscalibration(it, H[r])
                    if m is not None:
                        mis.append(m)
            met = ranking_metrics(top, truth[users], k, n_allowed)
            row = {dial: lam, metric: round(met.get(metric, 0.0), 5),
                   f"intra_list_diversity@{k}": round(float(np.mean(ild)), 4)}
            if mis:
                row[f"miscalibration@{k}"] = round(float(np.mean(mis)), 4)
            rows.append(row)
        out[dial] = rows
    return out
