"""Ranking and ranking metrics (SPEC U-6, U-8).

Metrics at K, averaged over the evaluation users (users with a history in the training
part and at least one relevant item in the test part):

- ``recall@K``: share of the user's relevant test items that made the top K, out of at
  most K (so a perfect list scores 1 even when the user has more than K relevant items);
- ``ndcg@K``: like recall, but a hit counts more the higher it is ranked;
- ``precision@K``: share of the K recommendations that were relevant;
- ``hit_rate@K``: share of users with at least one hit;
- ``coverage@K``: share of the recommendable catalogue that appears in anyone's top K
  (a model that shows everyone the same 10 items has very low coverage);
- ``cold_item_recall@K``: recall counted only on test items that had no training events
  (reported when there are such items; above 0 only with cold start, U-12).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

METRICS = ("ndcg", "recall", "precision", "hit_rate", "coverage", "cold_item_recall")


def parse_metric(metric: str, default_k: int) -> tuple[str, int]:
    name, _, k = str(metric).lower().partition("@")
    if name not in METRICS:
        raise ValueError(f"Unknown ranking metric {metric!r}; options: "
                         + ", ".join(f"{m}@K" for m in METRICS))
    return name, int(k) if k else default_k


def top_k(S: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and scores of the k best items per row, best first (-inf never chosen
    unless a row has fewer than k finite scores)."""
    k = min(k, S.shape[1])
    part = np.argpartition(-S, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(S, part, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(vals, order, axis=1)


def score_histories(model, H: sp.csr_matrix, users: Optional[np.ndarray], *, allowed: np.ndarray,
                    cold=None, exclude: Optional[sp.csr_matrix] = None,
                    sequences: Optional[list] = None) -> np.ndarray:
    """Model scores for each history row, with cold items filled in (unless the model
    scores them itself, U-17), items that cannot be recommended set to -inf, and
    already-seen items (``exclude`` rows) removed. ``sequences``: the order of each history
    for sequential models (None = the model's own record of known users)."""
    kw = {"sequences": sequences} if sequences is not None and getattr(model, "uses_order", False) else {}
    if getattr(model, "takes_exclude", False):
        kw["exclude"] = exclude
    S = np.array(model.score(H, users, **kw), dtype=np.float32, copy=True)
    if cold is not None and not getattr(model, "handles_cold_items", False):
        cold.apply(S)
    S[:, ~allowed] = -np.inf
    if exclude is not None and exclude.nnz:
        r, c = exclude.nonzero()
        S[r, c] = -np.inf
    return S


@dataclass
class EvalContext:
    H: sp.csr_matrix            # training histories (all users x items): the liked pairs
    users: np.ndarray           # evaluation user codes
    truth: sp.csr_matrix        # relevant test pairs (all users x items), 1 = relevant
    allowed: np.ndarray         # bool per item: may be recommended
    cold_items: np.ndarray      # bool per item: no training events
    k: int = 10
    cold: Any = None            # ColdItems or None
    batch: int = 1024
    seen: Optional[sp.csr_matrix] = None  # every training pair, liked or not: never recommended
    exclude_seen: bool = True   # False when repeats are on (U-22): seen items may come back

    def describe(self) -> dict[str, Any]:
        T = self.truth[self.users]
        cold_rel = T[:, self.cold_items].nnz if self.cold_items.any() else 0
        return {"eval_users": int(len(self.users)), "relevant_test_pairs": int(T.nnz),
                "relevant_test_pairs_on_new_items": int(cold_rel),
                "recommendable_items": int(self.allowed.sum())}


def per_user_metrics(top: np.ndarray, truth: sp.csr_matrix, k: int) -> dict[str, np.ndarray]:
    """One value per user of ``ndcg``, ``recall``, ``precision`` and ``hit_rate`` for ``top``
    (users x K item codes, -1 = empty slot) against ``truth`` rows (same users)."""
    n = top.shape[0]
    top = top[:, :k]
    # one number per (user, item): a hit is a number that is also in the truth
    width = truth.shape[1] + 1
    rel = np.repeat(np.arange(n), np.diff(truth.indptr)) * width + truth.indices.astype(np.int64)
    hits = np.isin(np.arange(n)[:, None] * width + top, rel) & (top >= 0)
    n_rel = np.diff(truth.indptr).astype(np.float64)
    cap = np.minimum(n_rel, k)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * disc[: top.shape[1]]).sum(1)
    idcg = np.array([disc[: int(c)].sum() for c in cap])
    return {"ndcg": dcg / np.maximum(idcg, 1e-12), "recall": hits.sum(1) / np.maximum(cap, 1),
            "precision": hits.sum(1) / k, "hit_rate": hits.any(1).astype(np.float64)}


def ranking_metrics(top: np.ndarray, truth: sp.csr_matrix, k: int, n_allowed: int,
                    cold_items: Optional[np.ndarray] = None) -> dict[str, float]:
    """Metrics for ``top`` (users x K item codes, -1 = empty slot) against ``truth`` rows
    (same users)."""
    n = top.shape[0]
    if n == 0:
        return {}
    top = top[:, :k]
    top_valid = top[top >= 0]
    out = {f"{m}@{k}": float(np.mean(v)) for m, v in per_user_metrics(top, truth, k).items()}
    out[f"coverage@{k}"] = float(len(np.unique(top_valid)) / max(1, n_allowed))
    if cold_items is not None and cold_items.any():
        Tc = truth[:, np.where(cold_items)[0]]
        users_c = np.where(np.diff(Tc.indptr) > 0)[0]
        if len(users_c):
            vals = []
            for r in users_c:
                rel = truth.indices[truth.indptr[r]:truth.indptr[r + 1]]
                rel = rel[cold_items[rel]]
                vals.append(np.isin(top[r], rel).sum() / min(len(rel), k))
            out[f"cold_item_recall@{k}"] = float(np.mean(vals))
    return out


@dataclass
class Candidates:
    """A model's best ``M`` items for each evaluation user, with the mean and spread of its
    scores over every recommendable item (to put models on one scale, U-25)."""
    idx: np.ndarray    # users x M item codes, best first
    val: np.ndarray    # users x M scores
    mu: np.ndarray     # per user
    sd: np.ndarray


def evaluate(model, ctx: EvalContext, keep: int = 0):
    """Ranking metrics of ``model`` on ``ctx``; with ``keep`` > 0 also its top-``keep``
    candidates per evaluation user: (metrics, Candidates)."""
    tops, idx, val, mu, sd = [], [], [], [], []
    for s in range(0, len(ctx.users), ctx.batch):
        u = ctx.users[s:s + ctx.batch]
        H = ctx.H[u]
        seen = (ctx.seen[u] if ctx.seen is not None else H) if ctx.exclude_seen else None
        S = score_histories(model, H, u, allowed=ctx.allowed, cold=ctx.cold, exclude=seen)
        i, v = top_k(S, max(ctx.k, keep))
        tops.append(i[:, :ctx.k])
        if keep:
            fin = np.isfinite(S)
            Sz = np.where(fin, S, 0.0)
            cnt = np.maximum(fin.sum(1), 1)
            m = Sz.sum(1) / cnt
            idx.append(i[:, :keep].astype(np.int32)); val.append(v[:, :keep].astype(np.float32)); mu.append(m)
            sd.append(np.sqrt(np.maximum((np.where(fin, (S - m[:, None]) ** 2, 0.0)).sum(1) / cnt, 1e-12)))
    if not tops:
        return ({}, None) if keep else {}
    metrics = ranking_metrics(np.vstack(tops), ctx.truth[ctx.users], ctx.k, int(ctx.allowed.sum()),
                              ctx.cold_items)
    if not keep:
        return metrics
    return metrics, Candidates(np.vstack(idx), np.vstack(val), np.concatenate(mu).astype(np.float32),
                               np.concatenate(sd).astype(np.float32))
