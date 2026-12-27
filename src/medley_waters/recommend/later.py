"""Scoring a trained recommender on events that came after its training (SPEC U-31).

    rec = train_recommender(events_until_june)
    result = score_later(rec, events_since_july)
    result.metrics     # {"ndcg@10": ..., "recall@10": ..., ...}
    result.per_user    # one row per user: what a comparison of two recommenders needs

The rules are those of the split inside training (U-6, U-8, U-22): the users are those with a
history in training and at least one new liked item; an item the user already had is no hit
unless repeats are on; an item the recommender has never seen counts as missed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import load_interactions
from .evaluate import per_user_metrics, score_histories, top_k


@dataclass
class LaterScore:
    k: int
    metrics: dict[str, float]
    per_user: pd.DataFrame          # index: user id as text; columns: ndcg, recall, precision, hit_rate
    detail: dict[str, Any] = field(default_factory=dict)


def score_later(rec, events: pd.DataFrame, *, k: int = 10, users: Optional[list[str]] = None,
                max_users: int = 10_000, positive_threshold: Optional[float] = None,
                seed: int = 0) -> LaterScore:
    """How well ``rec`` ranks what its users did in ``events`` (rows with the columns ``rec`` was
    trained on, all of them later than its training rows). ``users`` fixes the users to score."""
    c, fb = rec.columns, rec.feedback
    thr = fb.get("positive_threshold") if positive_threshold is None else positive_threshold
    inter = load_interactions(events, user_col=c.user, item_col=c.item, value_col=c.value or "none",
                              time_col=c.time or "none", feedback=fb["feedback"], positive_threshold=thr)
    n = len(rec.item_ids)
    new: dict[str, int] = {}
    item_code = np.array([rec.item_code[str(i)] if str(i) in rec.item_code
                          else new.setdefault(str(i), n + len(new)) for i in inter.item_ids], dtype=np.int64)
    user_code = np.array([rec.user_code.get(str(u), -1) for u in inter.user_ids], dtype=np.int64)
    liked = inter.relevant
    u, i = user_code[inter.users[liked]], item_code[inter.items[liked]]
    strangers = int(len(np.unique(inter.users[liked][u < 0])))
    u, i = u[u >= 0], i[u >= 0]
    truth = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(len(rec.user_ids), n + len(new)))
    if not rec.repeats:  # what the user already had is never recommended, so it cannot count
        had = sp.csr_matrix((rec.seen > 0).astype(np.float32))
        had.resize(truth.shape)
        truth = truth - truth.multiply(had > 0)
        truth = sp.csr_matrix(truth)
        truth.eliminate_zeros()
    if users is None:
        rows = np.where((np.diff(rec.X.indptr) > 0) & (np.diff(truth.indptr) > 0))[0]
        if len(rows) > max_users:
            rows = np.sort(np.random.default_rng(seed).choice(rows, max_users, replace=False))
    else:
        rows = np.array([rec.user_code[x] for x in users if x in rec.user_code], dtype=np.int64)
    tops = []
    batch = int(max(1, min(1024, 2**24 // max(1, n))))
    for s in range(0, len(rows), batch):
        r = rows[s:s + batch]
        S = score_histories(rec.model, rec.X[r], r, allowed=rec.allowed, cold=rec.cold,
                            exclude=None if rec.repeats else rec.seen[r])
        idx, val = top_k(S, k)
        tops.append(np.where(np.isfinite(val), idx, -1))
    if not tops:
        return LaterScore(k, {}, pd.DataFrame(columns=["ndcg", "recall", "precision", "hit_rate"]),
                          {"users": 0, "new_users": strangers})
    top = np.vstack(tops)
    each = per_user_metrics(top, truth[rows], k)
    per_user = pd.DataFrame(each, index=[str(x) for x in rec.user_ids[rows]])
    metrics = {f"{m}@{k}": float(v.mean()) for m, v in per_user.items()}
    metrics[f"coverage@{k}"] = float(len(np.unique(top[top >= 0])) / max(1, int(rec.allowed.sum())))
    T = truth[rows]
    return LaterScore(k, metrics, per_user, {
        "users": len(rows), "new_users": strangers, "liked_pairs": int(T.nnz),
        "liked_pairs_on_new_items": int(T[:, n:].nnz) if len(new) else 0})
