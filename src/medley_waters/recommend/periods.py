"""One comparison period: what the models learn from, and what came after it (SPEC U-6, U-25).

``take_period(inter)`` cuts the latest events off as the test. Its ``learn`` part can be cut
again: that gives the period before, on which a blend or a ranker learns how to combine models
without seeing anything of the period that judges it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

from .data import Interactions, split_events, split_interactions


def times_matrix(inter: Interactions, mask: Optional[np.ndarray] = None, kind: str = "first") -> Optional[sp.csr_matrix]:
    """Seconds of each pair, laid out like ``inter.matrix(mask)``; None without a time column."""
    if inter.times is None:
        return None
    m = slice(None) if mask is None else mask
    t = (inter.last_times if kind == "last" and inter.last_times is not None else inter.times)[m]
    # keep exact seconds: csr would sum duplicates, but pairs are unique after aggregation
    M = sp.csr_matrix((t, (inter.users[m], inter.items[m])), shape=(inter.n_users, inter.n_items))
    M.sort_indices()
    return M


def pairs_only(inter: Interactions, mask: np.ndarray) -> Interactions:
    """The pairs in ``mask``, with the same user and item codes and without single events."""
    return replace(inter, users=inter.users[mask], items=inter.items[mask], weights=inter.weights[mask],
                   relevant=inter.relevant[mask], times=None if inter.times is None else inter.times[mask],
                   last_times=None if inter.last_times is None else inter.last_times[mask],
                   rows=int(mask.sum()), dropped={}, event_pair=None, event_times=None, event_values=None)


@dataclass
class Period:
    learn: Interactions               # everything before the test, liked or not
    X: sp.csr_matrix                  # the liked pairs of it: what models learn from
    seen: sp.csr_matrix               # every pair of it: not recommended again unless repeats are on
    times: dict[str, Optional[sp.csr_matrix]]
    truth: sp.csr_matrix              # liked in the test, 1 per pair (all users x items)
    scheme: str
    detail: dict[str, Any]

    @property
    def warm(self) -> np.ndarray:
        """bool per item: somebody liked it before the test."""
        return np.asarray((self.X > 0).sum(axis=0)).ravel() > 0

    def users(self, with_history: bool = True) -> np.ndarray:
        """Users with something to find in the test, with or without a history before it."""
        return np.where(((np.diff(self.X.indptr) > 0) == with_history) & (np.diff(self.truth.indptr) > 0))[0]


def take_period(inter: Interactions, *, repeats: bool, split: str = "auto", test_size: float = 0.2,
                seed: int = 0) -> Period:
    """Models learn from the liked pairs (U-2: every implicit pair; ratings at or above the
    threshold). Every training pair, liked or not, counts as seen and is never recommended,
    unless repeats are on (U-22): then events are split, and a test event on an item the user
    already had counts as a hit."""
    if repeats:
        es = split_events(inter, split=split, test_size=test_size, seed=seed)
        learn, test_u, test_i, scheme, detail = es.train, es.test_users, es.test_items, es.scheme, es.detail
    else:
        spl = split_interactions(inter, split=split, test_size=test_size, seed=seed)
        found = spl.test & inter.relevant
        learn, test_u, test_i = pairs_only(inter, spl.train), inter.users[found], inter.items[found]
        scheme, detail = spl.scheme, spl.detail
    truth = sp.csr_matrix((np.ones(len(test_u), np.float32), (test_u, test_i)), shape=(inter.n_users, inter.n_items))
    return Period(learn, learn.matrix(learn.relevant), learn.matrix(),
                  {kind: times_matrix(learn, learn.relevant, kind) for kind in ("first", "last")},
                  truth, scheme, detail)
