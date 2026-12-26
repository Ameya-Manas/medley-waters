"""Recommendation algorithms (SPEC U-7 .. U-11).

Every model learns from a user x item matrix ``X`` (CSR, one row per user, values are
interaction weights) and scores items for *histories*: rows of the same shape. Scoring a
history instead of a user id means a brand-new user, or an anonymous session given as a
list of items, is scored the same way as a known user ("fold-in").

- ``popularity``: items most users interacted with; ``recent_popularity`` weights recent
  events more (time data only). The baseline every other model must beat.
- ``item_knn``: item-to-item cosine similarity, top neighbours kept ("people who
  liked X also liked Y").
- ``ease``: EASE (Steck 2019), a closed-form item-to-item linear model; strong on
  catalogues up to ~20k items (it inverts an items x items matrix).
- ``als``: implicit-feedback matrix factorization by alternating least squares
  (Hu, Koren, Volinsky 2008) with conjugate-gradient steps (Takacs et al. 2011).
- ``bpr``: matrix factorization trained on pairwise rankings, Bayesian Personalized
  Ranking (Rendle et al. 2009).

The matrix-factorization models and EASE run on PyTorch and use a GPU when this process
has one (SPEC H-2); all models are stored as NumPy arrays so a saved model loads and
scores on any machine.
"""
from __future__ import annotations

import math
import time
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

ALGORITHMS: dict[str, dict[str, Any]] = {
    "popularity": {"family": "baseline", "gpu": False,
                   "description": "most popular items (not personalised); the baseline to beat"},
    "recent_popularity": {"family": "baseline", "gpu": False, "needs_time": True,
                          "description": "popularity with recent events weighted more (trending)"},
    "item_knn": {"family": "neighbourhood", "gpu": False,
                 "description": "item-to-item cosine similarity: 'people who liked X also liked Y'"},
    "ease": {"family": "linear", "gpu": True, "max_items": 20_000,
             "description": "EASE closed-form item-item model; strong for catalogues up to ~20k items"},
    "sparse_ease": {"family": "linear", "gpu": False, "min_items": 20_000,
                    "description": "EASE for big catalogues: each item regressed on its top co-occurring "
                                   "items only (sparse weights); auto mode uses it above 20k items"},
    "als": {"family": "matrix factorization", "gpu": True,
            "description": "implicit ALS matrix factorization (latent user and item factors)"},
    "bpr": {"family": "matrix factorization", "gpu": True,
            "description": "BPR matrix factorization trained to rank liked items above others"},
    "repeat_knn": {"family": "repeat", "gpu": False, "needs_repeats": True,
                   "description": "repeat purchases: the user's own items by frequency and recency, plus "
                                  "what similar users have (TIFU-KNN style); used when repeats are on"},
    "two_tower": {"family": "neural", "gpu": True, "neural": True,
                  "description": "two-tower network on ids + item/user file columns (sampled softmax)"},
    "sasrec": {"family": "neural (sequential)", "gpu": True, "neural": True, "needs_time": True,
               "description": "SASRec transformer over each user's items in time order (eSASRec: gated "
                              "SwiGLU blocks; full softmax, or mixed-negative sampled softmax for big catalogues)"},
    "hstu": {"family": "neural (sequential)", "gpu": True, "neural": True, "needs_time": True, "opt_in": True,
             "description": "HSTU generative-recommender blocks (pointwise attention); opt-in, meant for GPUs "
                            "and long histories"},
}

# Search spaces for --tune (U-9): name -> {param: list of choices}
SEARCH_SPACES: dict[str, dict[str, list]] = {
    "recent_popularity": {"half_life": [0.02, 0.05, 0.1, 0.2, 0.5]},
    "item_knn": {"neighbors": [20, 50, 100, 200, 400], "shrink": [0, 10, 50, 100], "alpha": [0.5, 1.0]},
    "ease": {"reg": [100, 250, 500, 1000, 2000, 4000, 8000]},
    "sparse_ease": {"reg": [100, 250, 500, 1000, 2000, 4000], "neighbors": [50, 100, 200, 400]},
    "repeat_knn": {"alpha": [0.5, 0.7, 0.8, 0.9, 1.0], "neighbors": [50, 100, 300, 600],
                   "half_life": [0.02, 0.05, 0.1, 0.3, None]},
    "als": {"factors": [32, 64, 128], "reg": [1.0, 3.0, 10.0, 30.0, 100.0], "alpha": [0.5, 1, 2, 5, 10],
            "iterations": [10, 15]},
    "bpr": {"factors": [32, 64, 128], "lr": [0.001, 0.002, 0.003, 0.005], "reg": [1e-4, 1e-3, 1e-2],
            "epochs": [10, 20, 40]},
    "two_tower": {"dim": [32, 64, 128], "temperature": [0.02, 0.05, 0.1, 0.2], "lr": [0.001, 0.003, 0.01],
                  "epochs": [2, 3, 5, 8], "id_dropout": [0.0, 0.5, 0.8]},
    "sasrec": {"dim": [32, 64, 128], "blocks": [1, 2, 3], "dropout": [0.1, 0.2, 0.4], "lr": [0.0005, 0.001, 0.002],
               "loss": ["softmax", "mixed", "gbce"], "layers": ["ligr", "classic"]},
    "hstu": {"dim": [64, 128], "blocks": [2, 4], "dropout": [0.1, 0.2], "lr": [0.0005, 0.001]},
}


def torch_device(requested: Optional[str] = None) -> str:
    """'cuda' when this process has a GPU and the device policy allows it (H-2)."""
    from ..devices import device_policy, gpu_available_here

    policy = device_policy(requested)
    if policy == "cpu":
        return "cpu"
    try:
        import torch

        if gpu_available_here() and torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    if policy == "gpu":
        import logging

        logging.getLogger("medley_waters").warning("GPU requested but none is usable here; using the CPU")
    return "cpu"


def _block_rows(n_cols: int, budget: int = 2**24) -> int:
    return max(1, budget // max(1, n_cols))


def latest_pairs(X: sp.csr_matrix, times: Optional[sp.csr_matrix], share: float
                 ) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """The latest ``share`` of the pairs of ``X`` and their times (U-32)."""
    if times is None:
        raise ValueError("Learning from recent events only (recent) needs a time column")
    X, times = X.tocsr(copy=True), times.tocsr(copy=True)
    X.sort_indices()
    times.sort_indices()
    if not (X.nnz == times.nnz and np.array_equal(X.indices, times.indices)):
        raise ValueError("times must hold one value for each pair")
    keep = times.data >= (np.quantile(times.data, 1 - share) if times.nnz else 0)
    ptr = np.r_[0, np.cumsum(keep)][X.indptr]
    return (sp.csr_matrix((X.data[keep], X.indices[keep], ptr), shape=X.shape),
            sp.csr_matrix((times.data[keep], times.indices[keep], ptr), shape=X.shape))


class RecModel:
    name = "base"
    defaults: dict[str, Any] = {}

    def __init__(self, **params: Any) -> None:
        self.recent = float(params.pop("recent", 1.0))  # share of the pairs to learn from, latest first (U-32)
        if not 0 < self.recent <= 1:
            raise ValueError(f"recent must be above 0 and at most 1, got {self.recent}")
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"Unknown parameters for {self.name}: {sorted(unknown)}; "
                             f"valid: {sorted(self.defaults)} and recent")
        self.params = {**self.defaults, **params, **({"recent": self.recent} if self.recent < 1 else {})}
        self.device_used = "cpu"
        self.fit_seconds = 0.0

    # fit on a user x item weight matrix; times (seconds per nnz, aligned with X.data) optional
    # Models that read item/user feature columns (two_tower) set uses_side; models that
    # need the order of a history (sasrec) set uses_order; models whose own scores cover
    # items without events (two_tower with an item file) set handles_cold_items.
    uses_side = False
    uses_order = False
    handles_cold_items = False
    recent = 1.0  # models saved before 0.25 do not have it
    times_kind = "first"  # which event time of a pair ``times`` holds: "first" or "last" (U-23)

    def fit(self, X: sp.csr_matrix, times: Optional[sp.csr_matrix] = None, device: Optional[str] = None,
            seed: int = 0, side: Any = None) -> "RecModel":
        t0 = time.perf_counter()
        self._side = side if self.uses_side else None
        if self.recent < 1:
            X, times = latest_pairs(X, times, self.recent)
        self._fit(X.astype(np.float32), times, device, seed)
        self._side = None  # the model keeps what it needs; the rest is not saved
        self.fit_seconds = time.perf_counter() - t0
        return self

    def _fit(self, X, times, device, seed) -> None:
        raise NotImplementedError

    def score(self, H: sp.csr_matrix, users: Optional[np.ndarray] = None) -> np.ndarray:
        """Scores (rows of H x all items). ``users`` are the training row of each history
        when known (-1 for new); factor models then use the learned user factors."""
        raise NotImplementedError

    def item_vectors(self) -> Optional[np.ndarray]:
        """Item embeddings for 'similar items' (cosine), or None to use co-occurrence."""
        return None

    def describe(self) -> dict[str, Any]:
        return {"algorithm": self.name, "params": self.params, "device_used": self.device_used,
                "fit_seconds": round(self.fit_seconds, 3)}


class Popularity(RecModel):
    name = "popularity"
    defaults = {"half_life": None}  # share of the time span; None = all events count the same

    def _fit(self, X, times, device, seed) -> None:
        B = (X > 0).astype(np.float32).tocsr()
        hl = self.params["half_life"]
        if hl is not None and times is not None and times.nnz:
            t = times.data
            span = max(float(t.max() - t.min()), 1e-9)
            decay = np.exp2(-(t.max() - t) / (hl * span)).astype(np.float32)
            B = sp.csr_matrix((decay, times.indices, times.indptr), shape=times.shape)
        pop = np.asarray(B.sum(axis=0)).ravel().astype(np.float32)
        self.pop = pop / max(float(pop.max()), 1e-9)

    def score(self, H, users=None) -> np.ndarray:
        return np.broadcast_to(self.pop, (H.shape[0], len(self.pop))).copy()


class RecentPopularity(Popularity):
    name = "recent_popularity"
    defaults = {"half_life": 0.1}


class ItemKNN(RecModel):
    name = "item_knn"
    defaults = {"neighbors": 100, "shrink": 10.0, "alpha": 0.5}

    def _fit(self, X, times, device, seed) -> None:
        n = X.shape[1]
        Xc = X.tocsc()
        norms = np.sqrt(np.asarray(Xc.multiply(Xc).sum(axis=0)).ravel())
        k = int(min(self.params["neighbors"], max(n - 1, 1)))
        shrink, a = float(self.params["shrink"]), float(self.params["alpha"])
        XT = Xc.T.tocsr()
        rows, cols, vals = [], [], []
        step = _block_rows(n, 2**23)
        for s in range(0, n, step):
            e = min(n, s + step)
            co = (XT[s:e] @ Xc).tocsr()  # (block x n) co-occurrence weights, only pairs that occur
            r, c = np.repeat(np.arange(s, e), np.diff(co.indptr)), co.indices
            # asymmetric cosine: alpha=0.5 is the usual cosine
            denom = np.power(norms[r] + 1e-9, 2 * a) * np.power(norms[c] + 1e-9, 2 * (1 - a))
            v = co.data / (denom + shrink)
            ok = (v > 0) & (r != c)
            r, c, v = r[ok], c[ok], v[ok]
            order = np.lexsort((c, -v, r))  # each item's neighbours, the most similar first
            r, c, v = r[order], c[order], v[order]
            first = np.searchsorted(r, np.arange(s, e))
            ok = np.arange(len(r)) - first[r - s] < k
            rows.append(r[ok]); cols.append(c[ok]); vals.append(v[ok])
        # S[i, j] = similarity of item i to its neighbour j; score = H @ S
        self.S = sp.csr_matrix((np.concatenate(vals).astype(np.float32),
                                (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

    def score(self, H, users=None) -> np.ndarray:
        return np.asarray((H @ self.S).todense(), dtype=np.float32)


class EASE(RecModel):
    name = "ease"
    defaults = {"reg": 500.0}

    def _fit(self, X, times, device, seed) -> None:
        import torch

        dev = torch_device(device)
        self.device_used = "gpu" if dev == "cuda" else "cpu"
        Xb = (X > 0).astype(np.float32)
        G = torch.as_tensor((Xb.T @ Xb).toarray(), dtype=torch.float32, device=dev)
        G += float(self.params["reg"]) * torch.eye(G.shape[0], device=dev)
        P = torch.linalg.inv(G)
        B = -P / torch.diag(P)[None, :]
        B.fill_diagonal_(0.0)
        # torch hands over a matrix ordered by columns, which SciPy would copy at every score
        self.B = np.ascontiguousarray(B.cpu().numpy())

    def score(self, H, users=None) -> np.ndarray:
        return np.asarray((H > 0).astype(np.float32) @ self.B, dtype=np.float32)

    def item_vectors(self):
        return self.B


class SparseEASE(RecModel):
    """U-24: EASE column j is a ridge regression of item j on every other item. Here item j
    is regressed only on its ``neighbors`` most co-occurring items, so memory and time grow
    with items x neighbors instead of items squared; the weights matrix is sparse."""
    name = "sparse_ease"
    defaults = {"reg": 500.0, "neighbors": 200, "batch_items": 512}

    def _fit(self, X, times, device, seed) -> None:
        Xb = (X > 0).astype(np.float32).tocsc()
        n = Xb.shape[1]
        m = int(min(self.params["neighbors"], max(n - 1, 1)))
        reg = float(self.params["reg"])
        XT = Xb.T.tocsr()
        neigh = np.zeros((n, m), dtype=np.int64)
        step = _block_rows(n, 2**23)
        for s in range(0, n, step):  # neighbours: most co-occurring items (as EASE weighs them)
            e = min(n, s + step)
            co = (XT[s:e] @ Xb).toarray()
            co[np.arange(e - s), np.arange(s, e)] = -1.0
            neigh[s:e] = np.argpartition(-co, m - 1, axis=1)[:, :m]
        rows, cols, vals = [], [], []
        s = 0
        while s < n:  # a batch of items shares one Gram matrix of all their neighbours
            bs = int(self.params["batch_items"])
            while True:  # at most 6000 distinct neighbours per batch (a 6000^2 Gram matrix)
                e = min(n, s + bs)
                sets = np.concatenate([neigh[s:e], np.arange(s, e)[:, None]], axis=1)
                U, loc = np.unique(sets, return_inverse=True)
                if len(U) <= 6000 or bs == 1:
                    break
                bs = max(1, bs // 2)
            loc = loc.reshape(sets.shape)
            XU = Xb[:, U]
            G = (XU.T @ XU).toarray()
            A = G[loc[:, :m, None], loc[:, None, :m]]
            b = G[loc[:, :m], loc[:, m:]].reshape(e - s, m)  # Gram of each neighbour with the item
            A[:, np.arange(m), np.arange(m)] += reg
            # NumPy, not torch: torch's batched LU nests MKL threads and stalls in Ray workers
            sol = np.linalg.solve(A.astype(np.float64), b.astype(np.float64)[..., None])[..., 0].astype(np.float32)
            rows.append(neigh[s:e].ravel()); cols.append(np.repeat(np.arange(s, e), m)); vals.append(sol.ravel())
            s = e
        B = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        B.eliminate_zeros()
        self.B = B

    def score(self, H, users=None) -> np.ndarray:
        return np.asarray(((H > 0).astype(np.float32) @ self.B).todense(), dtype=np.float32)


class RepeatKNN(RecModel):
    """U-23: for shops and music, where people come back to the same items. A user's own
    vector holds their items weighted by how often (log count) and how recently (half-life,
    a share of the time span; None = no decay) they had them; the score mixes it (alpha)
    with the average vector of the most similar users (TIFU-KNN, Hu et al. 2020)."""
    name = "repeat_knn"
    times_kind = "last"
    defaults = {"alpha": 0.8, "neighbors": 300, "half_life": 0.1}

    @staticmethod
    def _normalize(M: sp.csr_matrix) -> sp.csr_matrix:
        norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        return sp.diags(1.0 / np.maximum(norms, 1e-9)).dot(M).tocsr().astype(np.float32)

    def _fit(self, X, times, device, seed) -> None:
        R = X.tocsr().astype(np.float32, copy=True)
        R.sort_indices()
        hl = self.params["half_life"]
        if hl is not None and times is not None and times.nnz:
            T = times.tocsr()
            T.sort_indices()
            if T.nnz == R.nnz and np.array_equal(T.indices, R.indices):
                t = T.data
                span = max(float(t.max() - t.min()), 1e-9)
                R.data = R.data * np.exp2(-(t.max() - t) / (float(hl) * span)).astype(np.float32)
        self.R = self._normalize(R)

    def score(self, H, users=None) -> np.ndarray:
        users = np.full(H.shape[0], -1) if users is None else np.asarray(users)
        known = (users >= 0) & (users < self.R.shape[0])
        P = self._normalize(H.tocsr().astype(np.float32))
        if known.any():  # known users: their own decayed vector from training
            own = np.zeros(H.shape[0], dtype=bool)
            own[known] = np.diff(self.R.indptr)[users[known]] > 0
            if own.any():
                parts = sp.vstack([self.R[users[own]], P[np.where(~own)[0]]]).tocsr()
                order = np.concatenate([np.where(own)[0], np.where(~own)[0]])
                inv = np.empty_like(order)
                inv[order] = np.arange(len(order))
                P = parts[inv]
        a = float(self.params["alpha"])
        out = np.asarray(P.todense(), dtype=np.float32) * a
        if a >= 1.0:
            return out
        k = int(min(self.params["neighbors"], self.R.shape[0]))
        RT = self.R.T.tocsr()
        step = _block_rows(self.R.shape[0], 2**23)
        for s in range(0, H.shape[0], step):
            e = min(H.shape[0], s + step)
            sim = np.asarray((P[s:e] @ RT).todense(), dtype=np.float32)
            own = users[s:e]
            mine = own >= 0
            sim[np.where(mine)[0], own[mine]] = 0.0  # a user is not their own neighbour
            if k < sim.shape[1]:
                cut = np.partition(sim, sim.shape[1] - k, axis=1)[:, sim.shape[1] - k][:, None]
                sim[sim < cut] = 0.0
            sim = np.clip(sim, 0, None)
            sim /= np.maximum(sim.sum(1, keepdims=True), 1e-9)
            out[s:e] += (1 - a) * (sp.csr_matrix(sim) @ self.R).toarray()
        return out


def _cg_solve(x, Y, rows, cols, conf, YtY, reg, steps, nnz_block=2_000_000):
    """Batched conjugate gradient for the implicit-ALS normal equations of every row:
    (Y'Y + Y'(C-1)Y + reg I) x = Y' C p, using only per-interaction products (no k x k
    matrix per row), as in the `implicit` library."""
    import torch

    def Ax(v):
        out = v @ YtY + reg * v
        for s in range(0, len(rows), nnz_block):
            r, c, w = rows[s:s + nnz_block], cols[s:s + nnz_block], conf[s:s + nnz_block]
            Yc = Y[c]
            d = (v[r] * Yc).sum(1) * w
            out.index_add_(0, r, d[:, None] * Yc)
        return out

    b = torch.zeros_like(x)
    for s in range(0, len(rows), nnz_block):
        r, c, w = rows[s:s + nnz_block], cols[s:s + nnz_block], conf[s:s + nnz_block]
        b.index_add_(0, r, (1.0 + w)[:, None] * Y[c])
    res = b - Ax(x)
    p = res.clone()
    rs = (res * res).sum(1)
    for _ in range(steps):
        Ap = Ax(p)
        alpha = rs / (p * Ap).sum(1).clamp_min(1e-12)
        x = x + alpha[:, None] * p
        res = res - alpha[:, None] * Ap
        rs_new = (res * res).sum(1)
        p = res + (rs_new / rs.clamp_min(1e-20))[:, None] * p
        rs = rs_new
    return x


class ALS(RecModel):
    name = "als"
    defaults = {"factors": 64, "reg": 10.0, "alpha": 1.0, "iterations": 10, "cg_steps": 3}

    def _fit(self, X, times, device, seed) -> None:
        import torch

        dev = torch_device(device)
        self.device_used = "gpu" if dev == "cuda" else "cpu"
        g = torch.Generator(device="cpu").manual_seed(seed)
        k = int(self.params["factors"])
        nu, ni = X.shape
        U = (torch.randn(nu, k, generator=g) * 0.01).to(dev)
        V = (torch.randn(ni, k, generator=g) * 0.01).to(dev)
        coo = X.tocoo()
        ru = torch.as_tensor(coo.row, dtype=torch.long, device=dev)
        ci = torch.as_tensor(coo.col, dtype=torch.long, device=dev)
        conf = torch.as_tensor(coo.data * float(self.params["alpha"]), dtype=torch.float32, device=dev)
        reg, steps = float(self.params["reg"]), int(self.params["cg_steps"])
        for _ in range(int(self.params["iterations"])):
            U = _cg_solve(U, V, ru, ci, conf, V.T @ V, reg, steps)
            V = _cg_solve(V, U, ci, ru, conf, U.T @ U, reg, steps)
        has = np.asarray((X > 0).sum(axis=0)).ravel() > 0
        Vn = V.cpu().numpy()
        Vn[~has] = 0.0  # items without training events carry no signal
        self.U, self.V = U.cpu().numpy(), Vn

    def fold_in(self, H: sp.csr_matrix) -> np.ndarray:
        import torch

        V = torch.tensor(self.V)
        coo = H.tocoo()
        x = torch.zeros(H.shape[0], V.shape[1])
        conf = torch.as_tensor(coo.data * float(self.params["alpha"]), dtype=torch.float32)
        reg = float(self.params.get("fold_in_reg", self.params["reg"]))
        return _cg_solve(x, V, torch.as_tensor(coo.row, dtype=torch.long),
                         torch.as_tensor(coo.col, dtype=torch.long), conf, V.T @ V,
                         reg, max(10, int(self.params["cg_steps"]) * 4)).numpy()

    def user_factors(self, H, users) -> np.ndarray:
        users = np.full(H.shape[0], -1) if users is None else np.asarray(users)
        out = np.empty((H.shape[0], self.V.shape[1]), dtype=np.float32)
        # learned from recent events only: the factors come from the whole history instead
        known = (users >= 0) & (self.recent >= 1)
        out[known] = self.U[users[known]]
        if (~known).any():
            out[~known] = self.fold_in(H[np.where(~known)[0]])
        return out

    def score(self, H, users=None) -> np.ndarray:
        return self.user_factors(H, users) @ self.V.T

    def item_vectors(self):
        return self.V


class BPR(ALS):
    name = "bpr"
    defaults = {"factors": 64, "lr": 0.003, "reg": 1e-3, "epochs": 20, "batch_size": 8192,
                "alpha": 1.0, "fold_in_reg": 10.0, "cg_steps": 3}

    def _fit(self, X, times, device, seed) -> None:
        import torch

        dev = torch_device(device)
        self.device_used = "gpu" if dev == "cuda" else "cpu"
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        k = int(self.params["factors"])
        nu, ni = X.shape
        U = torch.nn.Embedding(nu, k, sparse=True).to(dev)
        V = torch.nn.Embedding(ni, k, sparse=True).to(dev)
        bias = torch.nn.Embedding(ni, 1, sparse=True).to(dev)
        for e in (U, V):
            torch.nn.init.normal_(e.weight, std=0.1 / math.sqrt(k))
        torch.nn.init.zeros_(bias.weight)
        opt = torch.optim.SparseAdam(list(U.parameters()) + list(V.parameters()) + list(bias.parameters()),
                                     lr=float(self.params["lr"]))
        coo = X.tocoo()
        pu, pi = coo.row.astype(np.int64), coo.col.astype(np.int64)
        n = len(pu)
        bs = int(self.params["batch_size"])
        reg = float(self.params["reg"])
        # sample negatives in proportion to popularity^0 (uniform); a sampled positive is rare
        for _ in range(int(self.params["epochs"])):
            order = rng.permutation(n)
            for s in range(0, n, bs):
                idx = order[s:s + bs]
                u = torch.as_tensor(pu[idx], device=dev)
                i = torch.as_tensor(pi[idx], device=dev)
                j = torch.as_tensor(rng.integers(0, ni, len(idx)), device=dev)
                uu, vi, vj = U(u), V(i), V(j)
                x = (uu * (vi - vj)).sum(1) + (bias(i) - bias(j)).squeeze(1)
                loss = -torch.nn.functional.logsigmoid(x).mean() + reg * (
                    uu.pow(2).sum(1) + vi.pow(2).sum(1) + vj.pow(2).sum(1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        has = np.asarray((X > 0).sum(axis=0)).ravel() > 0
        Vn = V.weight.detach().cpu().numpy()
        bn = bias.weight.detach().cpu().numpy().ravel()
        Vn[~has] = 0.0
        bn[~has] = bn[has].min() if has.any() else 0.0
        self.U, self.V, self.b = U.weight.detach().cpu().numpy(), Vn, bn

    def score(self, H, users=None) -> np.ndarray:
        return self.user_factors(H, users) @ self.V.T + self.b[None, :]


from .neural import HSTU, SASRec, TwoTower  # noqa: E402  (neural.py imports RecModel from here)

MODELS = {c.name: c for c in (Popularity, RecentPopularity, ItemKNN, EASE, SparseEASE, ALS, BPR,
                               RepeatKNN, TwoTower, SASRec, HSTU)}


def make_model(name: str, params: Optional[dict[str, Any]] = None) -> RecModel:
    if name not in MODELS:
        raise ValueError(f"Unknown recommendation algorithm {name!r}; options: {sorted(MODELS)}")
    return MODELS[name](**(params or {}))


def sample_params(name: str, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """n random configurations from the search space (defaults first), no repeats."""
    space = SEARCH_SPACES.get(name)
    out: list[dict[str, Any]] = [{}]
    if not space or n <= 0:
        return out
    rng = np.random.default_rng(seed)
    defaults = MODELS[name].defaults if name in MODELS else {}
    seen = {tuple(sorted((k, defaults.get(k)) for k in space))}  # the defaults are already first
    total = int(np.prod([len(v) for v in space.values()]))
    while len(out) < min(n, total - 1) + 1:
        p = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        key = tuple(sorted(p.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out
