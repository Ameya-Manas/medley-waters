"""Second stage: blending the best models and a learned ranker (SPEC U-25, U-26).

The first stage (every algorithm) gives, for each evaluation user, each model's best 100
items. The second stage looks only at those candidates:

- **blend**: a weighted sum of the models' scores, each put on one scale per user
  (minus the user's mean score, divided by the spread). Weights are searched on a grid.
- **ranker**: a LightGBM LambdaMART model that re-orders the candidates using every
  model's score and rank, item popularity (all-time and recent), the user's history
  length and the item and user file columns.

Both are judged honestly: the users are split in two halves; weights (or the ranker) are
learned on one half and scored on the other, and back. A second stage is kept only when
that estimate beats the best single model by at least 1% (relative). Then its models are
refitted on all interactions; the blend weights and the ranker learned here are reused.
"""
from __future__ import annotations

import itertools
import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .evaluate import Candidates, ranking_metrics, top_k
from .models import RecModel

log = logging.getLogger("medley_waters")

STAGE2 = ("auto", "off", "blend", "ranker")
POOL = 100          # candidates per model
MAX_COMPONENTS = 3  # models in a blend / feeding the ranker
MIN_GAIN = 0.01     # relative gain over the best single model needed to keep a second stage
MAX_CATEGORIES = 200


# ---- features -------------------------------------------------------------------------
def encode_columns(df: Optional[pd.DataFrame], id_col: Optional[str], code_of: dict[str, int],
                   n: int, prefix: str) -> Optional[pd.DataFrame]:
    """Item or user file columns aligned to codes: numbers as they are, text columns with
    at most 200 distinct values as categories; other columns (titles) are left out."""
    if df is None or id_col is None:
        return None
    df = df.drop_duplicates(subset=[id_col], keep="last")
    codes = df[id_col].map(lambda v: code_of.get(str(v), -1)).to_numpy()
    df, codes = df[codes >= 0], codes[codes >= 0]
    out = {}
    for c in df.columns:
        if c == id_col:
            continue
        col = df[c]
        name = f"{prefix}{c}"
        if pd.api.types.is_bool_dtype(col) or pd.api.types.is_numeric_dtype(col):
            v = np.full(n, np.nan)
            v[codes] = pd.to_numeric(col, errors="coerce").to_numpy(dtype="float64")
            out[name] = v
        elif col.nunique(dropna=True) <= MAX_CATEGORIES:
            cats = pd.Categorical(col.astype(str).where(col.notna(), None))
            v = np.full(n, -1, dtype=np.int64)
            v[codes] = cats.codes
            out[name] = pd.Categorical.from_codes(v, categories=cats.categories)
    return pd.DataFrame(out) if out else None


class Features:
    """What the ranker knows about items and users besides the model scores."""

    def __init__(self, X: sp.csr_matrix, times: Optional[sp.csr_matrix], items: Optional[pd.DataFrame],
                 users: Optional[pd.DataFrame]) -> None:
        B = (X > 0).astype(np.float32)
        cnt = np.asarray(B.sum(axis=0)).ravel()
        self.item_pop = np.log(cnt / max(cnt.sum(), 1.0) + 1e-9).astype(np.float32)
        self.item_recent = None
        if times is not None and times.nnz:
            t = times.tocsr()
            cut = float(np.quantile(t.data, 0.9))
            rc = np.bincount(t.indices[t.data >= cut], minlength=X.shape[1]).astype(np.float64)
            self.item_recent = np.log(rc / max(rc.sum(), 1.0) + 1e-9).astype(np.float32)
        self.items = items
        self.users = users

    def frame(self, urow_users: np.ndarray, hist_len: np.ndarray, items: np.ndarray,
              F: np.ndarray, n_comp: int) -> pd.DataFrame:
        cols: dict[str, Any] = {}
        for c in range(n_comp):
            cols[f"score_{c}"] = F[:, 2 * c]
            cols[f"rank_{c}"] = F[:, 2 * c + 1]
        cols["item_popularity"] = self.item_pop[items]
        if self.item_recent is not None:
            cols["item_recent_popularity"] = self.item_recent[items]
        cols["user_history"] = np.log1p(hist_len)
        df = pd.DataFrame(cols)
        if self.items is not None:
            part = self.items.iloc[items].reset_index(drop=True)
            df = pd.concat([df, part], axis=1)
        if self.users is not None:
            ok = urow_users >= 0
            part = self.users.iloc[np.where(ok, urow_users, 0)].reset_index(drop=True)
            for c in part.columns:
                if isinstance(part[c].dtype, pd.CategoricalDtype):
                    part[c] = part[c].where(ok, None)  # unknown user: missing
                else:
                    part[c] = part[c].where(ok, np.nan)
            df = pd.concat([df, part], axis=1)
        return df


# ---- candidate pools ------------------------------------------------------------------
def pool(cands: list[Candidates], n_items: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Union of every model's candidates per user: rows (user row, item) and features
    (per model: score on the common scale, rank; M + 1 / below its worst when absent)."""
    n_users, M = cands[0].idx.shape
    keys = np.unique(np.concatenate([
        (np.repeat(np.arange(n_users), c.idx.shape[1]) * n_items + c.idx.ravel()).astype(np.int64)
        for c in cands]))
    keys = keys[keys >= 0]
    urow, items = keys // n_items, keys % n_items
    F = np.empty((len(keys), 2 * len(cands)), dtype=np.float32)
    for j, c in enumerate(cands):
        m = c.idx.shape[1]
        z = (c.val - c.mu[:, None]) / np.maximum(c.sd[:, None], 1e-6)
        z = np.where(np.isfinite(z), z, np.nan)
        floor = np.nanmin(np.where(np.isfinite(z), z, np.inf), axis=1)
        floor = np.where(np.isfinite(floor), floor, 0.0) - 0.5
        ck = (np.repeat(np.arange(n_users), m) * n_items + c.idx.ravel()).astype(np.int64)
        order = np.argsort(ck, kind="stable")
        ck_s = ck[order]
        pos = np.searchsorted(ck_s, keys)
        pos_c = np.minimum(pos, len(ck_s) - 1)
        found = ck_s[pos_c] == keys
        flat = order[pos_c]
        zf = z.ravel()[flat]
        F[:, 2 * j] = np.where(found & np.isfinite(zf), zf, floor[urow])
        F[:, 2 * j + 1] = np.where(found, (flat % m) + 1, m + 1)
    return urow, items, F


def _top_from_rows(urow: np.ndarray, items: np.ndarray, scores: np.ndarray, n_users: int, k: int) -> np.ndarray:
    order = np.lexsort((-scores, urow))
    u = urow[order]
    start = np.searchsorted(u, np.arange(n_users))
    rank = np.arange(len(u)) - start[u]
    keep = rank < k
    top = np.full((n_users, k), -1, dtype=np.int64)
    top[u[keep], rank[keep]] = items[order][keep]
    return top


def rows_metrics(urow, items, scores, users_mask, truth, k, n_allowed, cold_items) -> dict[str, float]:
    """Metrics of the ranking given by ``scores`` within each user's pool, over the users
    selected by ``users_mask`` (bool per evaluation user)."""
    sel = users_mask[urow]
    sub_users = np.where(users_mask)[0]
    remap = np.full(len(users_mask), -1)
    remap[sub_users] = np.arange(len(sub_users))
    top = _top_from_rows(remap[urow[sel]], items[sel], scores[sel], len(sub_users), k)
    return ranking_metrics(top, truth[sub_users], k, n_allowed, cold_items)


def _simplex(n: int, step: float = 0.1) -> list[np.ndarray]:
    units = int(round(1 / step))
    out = []
    for combo in itertools.product(range(units + 1), repeat=n):
        if sum(combo) == units:
            out.append(np.array(combo, dtype=np.float32) / units)
    return out


def _labels(urow, items, truth: sp.csr_matrix) -> np.ndarray:
    T = truth.tocsr()
    lab = np.zeros(len(urow), dtype=np.float32)
    keys_t = (np.repeat(np.arange(T.shape[0]), np.diff(T.indptr)).astype(np.int64) * T.shape[1]
              + T.indices.astype(np.int64))
    keys_t.sort()
    keys = urow.astype(np.int64) * T.shape[1] + items
    pos = np.minimum(np.searchsorted(keys_t, keys), max(len(keys_t) - 1, 0))
    if len(keys_t):
        lab[keys_t[pos] == keys] = 1.0
    return lab


def fit_ranker(df: pd.DataFrame, labels: np.ndarray, urow: np.ndarray, k: int, seed: int,
               threads: int = 1):
    import lightgbm as lgb

    order = np.argsort(urow, kind="stable")
    groups = np.bincount(urow[order])
    groups = groups[groups > 0]
    ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31,
                            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            lambdarank_truncation_level=max(2 * k, 20), random_state=seed, n_jobs=threads,
                            verbose=-1)
    ranker.fit(df.iloc[order].reset_index(drop=True), labels[order], group=groups)
    return ranker


def ranker_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("lightgbm") is not None


def select_stage2(results: list[dict], metric: str, k: int, truth_eval: sp.csr_matrix, n_items: int,
                  n_allowed: int, cold_items: np.ndarray, features: Features, eval_users: np.ndarray,
                  hist_len: np.ndarray, mode: str = "auto", seed: int = 0, threads: int = 1,
                  verbose: bool = False) -> Optional[dict[str, Any]]:
    """Try a blend and a ranker on the first-stage candidates (U-25, U-26). Returns the
    chosen second stage (components, weights or ranker, cross-fitted metrics) and the
    estimates of every option, or None when there is nothing to try."""
    name = metric.split("@")[0]
    if name == "coverage" or mode == "off":
        return None
    per_algo: dict[str, dict] = {}
    for r in results:
        if "error" in r or r.get("cands") is None:
            continue
        a = r["algorithm"]
        if a not in per_algo or r["metrics"].get(metric, -1) > per_algo[a]["metrics"].get(metric, -1):
            per_algo[a] = r
    comps = sorted(per_algo.values(), key=lambda r: -r["metrics"].get(metric, -1.0))
    comps = [c for c in comps if c["algorithm"] not in ("popularity",)][:MAX_COMPONENTS]
    if len(comps) < 2 and mode != "ranker":
        return None
    if not comps:
        return None
    cands = [c["cands"] for c in comps]
    urow, items, F = pool(cands, n_items)
    labels = _labels(urow, items, truth_eval)
    n_users = cands[0].idx.shape[0]
    best_single = comps[0]["metrics"].get(metric, 0.0)
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 2, n_users)
    estimates: dict[str, Any] = {"best_single": {"algorithm": comps[0]["algorithm"], metric: best_single}}
    choice: dict[str, Any] = {"kind": None, "components": [(c["algorithm"], c["params"]) for c in comps]}

    def crossfit(score_fn) -> dict[str, float]:
        """Metrics over all users with each half scored by what was learned on the other."""
        scores = np.zeros(len(urow), dtype=np.float32)
        for f in (0, 1):
            scores[fold[urow] == f] = score_fn(fold[urow] != f, fold[urow] == f)
        return rows_metrics(urow, items, scores, np.ones(n_users, bool), truth_eval, k, n_allowed, cold_items)

    # ---- blend ------------------------------------------------------------------------------
    blend_metrics, weights = None, None
    if len(comps) >= 2 and mode in ("auto", "blend"):
        Z = F[:, 0::2]
        grid = _simplex(len(comps))

        def best_w(rows_mask):
            users_mask = np.zeros(n_users, bool)
            users_mask[np.unique(urow[rows_mask])] = True
            vals = [rows_metrics(urow, items, Z @ w, users_mask, truth_eval, k, n_allowed, cold_items).get(metric, 0)
                    for w in grid]
            return grid[int(np.argmax(vals))]

        blend_metrics = crossfit(lambda tr, te: Z[te] @ best_w(tr))
        weights = best_w(np.ones(len(urow), bool))
        estimates["blend"] = {"weights": [round(float(w), 2) for w in weights],
                              **{m: round(v, 5) for m, v in blend_metrics.items()}}
        if verbose:
            print(f"Blend of {', '.join(c['algorithm'] for c in comps)}: {metric}="
                  f"{blend_metrics.get(metric, 0):.4f} (cross-fitted; best single {best_single:.4f})", flush=True)

    # ---- ranker -----------------------------------------------------------------------------
    ranker_metrics, ranker = None, None
    if mode in ("auto", "ranker") and ranker_installed():
        df = features.frame(eval_users[urow], hist_len[urow], items, F, len(comps))

        def fit_score(tr, te):
            model = fit_ranker(df[tr].reset_index(drop=True), labels[tr], urow[tr], k, seed, threads)
            return model.predict(df[te].reset_index(drop=True)).astype(np.float32)

        ranker_metrics = crossfit(fit_score)
        estimates["ranker"] = {m: round(v, 5) for m, v in ranker_metrics.items()}
        if verbose:
            print(f"LightGBM ranker on {len(urow):,} candidates: {metric}="
                  f"{ranker_metrics.get(metric, 0):.4f} (cross-fitted)", flush=True)
        options = [("ranker", ranker_metrics)] + ([("blend", blend_metrics)] if blend_metrics else [])
        best_kind, best_m = max(options, key=lambda o: o[1].get(metric, 0))
        if best_kind == "ranker" and (mode == "ranker" or best_m.get(metric, 0) > best_single * (1 + MIN_GAIN)):
            ranker = fit_ranker(df, labels, urow, k, seed, threads)
    elif mode == "ranker":
        log.warning("The ranker needs LightGBM: pip install \"medley-waters[boosting]\"")

    if ranker is not None:
        choice.update(kind="ranker", ranker=ranker, metrics=ranker_metrics, n_rows=int(len(urow)),
                      columns=list(df.columns))
        if weights is not None:
            choice["weights"] = weights
    elif blend_metrics is not None and (mode == "blend" or blend_metrics.get(metric, 0) > best_single * (1 + MIN_GAIN)):
        choice.update(kind="blend", weights=weights, metrics=blend_metrics)
    choice["estimates"] = estimates
    return choice


# ---- the model used after training ---------------------------------------------------------
class Stage2Model(RecModel):
    """First-stage models refitted on all data + the learned blend weights or ranker. Its
    scores cover every item: the blend everywhere; with a ranker, the ranker's order for
    each user's candidates, ahead of the blend order for the rest."""
    name = "stage2"
    handles_cold_items = True
    takes_exclude = True  # left-out items must not fill the candidate pool

    def __init__(self, components: list[RecModel], kind: str, weights: Optional[np.ndarray] = None,
                 ranker: Any = None, features: Optional[Features] = None, allowed: Optional[np.ndarray] = None,
                 cold: Any = None, pool_size: int = POOL) -> None:
        self.components = components
        self.kind = kind
        self.weights = np.asarray(weights if weights is not None else np.ones(len(components)) / len(components),
                                  dtype=np.float32)
        self.ranker = ranker
        self.features = features
        self.allowed = allowed
        self.cold = cold
        self.pool_size = pool_size
        self.params = {"kind": kind, "components": [c.name for c in components],
                       "weights": [round(float(w), 2) for w in self.weights]}
        self.device_used = "gpu" if any(c.device_used == "gpu" for c in components) else "cpu"
        self.fit_seconds = float(sum(c.fit_seconds for c in components))
        self.uses_order = any(getattr(c, "uses_order", False) for c in components)

    @property
    def label(self) -> str:
        return ("ranker" if self.kind == "ranker" else "blend") + "(" + "+".join(c.name for c in self.components) + ")"

    def score(self, H, users=None, sequences: Optional[list] = None,
              exclude: Optional[sp.csr_matrix] = None, **_) -> np.ndarray:
        H = H.tocsr()
        users = np.full(H.shape[0], -1) if users is None else np.asarray(users)
        n_items = H.shape[1]
        cands, Zs = [], []
        for c in self.components:
            kw = {"sequences": sequences} if sequences is not None and getattr(c, "uses_order", False) else {}
            S = np.array(c.score(H, users, **kw), dtype=np.float32, copy=True)
            if self.cold is not None and not getattr(c, "handles_cold_items", False):
                self.cold.apply(S)
            if self.allowed is not None:
                S[:, ~self.allowed] = -np.inf
            if exclude is not None and exclude.nnz:
                r, cidx = exclude.nonzero()
                S[r, cidx] = -np.inf
            fin = np.isfinite(S)
            cnt = np.maximum(fin.sum(1), 1)
            mu = np.where(fin, S, 0.0).sum(1) / cnt
            sd = np.sqrt(np.maximum(np.where(fin, (S - mu[:, None]) ** 2, 0.0).sum(1) / cnt, 1e-12))
            Z = (S - mu[:, None]) / np.maximum(sd[:, None], 1e-6)
            Zs.append(np.where(fin, Z, -np.inf))
            if self.kind == "ranker":
                i, v = top_k(S, self.pool_size)
                cands.append(Candidates(i.astype(np.int32), v, mu.astype(np.float32), sd.astype(np.float32)))
        used = [(w, Z) for w, Z in zip(self.weights, Zs) if w > 0] or [(1.0, Zs[0])]
        out = sum(w * Z for w, Z in used)  # -inf (not allowed, already had) stays -inf
        out = np.where(np.isfinite(out), out, -np.inf).astype(np.float32)
        if self.kind != "ranker":
            return out
        urow, items, F = pool(cands, n_items)
        ok = np.isfinite(out[urow, items])
        urow, items, F = urow[ok], items[ok], F[ok]
        hist = np.diff(H.indptr)
        df = self.features.frame(users[urow], hist[urow], items, F, len(self.components))
        pred = self.ranker.predict(df).astype(np.float32) if len(df) else np.zeros(0, np.float32)
        res = np.where(np.isfinite(out), out - 1e6, -np.inf).astype(np.float32)
        res[urow, items] = pred
        return res

    def item_vectors(self):
        for c in self.components:
            v = c.item_vectors()
            if v is not None and getattr(c, "name", "") != "ease":
                return v
        return None

    def describe(self) -> dict[str, Any]:
        return {"algorithm": self.label, "params": self.params, "device_used": self.device_used,
                "fit_seconds": round(self.fit_seconds, 3)}
