"""Training, selecting, saving and using a recommender (SPEC U-6 .. U-16).

    from medley_waters.recommend import train_recommender, load_recommender

    rec = train_recommender("ratings.csv", items="movies.csv")   # auto: compare, pick, refit
    rec.recommend(user="42", k=10)          # DataFrame: user, rank, item, score
    rec.recommend(items=["1193", "661"])    # for an anonymous history
    rec.similar("1193")                     # items like this one
    rec.save("mw-models/movies-recommender")

Candidates are trained and evaluated as parallel Ray tasks on the training part of the
split; the best by the selection metric is refitted on all interactions in a Ray task.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .cold import (ITEM_TEXT, ColdItems, ItemContent, UserFeatures, build_item_content,
                   feature_id_column, neighbour_popularity)
from .data import Interactions, load_interactions, read_table, repeats_mode
from .evaluate import EvalContext, evaluate, parse_metric, score_histories, top_k
from .models import ALGORITHMS, MODELS, RecModel, make_model, sample_params
from .periods import Period, take_period, times_matrix

log = logging.getLogger("medley_waters")

MARKER = "recommender.json"
MAX_EVAL_USERS = 10_000
MAX_COLD_EVAL_USERS = 2_000
EASE_ALONE = 8_000       # items from which EASE runs alone
MIN_STAGE2_USERS = 100   # fewer users in the period before the test cannot teach a second stage


def list_recommenders() -> list[dict[str, Any]]:
    return [{"key": k, **v} for k, v in ALGORITHMS.items()]


def _say(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, flush=True)


def _batch_rows(n_items: int) -> int:
    return int(max(1, min(1024, 2**24 // max(1, n_items))))


def _context(period: Period, content: Optional[ItemContent], cold_weight: float, k: int, repeats: bool,
             max_users: int, rng: np.random.Generator) -> Optional[EvalContext]:
    """What a model is scored on in this period; None when no user can be scored."""
    users, warm = period.users(), period.warm
    if not len(users):
        return None
    if len(users) > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    cold = ColdItems(content, warm, weight=cold_weight) if content is not None else None
    allowed = warm.copy()
    if cold is not None:
        allowed[cold.items] = True
    return EvalContext(H=period.X, users=users, truth=period.truth, allowed=allowed, cold_items=~warm, k=k,
                       cold=cold, batch=_batch_rows(len(warm)), seen=period.seen, exclude_seen=not repeats)


def _fit_eval_task(name: str, params: dict, X, times, ctx: Optional[EvalContext], device: Optional[str],
                   seed: int, threads: int, side=None, keep: int = 0) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, threads))
    out: dict[str, Any] = {"algorithm": name, "params": params}
    try:
        model = make_model(name, params).fit(X, times, device=device, seed=seed, side=side)
        t0 = time.perf_counter()
        if ctx is not None and keep:
            out["metrics"], out["cands"] = evaluate(model, ctx, keep)  # for the second stage (U-25)
        else:
            out["metrics"] = evaluate(model, ctx) if ctx is not None else {}
        out["eval_seconds"] = round(time.perf_counter() - t0, 3)
        out.update(fit_seconds=round(model.fit_seconds, 3), device_used=model.device_used)
        for extra in ("epochs_run", "loss_used"):
            if getattr(model, extra, None) is not None:
                out[extra] = getattr(model, extra)
    except Exception as exc:  # one failing candidate must not sink the comparison
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _fit_task(name: str, params: dict, X, times, device: Optional[str], seed: int, threads: int,
              side=None) -> RecModel:
    import torch

    torch.set_num_threads(max(1, threads))
    return make_model(name, params).fit(X, times, device=device, seed=seed, side=side)


def _resources(name: str, cpus: int = 1, threads: int = 1, n_items: int = 0) -> dict[str, Any]:
    """Ray resources of one candidate. Neural models on a CPU need several threads, so
    they reserve half the CPUs (U-20). EASE holds two items x items matrices: with many items
    it takes the whole machine, so that one is in memory at a time. The others take one CPU each."""
    from ..devices import cluster_gpus

    gpu = ALGORITHMS[name]["gpu"] and cluster_gpus() >= 1
    n_cpu = max(1, cpus // 2, threads) if ALGORITHMS[name].get("neural") and not gpu else 1
    if name == "ease" and not gpu and n_items > EASE_ALONE:
        n_cpu = max(1, min(cpus, os.cpu_count() or 1))
    return {"num_cpus": n_cpu, "num_gpus": 1 if gpu else 0}


def neural_mode(value: Optional[str] = None) -> str:
    """auto | on | off: whether auto mode includes the neural models (U-20)."""
    v = (value or os.environ.get("MW_NEURAL") or "auto").lower()
    if v not in ("auto", "on", "off"):
        raise ValueError(f"neural must be auto, on or off, got {v!r}")
    return v


def _ensure_ray() -> None:
    import ray

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False,
                 logging_level=logging.ERROR)


def train_recommender(
    interactions: Any, *, items: Any = None, users: Any = None,
    user_col: Optional[str] = None, item_col: Optional[str] = None, rating_col: Optional[str] = None,
    time_col: Optional[str] = None, item_id_col: Optional[str] = None, user_id_col: Optional[str] = None,
    feedback: str = "auto", positive_threshold: Optional[float] = None,
    algorithm: str = "auto", candidates: Optional[Iterable[str]] = None,
    params: Optional[dict[str, Any]] = None, configs: Optional[list[tuple]] = None, k: int = 10, metric: str = "ndcg@10",
    split: str = "auto", test_size: float = 0.2, tune: int = 0, item_text: str = "auto",
    neural: Optional[str] = None, repeats: str = "auto", stage2: str = "auto", genre_col: Optional[str] = None,
    item_text_model: Optional[str] = None,
    cold_weight: float = 1.0, max_eval_users: int = MAX_EVAL_USERS, device: Optional[str] = None,
    seed: int = 0, verbose: bool = False, data_name: Optional[str] = None,
) -> "Recommender":
    """Train a recommender from an interactions table (path or DataFrame). Every option
    has a default (A-3): only ``interactions`` is required. ``configs`` compares exactly these
    (algorithm, params) pairs instead of ``algorithm``, ``candidates`` and ``tune``; with a weight as
    a third part of each, the result is the blend with these weights (U-36)."""
    import ray

    from .stage2 import (POOL, STAGE2, Features, Shortlist, Stage2Model, best_components, encode_columns,
                         given_blend, select_stage2)

    if stage2 not in STAGE2:
        raise ValueError(f"stage2 must be one of {STAGE2}, got {stage2!r}")
    if item_text not in ITEM_TEXT:
        raise ValueError(f"item_text must be one of {ITEM_TEXT}, got {item_text!r}")
    sel_name, sel_k = parse_metric(metric, k)
    metric = f"{sel_name}@{sel_k}"
    k_eval = max(k, sel_k)
    t_start = time.perf_counter()

    # ---- data ---------------------------------------------------------------------------
    raw = read_table(interactions)
    items_df = read_table(items) if items is not None else None
    users_df = read_table(users) if users is not None else None
    # item and user files keep their ids exactly as written too (D-4)
    from .data import _ids

    probe_cols = None
    extra_items = None
    if items_df is not None:
        from .data import detect_columns

        probe_cols = detect_columns(raw, user_col, item_col, None if rating_col in ("none", "") else rating_col,
                                    None if time_col in ("none", "") else time_col)
        item_id_col = feature_id_column(items_df, probe_cols.item, "item", item_id_col)
        items_df = items_df.copy()
        items_df[item_id_col] = _ids(items, items_df, item_id_col).to_numpy(dtype=object) \
            if not isinstance(items, pd.DataFrame) else items_df[item_id_col]
        extra_items = items_df[item_id_col]
    inter = load_interactions(interactions, frame=raw,
                              user_col=user_col, item_col=item_col, value_col=rating_col, time_col=time_col,
                              feedback=feedback, positive_threshold=positive_threshold,
                              extra_items=extra_items)
    _say(verbose, f"Read {inter.rows:,} rows: {inter.n_users:,} users, {inter.n_items:,} items, "
                  f"{len(inter.users):,} user-item pairs ({inter.feedback['feedback']} feedback: "
                  f"{inter.feedback['reason']})")
    rep_on, rep_reason = repeats_mode(repeats, inter)
    _say(verbose, f"Repeats: {rep_reason}")
    code_of_item = {str(v): i for i, v in enumerate(inter.item_ids)}
    code_of_user = {str(v): i for i, v in enumerate(inter.user_ids)}
    content: Optional[ItemContent] = None
    if items_df is not None:
        content = build_item_content(items_df, item_id_col, code_of_item, inter.n_items, item_text,
                                     model=item_text_model)
        if content is not None:
            _say(verbose, f"Item file: {content.describe()['items_described']:,} items described "
                          f"({content.method}{', ' + content.model if content.model else ''})")
    ufeats: Optional[UserFeatures] = None
    if users_df is not None:
        user_id_col = feature_id_column(users_df, inter.columns.user, "user", user_id_col)
        users_df = users_df.copy()
        if not isinstance(users, pd.DataFrame):
            users_df[user_id_col] = _ids(users, users_df, user_id_col).to_numpy(dtype=object)
        ufeats = UserFeatures(users_df, user_id_col)

    # ---- candidates -----------------------------------------------------------------------
    blend_weights: Optional[list[float]] = None
    n_items = inter.n_items
    if configs is not None:
        parts = [tuple(c) for c in configs]
        if len({len(c) for c in parts}) > 1 or any(len(c) not in (2, 3) for c in parts):
            raise ValueError("configs holds (algorithm, params) pairs, or (algorithm, params, weight) for all of them")
        blend_weights = [float(c[2]) for c in parts] if parts and len(parts[0]) == 3 else None
        if blend_weights and (min(blend_weights) <= 0 or len(blend_weights) < 2):
            raise ValueError("A blend needs two or more settings, each with a weight above 0")
        configs = [(c[0], dict(c[1] or {})) for c in parts]
        if not configs or algorithm != "auto" or candidates or params or tune:
            raise ValueError("configs names every setting to compare: leave algorithm, candidates, params and tune out")
        names = list(dict.fromkeys(n for n, _ in configs))
    elif algorithm != "auto":
        names = [algorithm]
    elif candidates:
        names = list(candidates)
    else:
        use_neural = neural_mode(neural) != "off"
        names = [n for n, a in ALGORITHMS.items()
                 if not (a.get("needs_time") and inter.times is None)
                 and not (a.get("max_items") and n_items > a["max_items"])
                 and not (a.get("min_items") and n_items <= a["min_items"])
                 and not (a.get("needs_repeats") and not rep_on)
                 and not a.get("opt_in")
                 and (use_neural or not a.get("neural"))]
    for n in names:
        if n not in MODELS:
            raise ValueError(f"Unknown recommendation algorithm {n!r}; options: {sorted(MODELS)}")
        if ALGORITHMS[n].get("needs_time") and inter.times is None:
            raise ValueError(f"{n} needs a time column")
    if configs is None:
        base = dict((params or {}) if algorithm != "auto" else {})
        configs = [(n, {**base, **p}) for n in names for p in sample_params(n, tune, seed)]

    # ---- split and evaluate ----------------------------------------------------------------
    period = take_period(inter, repeats=rep_on, split=split, test_size=test_size, seed=seed)
    X_tr, warm_tr = period.X, period.warm
    rng = np.random.default_rng(seed)
    ctx = _context(period, content, cold_weight, k_eval, rep_on, max_eval_users, rng)
    eval_users, cold_users = period.users(), period.users(with_history=False)
    if ctx is not None:
        eval_users = ctx.users
    if ctx is None and len(configs) > 1:
        raise ValueError("Not enough data to compare algorithms: no user has both a training history "
                         "and a relevant test interaction. Pick one with --algorithm, or give more data")
    if ctx is not None:
        _say(verbose, f"Split: {period.scheme}; evaluating {len(configs)} configuration(s) on "
                      f"{len(eval_users):,} users ({metric})")

    _ensure_ray()
    cpus = int(ray.cluster_resources().get("CPU", os.cpu_count() or 1))
    threads = max(1, cpus // max(1, min(len(configs), cpus)))
    side = None
    if any(MODELS[n].uses_side for n, _ in configs):
        from .neural import build_side

        side = build_side(content, ufeats, inter.user_ids, inter.n_users, inter.n_items, seed=seed)
    X_ref, ctx_ref, side_ref = ray.put(X_tr), ray.put(ctx), ray.put(side)
    T_ref = {kind: ray.put(T) for kind, T in period.times.items()}

    def task_threads(n: str) -> int:
        return max(threads, _resources(n, cpus, threads, inter.n_items)["num_cpus"])

    keep = POOL if (stage2 != "off" and ctx is not None and len({n for n, _ in configs}) >= 2) \
        or (stage2 == "ranker" and ctx is not None) or blend_weights else 0
    if blend_weights and ctx is None:
        raise ValueError("Not enough data: no user has both a training history and a relevant test interaction")
    task = ray.remote(_fit_eval_task)
    futures = [task.options(**_resources(n, cpus, threads, inter.n_items)).remote(
        n, p, X_ref, T_ref[MODELS[n].times_kind], ctx_ref, device, seed, task_threads(n), side_ref, keep)
        for n, p in configs]
    results = ray.get(futures)
    ok = [r for r in results if "error" not in r]
    if not ok:
        raise RuntimeError("Every algorithm failed: " + "; ".join(f"{r['algorithm']}: {r['error']}" for r in results))
    for r in results:
        if "error" in r:
            log.warning("%s failed: %s", r["algorithm"], r["error"])
    best = max(ok, key=lambda r: (r["metrics"].get(metric, -1.0), -configs.index((r["algorithm"], r["params"]))))

    # second stage: a blend of the best models or a learned ranker, when it measures better
    choice = None
    item_enc = user_enc = None
    comps = ok if blend_weights else best_components(ok, metric, stage2) if keep else []
    if blend_weights and len(ok) < len(configs):
        raise RuntimeError("Part of the blend failed: " + "; ".join(
            f"{r['algorithm']}: {r['error']}" for r in results if "error" in r))
    if comps:
        item_enc = encode_columns(items_df, item_id_col, code_of_item, inter.n_items, "item_")
        user_enc = encode_columns(users_df, user_id_col, code_of_user, inter.n_users, "user_")

        def shortlist(p: Period, c: EvalContext, cands: list) -> Shortlist:
            return Shortlist.of(cands, p.truth[c.users], c.users, np.diff(p.X.indptr)[c.users],
                                Features(p.X, p.times["last"], item_enc, user_enc))

        before = None
        if blend_weights:
            choice = given_blend(ok, blend_weights, metric, k_eval, shortlist(period, ctx, [c["cands"] for c in ok]),
                                 int(ctx.allowed.sum()), ctx.cold_items)
        elif period.scheme.startswith("time"):  # learn it on the period before the test (U-25)
            earlier = take_period(period.learn, repeats=rep_on, split="time", test_size=test_size, seed=seed)
            ctx_b = _context(earlier, content, cold_weight, k_eval, rep_on, max_eval_users, np.random.default_rng(seed))
            if ctx_b is not None and len(ctx_b.users) >= MIN_STAGE2_USERS:
                _say(verbose, f"Second stage: {', '.join(c['algorithm'] for c in comps)} on the period before the test")
                Xb, cb, tb = ray.put(earlier.X), ray.put(ctx_b), {q: ray.put(T) for q, T in earlier.times.items()}
                done = ray.get([task.options(**_resources(n, cpus, threads, inter.n_items)).remote(
                    n, p, Xb, tb[MODELS[n].times_kind], cb, device, seed, task_threads(n), side_ref, POOL)
                    for n, p in ((c["algorithm"], c["params"]) for c in comps)])
                if not any("error" in r for r in done):
                    before = shortlist(earlier, ctx_b, [r["cands"] for r in done])
        if not blend_weights and (before is not None or stage2 != "auto" or not period.scheme.startswith("time")):
            choice = select_stage2(comps, metric, k_eval, shortlist(period, ctx, [c["cands"] for c in comps]), before,
                                   int(ctx.allowed.sum()), ctx.cold_items, mode=stage2, seed=seed, threads=cpus,
                                   verbose=verbose)
    # diversity / calibration dials: what they cost and buy, on the best model's candidates
    from .rerank import Reranker, find_genre_column, genre_matrix, tradeoff

    genre_col = find_genre_column(items_df, item_id_col, genre_col)
    genres = genre_matrix(items_df, item_id_col, genre_col, code_of_item, n_items) if genre_col else (None, None)
    rerank_report = None
    best_c = best.get("cands")
    if best_c is not None:
        rr_tr = Reranker(content.vectors if content is not None else None, X_tr, genres[0], genres[1], genre_col)
        rerank_report = tradeoff(rr_tr, best_c, period.truth[eval_users], X_tr[eval_users], k_eval,
                                 int(ctx.allowed.sum()),
                                 metric, seed=seed)
    for r in results:
        r.pop("cands", None)
    # cold users: what a user with no history gets (popularity, or neighbours by user file)
    cold_user_metrics: dict[str, Any] = {}
    if len(cold_users) and ctx is not None:
        cu = cold_users if len(cold_users) <= MAX_COLD_EVAL_USERS else \
            np.sort(rng.choice(cold_users, MAX_COLD_EVAL_USERS, replace=False))
        pop = make_model("popularity").fit(X_tr).pop
        S = np.tile(pop, (len(cu), 1))
        S[:, ~warm_tr] = -np.inf
        from .evaluate import ranking_metrics

        cold_user_metrics["popularity"] = ranking_metrics(top_k(S, k_eval)[0], period.truth[cu], k_eval,
                                                          int(warm_tr.sum()))
        if ufeats is not None:
            S2 = np.empty_like(S)
            for j, u in enumerate(cu):
                v = neighbour_popularity(ufeats, str(inter.user_ids[u]), X_tr, code_of_user)
                S2[j] = v if v is not None else pop
            S2[:, ~warm_tr] = -np.inf
            cold_user_metrics["similar_users"] = ranking_metrics(top_k(S2, k_eval)[0], period.truth[cu], k_eval,
                                                                 int(warm_tr.sum()))
        cold_user_metrics["users"] = int(len(cu))

    # ---- refit the winner on everything --------------------------------------------------------
    _say(verbose, f"Best: {best['algorithm']} {best['params'] or ''} {metric}="
                  f"{best['metrics'].get(metric, float('nan')):.4f}; refitting on all interactions")
    X_all = inter.matrix(inter.relevant)
    T_all = times_matrix(inter, inter.relevant, MODELS[best["algorithm"]].times_kind)
    res = _resources(best["algorithm"])
    if not res["num_gpus"]:
        res["num_cpus"] = max(1, cpus)  # nothing else runs now: all threads to the refit
    fit = ray.remote(_fit_task).options(**res)
    if choice is not None and choice.get("kind"):
        comps = choice["components"]
        _say(verbose, f"Second stage: {choice['kind']} of {', '.join(a for a, _ in comps)}; refitting them "
                      f"on all interactions")
        share = max(1, cpus // len(comps))
        futs = []
        for a, p in comps:
            r_ = _resources(a, cpus, share, inter.n_items)
            if not r_["num_gpus"]:
                r_["num_cpus"] = max(share, r_["num_cpus"] if a == "ease" else 1)
            futs.append(ray.remote(_fit_task).options(**r_).remote(
                a, p, X_all, times_matrix(inter, inter.relevant, MODELS[a].times_kind), device, seed,
                max(share, int(r_["num_cpus"])), side_ref))
        components = ray.get(futs)
        model = components[0]
    else:
        model = ray.get(fit.remote(best["algorithm"], best["params"], X_all, T_all, device, seed,
                                   max(1, cpus), side_ref))
    leaderboard = sorted(
        [{"algorithm": r["algorithm"], "params": r["params"], **r.get("metrics", {}),
          "fit_seconds": r.get("fit_seconds"), "device_used": r.get("device_used"),
          **{x: r[x] for x in ("epochs_run", "loss_used") if x in r},
          **({"error": r["error"]} if "error" in r else {})} for r in results],
        key=lambda r: -(r.get(metric) if r.get(metric) is not None else -1.0))
    rec = Recommender(model=model, inter=inter, content=content, user_features=ufeats,
                      cold_weight=cold_weight, items_df=items_df, item_id_col=item_id_col)
    rec.repeats = rep_on
    vec = content.vectors if content is not None else (
        model.item_vectors() if getattr(model, "name", "") not in ("ease", "sparse_ease") else None)
    rec.reranker = Reranker(vec, rec.X, genres[0], genres[1], genre_col)
    stage2_report = None
    if choice is not None:
        stage2_report = {"chosen": choice.get("kind") or "none (no gain of at least 1% over the best single model)",
                         "components": [{"algorithm": a, "params": p} for a, p in choice["components"]],
                         "estimates": choice["estimates"]}
    if choice is not None and choice.get("kind"):
        feats_all = Features(X_all, times_matrix(inter, inter.relevant, "last"), item_enc, user_enc)
        rec.model = model = Stage2Model(components, choice["kind"], weights=choice.get("weights"),
                                        ranker=choice.get("ranker"), features=feats_all, allowed=rec.allowed,
                                        cold=rec.cold)
        best = {"algorithm": model.label, "metrics": choice["metrics"], "params": model.params}
    if choice is not None:
        for a, est in (("blend", choice["estimates"].get("blend")), ("ranker", choice["estimates"].get("ranker"))):
            if est:
                leaderboard.append({"algorithm": a, "params": {"components": [c for c, _ in choice["components"]],
                                                              **({"weights": est["weights"]} if "weights" in est else {})},
                                    **{m: v for m, v in est.items() if m != "weights"},
                                    "note": choice["estimates"]["how"]})
        leaderboard.sort(key=lambda r: -(r.get(metric) if r.get(metric) is not None else -1.0))
    # U-13: a user file is used for new users only when it measured better than popularity
    if ufeats is not None and cold_user_metrics.get("similar_users"):
        better = cold_user_metrics["similar_users"].get(metric, 0) > cold_user_metrics["popularity"].get(metric, 0)
        rec.cold_user_strategy = "similar_users" if better else "popular"
        cold_user_metrics["chosen"] = rec.cold_user_strategy
    rec.report = {
        "paradigm": "recommendation", "task": "recommendation", "algorithm": best["algorithm"],
        "stage2": stage2_report,
        "rerank_tradeoff": rerank_report,
        "params": model.params, "metric": metric, "k": k,
        "metrics": best.get("metrics", {}),
        "baseline": next((r["metrics"] for r in ok if r["algorithm"] == "popularity" and not r["params"]), None),
        "repeats": {"on": rep_on, "reason": rep_reason},
        "validation": {"scheme": period.scheme, **period.detail, **(ctx.describe() if ctx else {}),
                       "cold_users_in_test": int(len(cold_users))},
        "cold_users": cold_user_metrics or None,
        "data": {**inter.summary(), "source": data_name or (str(interactions) if not isinstance(interactions, pd.DataFrame) else "DataFrame")},
        "item_content": content.describe() if content is not None else None,
        "user_features": ufeats.describe() if ufeats is not None else None,
        "leaderboard": leaderboard, "device_used": model.device_used,
        "train_seconds": round(time.perf_counter() - t_start, 2),
        "target": inter.columns.item,
    }
    return rec


class Recommender:
    """A trained recommender plus everything needed to use it: id mappings, histories
    (to leave out seen items), cold-start content and the report."""

    def __init__(self, model: RecModel, inter: Interactions, content: Optional[ItemContent] = None,
                 user_features: Optional[UserFeatures] = None, cold_weight: float = 1.0,
                 items_df: Optional[pd.DataFrame] = None, item_id_col: Optional[str] = None) -> None:
        self.model = model
        self.X = inter.matrix(inter.relevant)   # liked pairs: the histories models score
        self.seen = inter.matrix()              # every pair: left out of recommendations
        self.user_ids = inter.user_ids
        self.item_ids = inter.item_ids
        self.columns = inter.columns
        self.feedback = inter.feedback
        self.user_code = {str(v): i for i, v in enumerate(self.user_ids)}
        self.item_code = {str(v): i for i, v in enumerate(self.item_ids)}
        self.content = content
        self.user_features = user_features
        warm = np.asarray((self.X > 0).sum(axis=0)).ravel() > 0
        self.cold = ColdItems(content, warm, weight=cold_weight) if content is not None else None
        self.allowed = warm.copy()
        if self.cold is not None:
            self.allowed[self.cold.items] = True
        self.popularity = make_model("popularity").fit(self.X).pop
        self.item_info: Optional[pd.DataFrame] = None
        if items_df is not None and item_id_col:
            info = items_df.drop_duplicates(subset=[item_id_col], keep="last").copy()
            info["_code"] = info[item_id_col].map(lambda v: self.item_code.get(str(v), -1))
            info = info[info["_code"] >= 0].set_index("_code").drop(columns=[item_id_col])
            self.item_info = info
        self.report: dict[str, Any] = {}
        self.repeats = False  # U-22: True = items the user already had may be recommended again
        self.reranker = None  # U-27: diversity / calibration dials
        self.cold_user_strategy = "similar_users" if user_features is not None else "popular"

    # ---- lookups ------------------------------------------------------------------------
    @property
    def user_col(self) -> str:
        return self.columns.user

    @property
    def item_col(self) -> str:
        return self.columns.item

    def _item_codes(self, items: Iterable[Any], strict: bool = True) -> list[int]:
        codes, missing = [], []
        for it in items:
            c = self.item_code.get(str(it))
            (codes.append(c) if c is not None else missing.append(it))
        if missing and strict and not codes:
            raise KeyError(f"Unknown item(s): {missing[:5]}")
        return codes

    def display_columns(self) -> list[str]:
        """Item file columns worth showing next to recommendations (titles, names)."""
        if self.item_info is None:
            return []
        cols = list(self.item_info.columns)
        named = [c for c in cols if any(w in str(c).lower() for w in ("title", "name"))]
        return named[:1] or [c for c in cols if self.item_info[c].dtype == object][:1]

    # ---- recommending -------------------------------------------------------------------
    def _scores_for(self, user: Any = None, items: Optional[Iterable[Any]] = None,
                    exclude_seen: bool = False) -> tuple[np.ndarray, str, sp.csr_matrix]:
        n = len(self.item_ids)
        if items is not None:
            codes = self._item_codes(items)
            H = sp.csr_matrix((np.ones(len(codes), np.float32), (np.zeros(len(codes), int), codes)), shape=(1, n))
            S = score_histories(self.model, H, None, allowed=self.allowed, cold=self.cold,
                                sequences=[codes],  # in the order given (sequential models)
                                exclude=H if exclude_seen else None)
            return S[0], "history", H
        code = self.user_code.get(str(user))
        if code is not None and self.X[code].nnz:
            H = self.X[code]
            return score_histories(self.model, H, np.array([code]), allowed=self.allowed, cold=self.cold,
                                   exclude=self.seen[code] if exclude_seen else None)[0], "history", H
        empty = sp.csr_matrix((1, n), dtype=np.float32)
        if self.user_features is not None and getattr(self, "cold_user_strategy", "") == "similar_users":
            v = neighbour_popularity(self.user_features, str(user), self.X, self.user_code)
            if v is not None:
                v = v.copy()
                v[~self.allowed] = -np.inf
                v[self.cold.items if self.cold is not None else []] = -np.inf
                return v, "similar_users", empty
        v = self.popularity.copy()
        v[~(np.asarray((self.X > 0).sum(axis=0)).ravel() > 0)] = -np.inf
        return v, "popular", empty

    def recommend(self, user: Any = None, *, items: Optional[Iterable[Any]] = None, k: int = 10,
                  exclude_seen: Optional[bool] = None, with_columns: Optional[list[str]] = None,
                  diversity: float = 0.0, calibrate: float = 0.0) -> pd.DataFrame:
        """Top-k items for a user id, or for an anonymous history given as ``items``.
        Columns: <user column> (when a user is given), rank, <item column>, score.
        ``exclude_seen``: None = leave out items the user already had unless the
        recommender was trained with repeats on (U-22). ``diversity`` and ``calibrate``
        (0..1, U-27) re-order the best 100 candidates for variety / genre balance."""
        self._check_dials(diversity, calibrate)
        if user is None and items is None:
            raise ValueError("Give a user or a list of items")
        exclude_seen = self._exclude(exclude_seen)
        S, how, H = self._scores_for(user, items, exclude_seen)
        if exclude_seen:
            code = self.user_code.get(str(user)) if items is None else None
            seen = self.seen[code].indices if code is not None else H.indices
            S[seen] = -np.inf
        idx, vals = self._pick(S, k, diversity, calibrate, H)
        out = pd.DataFrame({"rank": np.arange(1, len(idx) + 1), self.item_col: self.item_ids[idx],
                            "score": vals.astype(float)})
        if user is not None:
            out.insert(0, self.user_col, self._user_value(user))
        out.attrs["source"] = how
        return self._with_info(out, idx, with_columns)

    def _user_value(self, user: Any) -> Any:
        code = self.user_code.get(str(user))
        return self.user_ids[code] if code is not None else user

    def _with_info(self, out: pd.DataFrame, idx: np.ndarray, cols: Optional[list[str]]) -> pd.DataFrame:
        if not cols or self.item_info is None:
            return out
        bad = [c for c in cols if c not in self.item_info.columns]
        if bad:
            raise KeyError(f"Unknown item column(s) {bad}; item file columns: {list(self.item_info.columns)}")
        info = self.item_info.reindex(idx)[cols].reset_index(drop=True)
        for c in cols:
            out[c] = info[c].to_numpy()
        return out

    def _check_dials(self, diversity: float, calibrate: float) -> None:
        for name, v in (("diversity", diversity), ("calibrate", calibrate)):
            if not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {v}")
        if calibrate and not (getattr(self, "reranker", None) is not None and self.reranker.can_calibrate):
            raise ValueError("calibrate needs genres: train with an item file that has a genre, category or "
                             "tags column (or name it with --genre-col)")

    def _pick(self, S: np.ndarray, k: int, diversity: float, calibrate: float,
              H: Optional[sp.csr_matrix]) -> tuple[np.ndarray, np.ndarray]:
        """Best k of one score row; with a dial on, re-ranked from the best 100 (U-27)."""
        rr = getattr(self, "reranker", None)
        dial = rr is not None and (diversity > 0 or calibrate > 0)
        from .rerank import CANDIDATES

        idx, vals = top_k(S[None, :], max(k, CANDIDATES) if dial else k)
        keep = np.isfinite(vals[0])
        idx, vals = idx[0][keep], vals[0][keep]
        if dial:
            idx, vals = rr.rerank(idx, vals, k, diversity=diversity, calibrate=calibrate, history=H)
        return idx, vals

    def _exclude(self, exclude_seen: Optional[bool]) -> bool:
        return (not getattr(self, "repeats", False)) if exclude_seen is None else bool(exclude_seen)

    def recommend_many(self, users: Iterable[Any], k: int = 10, exclude_seen: Optional[bool] = None,
                       with_columns: Optional[list[str]] = None, diversity: float = 0.0,
                       calibrate: float = 0.0) -> pd.DataFrame:
        """Long table for many users: <user column>, rank, <item column>, score."""
        users = list(users)
        exclude_seen = self._exclude(exclude_seen)
        self._check_dials(diversity, calibrate)
        frames = []
        known = [(u, self.user_code.get(str(u))) for u in users]
        warm = [(u, c) for u, c in known if c is not None and self.X[c].nnz]
        bs = _batch_rows(len(self.item_ids))
        for s in range(0, len(warm), bs):
            chunk = warm[s:s + bs]
            codes = np.array([c for _, c in chunk])
            H = self.X[codes]
            S = score_histories(self.model, H, codes, allowed=self.allowed, cold=self.cold,
                                exclude=self.seen[codes] if exclude_seen else None)
            if diversity > 0 or calibrate > 0:
                picks = [self._pick(S[j], k, diversity, calibrate, H[j]) for j in range(len(chunk))]
            else:
                idx, vals = top_k(S, k)
                picks = [(idx[j][np.isfinite(vals[j])], vals[j][np.isfinite(vals[j])]) for j in range(len(chunk))]
            for j, (u, c) in enumerate(chunk):
                ii, vv = picks[j]
                frames.append(pd.DataFrame({self.user_col: self.user_ids[c], "rank": np.arange(1, len(ii) + 1),
                                            self.item_col: self.item_ids[ii],
                                            "score": vv.astype(float), "_idx": ii}))
        for u, c in known:
            if c is None or not self.X[c].nnz:
                df = self.recommend(u, k=k, exclude_seen=exclude_seen, diversity=diversity, calibrate=calibrate)
                df["_idx"] = [self.item_code[str(v)] for v in df[self.item_col]]
                frames.append(df)
        if not frames:
            return pd.DataFrame(columns=[self.user_col, "rank", self.item_col, "score"])
        out = pd.concat(frames, ignore_index=True)
        # keep the order the users were asked in
        order = {str(u): i for i, u in enumerate(users)}
        out = out.iloc[np.lexsort((out["rank"].to_numpy(), out[self.user_col].map(lambda v: order.get(str(v), 0)).to_numpy()))]
        idx = out.pop("_idx").to_numpy()
        return self._with_info(out.reset_index(drop=True), idx, with_columns)

    def similar(self, item: Any, k: int = 10, with_columns: Optional[list[str]] = None) -> pd.DataFrame:
        """Items most like ``item``: by the model's item vectors (factors, EASE weights),
        else by co-occurrence (users who had both); items with no events by content."""
        code = self.item_code.get(str(item))
        if code is None:
            raise KeyError(f"Unknown item {item!r}")
        n = len(self.item_ids)
        warm = np.asarray((self.X > 0).sum(axis=0)).ravel() > 0
        if warm[code]:
            V = self.model.item_vectors()
            if V is not None and getattr(self.model, "name", "") != "ease":
                Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
                s = Vn @ Vn[code]
            else:
                Xc = (self.X > 0).astype(np.float32).tocsc()
                co = np.asarray((Xc[:, code].T @ Xc).todense()).ravel()
                norms = np.sqrt(np.asarray(Xc.sum(axis=0)).ravel())
                s = co / (norms * norms[code] + 1e-9)
            how = "behaviour"
            s = s.astype(np.float32)
            s[~warm] = -np.inf
        elif self.content is not None and self.content.has[code]:
            s = self.content.sims(np.array([code]))[0]
            how = "content"
        else:
            raise ValueError(f"Item {item!r} has no interactions and no description in the item file")
        s[code] = -np.inf
        idx, vals = top_k(s[None, :], k)
        ok = np.isfinite(vals[0])
        idx = idx[0][ok]
        out = pd.DataFrame({"similar_to": self.item_ids[code], "rank": np.arange(1, len(idx) + 1),
                            self.item_col: self.item_ids[idx], "score": vals[0][ok].astype(float)})
        out.attrs["source"] = how
        return self._with_info(out, idx, with_columns)

    # ---- describing, saving ------------------------------------------------------------------
    def info(self) -> dict[str, Any]:
        r = self.report or {}
        return {"paradigm": "recommendation",
                "algorithm": getattr(self.model, "label", None) or getattr(self.model, "name", None),
                "params": getattr(self.model, "params", {}), "metric": r.get("metric"),
                "metrics": r.get("metrics", {}), "baseline": r.get("baseline"),
                "validation": r.get("validation"), "cold_users": r.get("cold_users"),
                "data": r.get("data"), "item_content": r.get("item_content"),
                "user_features": r.get("user_features"), "device_used": getattr(self.model, "device_used", "cpu"),
                "columns": self.columns.describe(), "feedback": self.feedback,
                "users": int(len(self.user_ids)), "items": int(len(self.item_ids)),
                "new_users_get": getattr(self, "cold_user_strategy", "popular"),
                "repeats": bool(getattr(self, "repeats", False))}

    def save(self, path: str | Path) -> Path:
        import cloudpickle

        from .. import __version__

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        tmp = path / "recommender.pkl.tmp"
        with open(tmp, "wb") as f:
            cloudpickle.dump(self, f)
        os.replace(tmp, path / "recommender.pkl")
        report = {**self.report, "model_path": str(path), "version": __version__,
                  "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (path / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        lb = pd.DataFrame(self.report.get("leaderboard", []))
        if len(lb):
            lb["params"] = lb["params"].map(lambda p: json.dumps(p, default=str))
            lb.to_csv(path / "leaderboard.csv", index=False)
        (path / MARKER).write_text(json.dumps({"paradigm": "recommendation", "version": __version__,
                                               "algorithm": self.report.get("algorithm")}), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Recommender":
        import cloudpickle

        path = Path(path)
        if (path / "recommend-study.json").exists():  # the folder of a study holds it in model/
            path = path / "model"
        f = path / "recommender.pkl"
        if not f.exists():
            raise FileNotFoundError(f"{path} is not a recommender folder (no recommender.pkl); "
                                    "train one with: mw recommend train INTERACTIONS")
        with open(f, "rb") as fh:
            return cloudpickle.load(fh)


def load_recommender(path: str | Path) -> Recommender:
    return Recommender.load(path)


def is_recommender(path: str | Path) -> bool:
    return (Path(path) / MARKER).exists()
