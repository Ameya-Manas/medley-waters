"""Recommendation benchmark on MovieLens-1M (SPEC section U; docs/recommend-how-it-works.md).

Runs the real `mw recommend` code (train_recommender, Ray tasks) and a few side studies:

    python benchmarks/recommend_movielens.py prepare --data DATA/ml-1m --out WORK
    python benchmarks/recommend_movielens.py auto   --work WORK            # time split, item + user files
    python benchmarks/recommend_movielens.py auto   --work WORK --split random
    python benchmarks/recommend_movielens.py auto   --work WORK --tune 8
    python benchmarks/recommend_movielens.py auto   --work WORK --split last   # next-item (SASRec's task)
    python benchmarks/recommend_movielens.py liked  --work WORK            # train on liked vs all ratings
    python benchmarks/recommend_movielens.py cold   --work WORK            # new-item cold start
    python benchmarks/recommend_movielens.py cold   --work WORK --item-text-model qwen3 --only-model

`prepare` reads the GroupLens files (ratings.dat, movies.dat, users.dat with "::"
separators, from https://grouplens.org/datasets/movielens/1m/) and writes plain CSVs:
ratings.csv (user_id, movie_id, rating, timestamp), movies.csv (movie_id, title, genres),
users.csv (user_id, gender, age, occupation, zip3).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


def prepare(args) -> None:
    d, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(sep="::", engine="python", header=None, encoding="latin-1")
    pd.read_csv(d / "ratings.dat", names=["user_id", "movie_id", "rating", "timestamp"], **kw) \
        .to_csv(out / "ratings.csv", index=False)
    pd.read_csv(d / "movies.dat", names=["movie_id", "title", "genres"], **kw).to_csv(out / "movies.csv", index=False)
    u = pd.read_csv(d / "users.dat", names=["user_id", "gender", "age", "occupation", "zip"], **kw)
    u["zip3"] = u["zip"].astype(str).str[:3]
    u.drop(columns="zip").to_csv(out / "users.csv", index=False)
    print("wrote", out)


def auto(args) -> None:
    import ray

    from medley_waters.recommend import train_recommender

    ray.init(num_cpus=args.cpus, include_dashboard=False, log_to_driver=False)
    w = Path(args.work)
    t0 = time.time()
    rec = train_recommender(w / "ratings.csv", items=w / "movies.csv", users=w / "users.csv",
                            split=args.split, tune=args.tune, item_text=args.item_text, verbose=True,
                            neural=args.neural)
    r = rec.report
    print(f"\nsplit={args.split} tune={args.tune} total {time.time() - t0:.0f}s")
    print(json.dumps({k: r[k] for k in ("validation", "cold_users", "item_content")}, indent=1, default=str))
    print(f"{'algorithm':<55} ndcg@10  recall@10 cov@10  cold_rec  fit_s")
    for row in r["leaderboard"]:
        name = row["algorithm"] + (" " + json.dumps(row["params"]) if row["params"] else "")
        print(f"{name[:55]:<55} {row.get('ndcg@10', 0):.4f}   {row.get('recall@10', 0):.4f}    "
              f"{row.get('coverage@10', 0):.3f}  {row.get('cold_item_recall@10', 0):.4f}    {row.get('fit_seconds')}"
              + (f"  epochs={row['epochs_run']}" if row.get("epochs_run") else "") + (f"  {row['error']}" if row.get("error") else ""))


def _setup(w: Path, split: str, liked_only: bool):
    from medley_waters.recommend.data import load_interactions, split_interactions
    from medley_waters.recommend.evaluate import EvalContext

    inter = load_interactions(w / "ratings.csv")
    spl = split_interactions(inter, split=split)
    tr = spl.train & (inter.relevant if liked_only else True)
    X = inter.matrix(tr)
    rel = spl.test & inter.relevant
    truth = sp.csr_matrix((np.ones(int(rel.sum()), np.float32), (inter.users[rel], inter.items[rel])), shape=X.shape)
    seen = inter.matrix(spl.train)
    users = np.where((np.diff(seen.indptr) > 0) & (np.diff(truth.indptr) > 0))[0]
    warm = np.asarray((X > 0).sum(0)).ravel() > 0
    return inter, X, EvalContext(H=X, users=users, truth=truth, allowed=warm, cold_items=~warm, k=10, seen=seen)


def liked(args) -> None:
    """U-2: models learn from liked ratings only, or from every rating (weighted by it)."""
    from medley_waters.recommend.evaluate import evaluate
    from medley_waters.recommend.models import make_model

    for split in ("time", "random"):
        for liked_only in (False, True):
            _, X, ctx = _setup(Path(args.work), split, liked_only)
            for name in ("popularity", "item_knn", "ease", "als", "bpr"):
                m = make_model(name).fit(X)
                r = evaluate(m, ctx)
                print(f"{split:<7} {'liked' if liked_only else 'all':<6} {name:<11} ndcg@10 {r['ndcg@10']:.4f}  "
                      f"recall@10 {r['recall@10']:.4f}", flush=True)


def cold(args) -> None:
    """U-12: hide 10% of the movies from training entirely; for users who liked a hidden
    movie in the test part, rank only the hidden movies by their borrowed scores and see
    whether the liked ones come first (recall@10 among hidden movies), against a random
    order and against ranking hidden movies by their real (unseen) popularity."""
    from medley_waters.recommend.cold import ColdItems, build_item_content
    from medley_waters.recommend.data import load_interactions, split_interactions
    from medley_waters.recommend.models import make_model

    w = Path(args.work)
    movies = pd.read_csv(w / "movies.csv", dtype=str)
    inter = load_interactions(w / "ratings.csv", extra_items=movies["movie_id"])
    spl = split_interactions(inter, split="random", seed=0)
    rng = np.random.default_rng(0)
    events = np.bincount(inter.items, minlength=inter.n_items)
    candidates = np.where(events > 0)[0]
    hidden = np.zeros(inter.n_items, bool)
    hidden[rng.choice(candidates, len(candidates) // 10, replace=False)] = True
    train = spl.train & inter.relevant & ~hidden[inter.items]
    X = inter.matrix(train)
    test = spl.test & inter.relevant & hidden[inter.items]
    truth = sp.csr_matrix((np.ones(int(test.sum()), np.float32), (inter.users[test], inter.items[test])), shape=X.shape)
    users = np.where((np.diff(X.indptr) > 0) & (np.diff(truth.indptr) > 0))[0]
    hid = np.where(hidden)[0]
    pop_hidden = np.asarray(truth.sum(0)).ravel()
    code = {str(v): i for i, v in enumerate(inter.item_ids)}
    print(f"hidden movies {len(hid)}, users {len(users)}, liked test pairs on hidden {int(truth[users].nnz)}")

    def recall_among_hidden(S):
        sub = S[:, hid]
        top = np.argsort(-sub, axis=1)[:, :10]
        vals = []
        for j, u in enumerate(users):
            rel = set(truth.indices[truth.indptr[u]:truth.indptr[u + 1]])
            got = {hid[t] for t in top[j]}
            vals.append(len(rel & got) / min(10, len(rel)))
        return float(np.mean(vals))

    rand = rng.random((len(users), inter.n_items))
    print(f"random order                        recall@10 among hidden {recall_among_hidden(rand):.4f}")
    print(f"true popularity of hidden (oracle)  recall@10 among hidden "
          f"{recall_among_hidden(np.tile(pop_hidden, (len(users), 1))):.4f}")
    warm = ~hidden & (np.asarray((X > 0).sum(0)).ravel() > 0)
    runs = [("tfidf", None), ("embeddings", None)] if not args.only_model else []
    if args.item_text_model:  # U-30: e.g. qwen3
        runs.append(("embeddings", args.item_text_model))
    for method, model in runs:
        content = build_item_content(movies, "movie_id", code, inter.n_items, method, model=model)
        method = model or method
        ci = ColdItems(content, warm)
        for name in ("item_knn", "ease", "als"):
            m = make_model(name).fit(X)
            S = m.score(X[users], users)
            ci.apply(S)
            print(f"{method:<10} {name:<10}               recall@10 among hidden {recall_among_hidden(S):.4f}", flush=True)
        # U-17: the two-tower model reads the item text itself (no borrowing)
        from medley_waters.recommend.neural import build_side

        side = build_side(content, None, inter.user_ids, inter.n_users, inter.n_items)
        m = make_model("two_tower").fit(X, side=side)
        S = m.score(X[users], users)
        print(f"{method:<10} two_tower (own item tower)  recall@10 among hidden {recall_among_hidden(S):.4f}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare"); a.add_argument("--data", required=True); a.add_argument("--out", required=True)
    a.set_defaults(func=prepare)
    a = sub.add_parser("auto"); a.add_argument("--work", required=True); a.add_argument("--split", default="auto")
    a.add_argument("--tune", type=int, default=0); a.add_argument("--item-text", default="auto")
    a.add_argument("--cpus", type=int, default=4); a.add_argument("--neural", default="auto")
    a.set_defaults(func=auto)
    a = sub.add_parser("liked"); a.add_argument("--work", required=True); a.set_defaults(func=liked)
    a = sub.add_parser("cold"); a.add_argument("--work", required=True)
    a.add_argument("--item-text-model", help="also embed item texts with this model, e.g. qwen3 (U-30)")
    a.add_argument("--only-model", action="store_true", help="skip the TF-IDF and bge runs")
    a.set_defaults(func=cold)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
