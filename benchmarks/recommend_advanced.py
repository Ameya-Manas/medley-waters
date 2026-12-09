"""Benchmarks for SPEC U-22 .. U-30 (docs/recommend-advanced-how-it-works.md).

    # data
    python benchmarks/recommend_advanced.py prep-retail    --xlsx online-retail-ii.xlsx --out WORK/retail
    python benchmarks/recommend_advanced.py prep-instacart --data INSTACART_DIR --users 20000 --out WORK/instacart
    # studies (MovieLens CSVs from benchmarks/recommend_movielens.py prepare in WORK/ml1m)
    python benchmarks/recommend_advanced.py run --data WORK/retail/purchases.csv            # repeats auto (on)
    python benchmarks/recommend_advanced.py run --data WORK/retail/purchases.csv --repeats off
    python benchmarks/recommend_advanced.py run --data WORK/instacart/purchases.csv --split last \\
        --items WORK/instacart/products.csv --neural off                                  # 50k items: sparse EASE
    python benchmarks/recommend_advanced.py run --data WORK/ml1m/ratings.csv --items WORK/ml1m/movies.csv \\
        --users WORK/ml1m/users.csv --neural off                                          # blend / ranker / dials
    python benchmarks/recommend_advanced.py sparse-ease --data WORK/ml1m/ratings.csv       # vs full EASE
    python benchmarks/recommend_advanced.py sequential --data WORK/ml1m/ratings.csv        # eSASRec vs SASRec, HSTU

Data: Online Retail II (UCI; a copy on Hugging Face: michaelmallari/online-retail-ii) and
Instacart Market Basket Analysis (Kaggle; a copy: attik/Instacart-Market-Basket-Analysis).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def prep_retail(args) -> None:
    sheets = pd.read_excel(args.xlsx, sheet_name=None, dtype={"StockCode": str, "Invoice": str})
    df = pd.concat(sheets.values(), ignore_index=True)
    df = df[df["Customer ID"].notna() & (df["Quantity"] > 0) & ~df["Invoice"].astype(str).str.startswith("C")]
    df = df[df["StockCode"].str.match(r"^\d")]  # products, not postage or fees
    df["customer_id"] = df["Customer ID"].astype(int).astype(str)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.rename(columns={"StockCode": "product_id", "InvoiceDate": "timestamp"})[
        ["customer_id", "product_id", "timestamp"]].to_csv(out / "purchases.csv", index=False)
    items = df.groupby("StockCode")["Description"].agg(
        lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "").reset_index()
    items.columns = ["product_id", "description"]
    items.to_csv(out / "products.csv", index=False)
    print(f"{len(df):,} purchase lines, {df.customer_id.nunique():,} customers -> {out}")


def prep_instacart(args) -> None:
    src, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    o = pd.read_csv(src / "orders.csv")
    o = o[o.eval_set == "prior"]
    users = np.random.default_rng(0).choice(o.user_id.unique(), args.users, replace=False)
    o = o[o.user_id.isin(users)].sort_values(["user_id", "order_number"])
    # no dates in Instacart: days since each user's first order, plus the hour
    o["day"] = o.groupby("user_id")["days_since_prior_order"].transform(lambda s: s.fillna(0).cumsum())
    o["timestamp"] = o["day"] * 86400 + o["order_hour_of_day"] * 3600
    op = pd.read_csv(src / "order_products__prior.csv", usecols=["order_id", "product_id"])
    ev = op.merge(o[["order_id", "user_id", "timestamp"]], on="order_id")
    ev[["user_id", "product_id", "timestamp"]].to_csv(out / "purchases.csv", index=False)
    p = pd.read_csv(src / "products.csv")
    p[["product_id", "product_name", "aisle_id", "department_id"]].to_csv(out / "products.csv", index=False)
    print(f"{len(ev):,} purchases, {ev.user_id.nunique():,} users, {ev.product_id.nunique():,} products -> {out}")


def _print(r: dict) -> None:
    m = r["metric"]
    print(json.dumps({"repeats": r.get("repeats"), "validation": r["validation"]}, default=str))
    if r.get("stage2"):
        print("stage2:", json.dumps(r["stage2"], default=str))
    if r.get("rerank_tradeoff"):
        print("rerank:", json.dumps(r["rerank_tradeoff"]))
    print(f"{'algorithm':<60} {m:>8} recall  cov    fit_s")
    for row in r["leaderboard"]:
        name = row["algorithm"] + (" " + json.dumps(row["params"]) if row["params"] else "")
        print(f"{name[:60]:<60} {row.get(m, 0):8.4f} {row.get('recall@10', 0):.4f} "
              f"{row.get('coverage@10', 0):.3f} {row.get('fit_seconds') or ''} {row.get('error', '')}")
    print(f"chosen: {r['algorithm']} {m}={r['metrics'].get(m, 0):.4f}")


def run(args) -> None:
    import ray

    from medley_waters.recommend import train_recommender

    ray.init(num_cpus=args.cpus, include_dashboard=False, log_to_driver=False)
    t0 = time.time()
    rec = train_recommender(args.data, items=args.items, users=args.users, split=args.split,
                            repeats=args.repeats, stage2=args.stage2, neural=args.neural, tune=args.tune,
                            item_text_model=args.item_text_model, verbose=True)
    _print(rec.report)
    print(f"total {time.time() - t0:.0f}s")


def sparse_ease(args) -> None:
    import ray

    from medley_waters.recommend import train_recommender

    ray.init(num_cpus=args.cpus, include_dashboard=False, log_to_driver=False)
    for algo, params in [("ease", {}), ("sparse_ease", {"neighbors": 100}), ("sparse_ease", {"neighbors": 200}),
                         ("sparse_ease", {"neighbors": 400})]:
        r = train_recommender(args.data, algorithm=algo, params=params, stage2="off").report
        row = r["leaderboard"][0]
        print(f"{algo:12s} {json.dumps(params):22s} ndcg@10 {row['ndcg@10']:.4f} cov {row['coverage@10']:.3f} "
              f"fit {row['fit_seconds']}s")


def sequential(args) -> None:
    """Next-item test (each user's latest liked film), each model trained once on the
    training part with a time budget (no refit), all with the same evaluation users."""
    import torch

    from medley_waters.recommend.data import load_interactions, split_interactions
    from medley_waters.recommend.evaluate import EvalContext, evaluate
    from medley_waters.recommend.models import make_model
    from medley_waters.recommend.recommender import _times_matrix

    torch.set_num_threads(args.cpus or 4)
    inter = load_interactions(args.data)
    spl = split_interactions(inter, split="last")
    tr = spl.train & inter.relevant
    X = inter.matrix(tr)
    T = _times_matrix(inter, tr)
    import scipy.sparse as sp

    rel = spl.test & inter.relevant
    truth = sp.csr_matrix((np.ones(int(rel.sum()), np.float32), (inter.users[rel], inter.items[rel])),
                          shape=(inter.n_users, inter.n_items))
    users = np.where((np.diff(X.indptr) > 0) & (np.diff(truth.indptr) > 0))[0]
    warm = np.asarray((X > 0).sum(axis=0)).ravel() > 0
    ctx = EvalContext(H=X, users=users, truth=truth, allowed=warm, cold_items=~warm, k=10,
                      seen=inter.matrix(spl.train))
    runs = [("sasrec", {"layers": "classic"}), ("sasrec", {}), ("sasrec", {"loss": "mixed"}), ("hstu", {}),
            ("sasrec", {"loss": "gbce"})]
    if args.only:
        runs = [runs[int(i)] for i in args.only.split(",")]
    for algo, params in runs:
        params = {**params, "max_minutes": args.minutes}
        m = make_model(algo, params).fit(X, T)
        met = evaluate(m, ctx)
        print(f"{algo:7s} {json.dumps(params):50s} ndcg@10 {met['ndcg@10']:.4f} recall@10 {met['recall@10']:.4f} "
              f"epochs {m.epochs_run} loss {m.loss_used} fit {m.fit_seconds:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep-retail")
    a.add_argument("--xlsx", required=True)
    a.add_argument("--out", required=True)
    a.set_defaults(fn=prep_retail)
    a = sub.add_parser("prep-instacart")
    a.add_argument("--data", required=True)
    a.add_argument("--users", type=int, default=20000)
    a.add_argument("--out", required=True)
    a.set_defaults(fn=prep_instacart)
    for name, fn in (("run", run), ("sparse-ease", sparse_ease), ("sequential", sequential)):
        a = sub.add_parser(name)
        a.add_argument("--data", required=True)
        a.add_argument("--cpus", type=int, default=None)
        if name == "run":
            a.add_argument("--items")
            a.add_argument("--users")
            a.add_argument("--split", default="auto")
            a.add_argument("--repeats", default="auto")
            a.add_argument("--stage2", default="auto")
            a.add_argument("--neural", default=None)
            a.add_argument("--tune", type=int, default=0)
            a.add_argument("--item-text-model")
        if name == "sequential":
            a.add_argument("--minutes", type=float, default=10)
            a.add_argument("--only", help="comma-separated run numbers (0 classic, 1 eSASRec, 2 mixed, 3 hstu, 4 gbce)")
        a.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
