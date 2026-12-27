"""`mw recommend ...`: recommendation from the command line (SPEC L-12, section U)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional


def _list(value: Optional[str]) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "data"


def _fmt(v: Any) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _print_frame(df, max_width: int = 60) -> None:
    import pandas as pd

    with pd.option_context("display.max_colwidth", max_width, "display.width", 200,
                           "display.max_columns", 20):
        print(df.to_string(index=False))


def _configs(text: Optional[str], weights: bool = False) -> Optional[list[tuple]]:
    """``[["ease", {"reg": 2000}], ["als", {}]]`` as pairs, or with a weight as a third part."""
    if not text:
        return None
    value = json.loads(text)
    if not isinstance(value, list) or not all(isinstance(c, list) and len(c) in ((2, 3) if weights else (2,))
                                              and isinstance(c[0], str) and isinstance(c[1], dict)
                                              and all(isinstance(w, (int, float)) for w in c[2:]) for c in value):
        raise ValueError('Give a JSON list of algorithms with settings, such as [["ease", {"reg": 2000}], ["als", {}]]')
    return [tuple(c) for c in value]


def cmd_study(args) -> int:
    from .cli import _init_ray
    from .recommend.study import StudyError, StudySettings, run_study, summary

    _init_ray(args.ray_address, args.verbose)
    ideas = [{"algorithm": a, "params": p} for a, p in _configs(args.try_) or []]
    stem = Path(str(args.interactions).rstrip("/\\")).stem.split("*")[0] or "interactions"
    out = args.out or f"mw-models/{_slug(stem)}-study-{time.strftime('%Y%m%d-%H%M%S')}"
    fields = ("items", "users", "user_col", "item_col", "rating_col", "time_col", "item_id_col", "user_id_col",
              "positive_threshold", "repeats", "k", "neural", "device", "max_hours", "seed")
    s = StudySettings(data=args.interactions, metric=args.metric or f"ndcg@{args.k}", ideas=ideas,
                      **{f: getattr(args, f) for f in fields})
    try:
        r = run_study(args.interactions, folder=out, settings=s,
                      say=(lambda text: None) if args.json or args.quiet else (lambda text: print(text, flush=True)))
    except StudyError as exc:
        from .cli import CLIError

        raise CLIError(str(exc)) from exc
    if args.json:
        print(json.dumps({**r, "report": str(Path(out) / "report.md")}, default=str))
        return 0
    print("\n" + "\n".join(summary(r)))
    print(f"\nThe report, with every setting that was tried: {Path(out) / 'report.md'}")
    print(f"The recommender, trained on all events: {Path(out) / 'model'}")
    print(f"  mw recommend predict {Path(out) / 'model'} --all-users -o recommendations.csv")
    return 0


def cmd_train(args) -> int:
    from .cli import _init_ray
    from .recommend import train_recommender

    _init_ray(args.ray_address, args.verbose)
    params = json.loads(args.params) if args.params else None
    stem = Path(str(args.interactions).rstrip("/\\")).stem.split("*")[0] or "interactions"
    rec = train_recommender(
        args.interactions, items=args.items, users=args.users, user_col=args.user_col,
        item_col=args.item_col, rating_col=args.rating_col, time_col=args.time_col,
        item_id_col=args.item_id_col, user_id_col=args.user_id_col, feedback=args.feedback,
        positive_threshold=args.positive_threshold, algorithm=args.algorithm,
        candidates=_list(args.candidates) or None, params=params, configs=_configs(args.configs, weights=True),
        k=args.k, metric=args.metric,
        split=args.split, test_size=args.test_size, tune=args.tune, item_text=args.item_text,
        neural=args.neural, repeats=args.repeats, stage2=args.stage2, genre_col=args.genre_col,
        item_text_model=args.item_text_model,
        cold_weight=args.cold_weight, device=args.device, seed=args.seed,
        verbose=not (args.json or args.quiet), data_name=args.interactions)
    out = args.out or f"mw-models/{_slug(stem)}-recommender-{time.strftime('%Y%m%d-%H%M%S')}"
    rec.save(out)
    r = rec.report
    if args.json:
        print(json.dumps({**r, "model_path": out}, default=str))
        return 0
    d = r["data"]
    print(f"\nColumns: user={d['columns']['user']}, item={d['columns']['item']}, "
          f"value={d['columns']['value']}, time={d['columns']['time']}")
    fb = d.get("feedback")
    extra = f", liked = {d['columns']['value']} >= {d['positive_threshold']:g}" if d.get("positive_threshold") is not None else ""
    print(f"Feedback: {fb} ({d.get('reason')}{extra})")
    v = r["validation"]
    if v.get("eval_users"):
        how = {"time": f"time split: trained on the past, tested on the latest {v['test_size']:.0%}",
               "last": "each user's latest liked item held out (next-item)",
               "random": f"random {v['test_size']:.0%} of each user's interactions"}[v["scheme"].split()[0]]
        if (r.get("repeats") or {}).get("on"):
            how += (f"; repeats on: already-had items can come back "
                    f"({v.get('test_pairs_repeating_a_training_pair', 0):.0%} of test pairs are repeats)")
        print(f"Validation: {how}; {v['eval_users']:,} users evaluated")
        cols = ["algorithm", r["metric"], f"recall@{r['k']}", f"coverage@{r['k']}", "fit_seconds"]
        cols = list(dict.fromkeys(cols))
        print("\n  " + "  ".join(f"{c:<18}" for c in cols))
        for row in r["leaderboard"]:
            name = row["algorithm"] + (" " + json.dumps(row["params"]) if row["params"] else "")
            vals = [name[:40]] + [_fmt(row.get(c, row.get("error", ""))) for c in cols[1:]]
            print("  " + "  ".join(f"{x:<18}" for x in vals))
    print(f"\nChose {r['algorithm']} ({r['metric']} = {r['metrics'].get(r['metric'], float('nan')):.4f}"
          + (f"; popularity baseline {r['baseline'].get(r['metric'], float('nan')):.4f}" if r.get("baseline") else "")
          + "), refitted on all interactions.")
    st = r.get("stage2")
    if st:
        est = st["estimates"]
        parts = [f"{x} {est[x].get(r['metric'], 0):.4f}" for x in ("blend", "ranker") if est.get(x)]
        print(f"Second stage ({r['metric']}, {est['how']}): {', '.join(parts)}; best single "
              f"{est['best_single']['algorithm']} {est['best_single'].get(r['metric'], 0):.4f}; "
              f"chosen: {st['chosen']}")
    if r.get("rerank_tradeoff"):
        for dial, rows in r["rerank_tradeoff"].items():
            cells = []
            for row in rows:
                extra = row.get(f"intra_list_diversity@{r['k']}") if dial == "diversity" else row.get(f"miscalibration@{r['k']}")
                cells.append(f"{row[dial]:g}: {row.get(r['metric'], 0):.3f}/{extra if extra is not None else float('nan'):.3f}")
            what = "variety" if dial == "diversity" else "genre mismatch"
            print(f"--{dial} dial ({r['metric']}/{what}): " + ", ".join(cells))
    if r.get("cold_users"):
        cu = r["cold_users"]
        m = r["metric"]
        line = f"New users in the test period ({cu['users']:,}): popular items {cu['popularity'].get(m, 0):.4f}"
        if "similar_users" in cu:
            line += f", popular among similar users {cu['similar_users'].get(m, 0):.4f}"
        print(line + f" ({m}); new users get " + ("popular among similar users" if cu.get("chosen") == "similar_users" else "popular items"))
    print(f"Saved to {out}")
    print("Next:")
    some_user = rec.user_ids[0]
    print(f"  mw recommend predict {out} --user {some_user}")
    print(f"  mw recommend predict {out} --all-users -o recommendations.csv")
    print(f"  mw recommend similar {out} {rec.item_ids[0]}")
    if v.get("scheme", "").startswith("time") and len(r["leaderboard"]) > 1:
        print(f"The method was chosen on the same events that gave its score, so that may be a little too good. "
              f"For a score from events that nothing was chosen on, and more settings: mw recommend study {args.interactions}")
    print(f"  mw recommend serve {out}")
    return 0


def _read_users(path: str, user_col: str) -> list[Any]:
    from .data.io import read_raw_text_columns
    from .recommend.data import read_table

    df = read_table(path)
    col = user_col if user_col in df.columns else df.columns[0]
    raw = read_raw_text_columns(path, [col])
    s = raw[col] if raw is not None and col in raw else df[col]
    return list(dict.fromkeys(s.dropna().tolist()))


def _write(df, path: str) -> None:
    from .cli import _write as write

    write(df, path)


def cmd_predict(args) -> int:
    from .recommend import load_recommender

    rec = load_recommender(args.model)
    cols = _list(args.columns) or None
    if args.columns is None and not args.out:
        cols = rec.display_columns() or None
    excl = False if args.include_seen else (True if args.exclude_seen else None)
    dials = {"diversity": args.diversity, "calibrate": args.calibrate}
    if args.items:
        df = rec.recommend(items=_list(args.items), k=args.k, exclude_seen=excl, with_columns=cols, **dials)
    elif args.user:
        users = [u for v in args.user for u in _list(v)]
        df = rec.recommend(users[0], k=args.k, exclude_seen=excl, with_columns=cols, **dials) if len(users) == 1 \
            else rec.recommend_many(users, k=args.k, exclude_seen=excl, with_columns=cols, **dials)
    elif args.users or args.all_users:
        users = _read_users(args.users, rec.user_col) if args.users else list(rec.user_ids)
        df = rec.recommend_many(users, k=args.k, exclude_seen=excl, with_columns=cols, **dials)
    else:
        raise ValueError("Say who to recommend for: --user ID, --users FILE, --all-users or --items ID,ID")
    if args.json:
        print(json.dumps({"source": df.attrs.get("source"),
                          "recommendations": json.loads(df.to_json(orient="records", default_handler=str))}))
        return 0
    if args.out:
        _write(df, args.out)
        if args.out != "-":
            print(f"Wrote {len(df):,} recommendations to {args.out}", file=sys.stderr)
        return 0
    src = df.attrs.get("source")
    if src == "popular":
        print("(no history for this user: most popular items)")
    elif src == "similar_users":
        print("(no history for this user: popular among similar users in the user file)")
    _print_frame(df)
    return 0


def cmd_similar(args) -> int:
    from .recommend import load_recommender

    rec = load_recommender(args.model)
    cols = _list(args.columns) or (rec.display_columns() if args.columns is None else None) or None
    df = rec.similar(args.item, k=args.k, with_columns=cols)
    if args.json:
        print(json.dumps({"source": df.attrs.get("source"),
                          "similar": json.loads(df.to_json(orient="records", default_handler=str))}))
        return 0
    if df.attrs.get("source") == "content":
        print("(new item without interactions: similar by its description)")
    _print_frame(df)
    return 0


def cmd_info(args) -> int:
    from .recommend import load_recommender

    info = load_recommender(args.model).info()
    if args.json:
        print(json.dumps(info, default=str))
        return 0
    print(f"{info['algorithm']}  (recommendation, {info['feedback']['feedback']} feedback, "
          f"trained on {info['device_used']})")
    print(f"params:   {info['params']}")
    if info.get("metrics"):
        print("metrics:  " + ", ".join(f"{k}={v:.4f}" for k, v in info["metrics"].items()))
    c = info["columns"]
    print(f"columns:  user={c['user']}, item={c['item']}, value={c['value']}, time={c['time']}")
    print(f"size:     {info['users']:,} users, {info['items']:,} items")
    if info.get("item_content"):
        ic = info["item_content"]
        print(f"cold start (items): {ic['items_described']:,} described, {ic['method']}"
              + (f" ({ic['model']})" if ic.get("model") else ""))
    if info.get("user_features"):
        print(f"cold start (users): user file columns {info['user_features']['columns']}")
    return 0


def cmd_algorithms(args) -> int:
    from .recommend import list_recommenders

    rows = list_recommenders()
    if args.json:
        print(json.dumps(rows))
        return 0
    for r in rows:
        print(f"  {r['key']:<18} {r['family']:<22} gpu={'yes' if r['gpu'] else 'no ':<4} {r['description']}")
    return 0


def cmd_serve(args) -> int:
    import ray
    from ray import serve

    from .cli import _init_ray
    from .recommend.serving import serve_recommender

    _init_ray(args.ray_address, args.verbose)
    name = args.name or _slug(Path(args.model).name)
    serve.start(http_options={"host": args.host, "port": args.port})
    replicas: Any = "auto" if args.replicas == "auto" else int(args.replicas)
    serve_recommender(args.model, name=name, num_replicas=replicas)
    print(f"Serving {args.model} at http://{args.host}:{args.port}/{name}")
    print(f"  GET  info:       curl http://localhost:{args.port}/{name}")
    print(f"  POST recommend:  curl -X POST http://localhost:{args.port}/{name} "
          "-H 'Content-Type: application/json' -d '{\"user\": \"42\", \"k\": 10}'")
    print("  (also {\"users\": [...]}, {\"items\": [...]} or {\"similar_to\": \"ITEM\"})")
    print("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        serve.shutdown()
        ray.shutdown()
    return 0


def add_recommend_parser(sub) -> None:
    r = sub.add_parser("recommend", help="recommendation systems: train on interactions, recommend items",
                       description="Recommend items to users from an interactions file (user, item, "
                                   "optional rating/click/count and time).")
    rs = r.add_subparsers(dest="recommend_command", required=True)

    t = rs.add_parser("train", help="train a recommender (compares algorithms and picks the best)",
                      description="Only INTERACTIONS is required. Columns, explicit vs implicit "
                                  "feedback and the split are worked out from the data.")
    t.add_argument("interactions", help="file, folder or glob: one row per user-item event")
    t.add_argument("--items", help="optional item file (id + title, description, genres...) for "
                                   "new items (cold start) and readable output")
    t.add_argument("--users", help="optional user file (id + age, country...) for new users")
    t.add_argument("--user-col", help="user id column (default: detected by name)")
    t.add_argument("--item-col", help="item id column (default: detected by name)")
    t.add_argument("--rating-col", help="rating, click or count column; 'none' = each row is one event")
    t.add_argument("--time-col", help="time column; 'none' = ignore time")
    t.add_argument("--item-id-col", help="id column of the item file (default: same name as --item-col)")
    t.add_argument("--user-id-col", help="id column of the user file")
    t.add_argument("--feedback", choices=("auto", "explicit", "implicit"), default="auto",
                   help="explicit ratings or implicit events (default: detected)")
    t.add_argument("--positive-threshold", type=float,
                   help="value from which an interaction counts as liked (default for ratings: "
                        "70%% up the scale, e.g. 4 on 1-5)")
    t.add_argument("-a", "--algorithm", default="auto",
                   help="auto (compare all) or one of: popularity, recent_popularity, item_knn, ease, als, "
                        "bpr, two_tower, sasrec")
    t.add_argument("--candidates", help="comma-separated algorithms for auto mode")
    t.add_argument("--params", help='JSON hyperparameters for --algorithm, e.g. \'{"factors": 128}\'')
    t.add_argument("--configs", help='compare exactly these settings, as JSON: \'[["ease", {"reg": 2000}], '
                                     '["als", {"recent": 0.5}]]\' (recent: learn from the latest share of events). With a '
                                     'weight in each, such as ["als", {}, 0.3], the result is that blend')
    t.add_argument("-k", type=int, default=10, help="list length to evaluate (default 10)")
    t.add_argument("--metric", default="ndcg@10",
                   help="selection metric: ndcg, recall, precision, hit_rate, coverage @K (default ndcg@10)")
    t.add_argument("--split", choices=("auto", "time", "random", "last"), default="auto",
                   help="auto: by time when there is a time column (latest share of events), else "
                        "random per user; last: each user's latest liked item ('what next')")
    t.add_argument("--neural", choices=("auto", "on", "off"),
                   help="include the neural models two_tower and sasrec in auto mode "
                        "(default: env MW_NEURAL, else auto = yes). On a CPU each trains for at most "
                        "10 minutes")
    t.add_argument("--repeats", choices=("auto", "on", "off"), default="auto",
                   help="may items a user already had be recommended again (shops, music)? auto = on "
                        "when 20%%+ of events repeat an earlier user-item pair (default auto)")
    t.add_argument("--stage2", choices=("auto", "off", "blend", "ranker"), default="auto",
                   help="second stage over the best models' top 100: a blend or a LightGBM ranker; "
                        "auto keeps one only when it measures 1%% better (default auto)")
    t.add_argument("--genre-col", help="item file column with genres/categories for --calibrate "
                                       "(default: detected by name)")
    t.add_argument("--item-text-model", help="embedding model for item texts, e.g. qwen3 "
                                             "(Qwen/Qwen3-Embedding-0.6B) or any sentence-transformers name; "
                                             "default bge-small")
    t.add_argument("--test-size", type=float, default=0.2, help="share held out for testing (default 0.2)")
    t.add_argument("--tune", type=int, default=0, metavar="N",
                   help="also try N random hyperparameter settings per algorithm")
    t.add_argument("--item-text", choices=("auto", "embeddings", "tfidf", "off"), default="auto",
                   help="how the item file describes items for cold start (default: embeddings when "
                        "the text extra is installed, else TF-IDF)")
    t.add_argument("--cold-weight", type=float, default=1.0,
                   help="scale of new items' borrowed scores (above 1 shows new items more often)")
    t.add_argument("--device", choices=("auto", "gpu", "cpu"), help="default auto (env MW_DEVICE)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("-o", "--out", help="model folder (default mw-models/<data>-recommender-<time>)")
    t.add_argument("--json", action="store_true", help="print the report as one JSON object")
    t.add_argument("-q", "--quiet", action="store_true")
    t.set_defaults(func=cmd_train)

    y = rs.add_parser("study", help="train with a score that you can trust, and try more settings",
                      description="Cuts the events in three by time: the oldest for learning, the middle ones for "
                                  "comparing methods and settings, and the latest fifth is scored once, at the end. "
                                  "Shows what plain mw recommend train is really worth, and saves the better "
                                  "recommender, trained on all events. Needs a time column.")
    y.add_argument("interactions", help="file, folder or glob: one row per user-item event, with its time")
    y.add_argument("--items", help="optional item file")
    y.add_argument("--users", help="optional user file")
    for flag, text in (("--user-col", "user id column"), ("--item-col", "item id column"),
                       ("--rating-col", "rating, click or count column; 'none' = each row is one event"),
                       ("--time-col", "time column")):
        y.add_argument(flag, help=f"{text} (default: detected by name)")
    y.add_argument("--item-id-col", help="id column of the item file")
    y.add_argument("--user-id-col", help="id column of the user file")
    y.add_argument("--positive-threshold", type=float, help="value from which an interaction counts as liked")
    y.add_argument("--repeats", choices=("auto", "on", "off"), default="auto",
                   help="may items a user already had be recommended again?")
    y.add_argument("-k", type=int, default=10, help="list length (default 10)")
    y.add_argument("--metric", help="ndcg, recall, precision or hit_rate @K (default ndcg@k)")
    y.add_argument("--neural", choices=("auto", "on", "off"), help="include the neural models (as in train)")
    y.add_argument("--try", dest="try_", metavar="JSON", help='ideas of yours to try as well: \'[["als", {"factors": 128}]]\'')
    y.add_argument("--max-hours", type=float, default=1.0,
                   help="time for trying settings (default 1); the models of the final comparison come on top")
    y.add_argument("--device", choices=("auto", "gpu", "cpu"), help="default auto (env MW_DEVICE)")
    y.add_argument("--seed", type=int, default=0)
    y.add_argument("-o", "--out", help="folder of the study (default mw-models/<data>-study-<time>)")
    y.add_argument("--json", action="store_true", help="print the report as one JSON object")
    y.add_argument("-q", "--quiet", action="store_true")
    y.set_defaults(func=cmd_study)

    p = rs.add_parser("predict", help="recommend items for users or a list of items",
                      description="Top-k items, leaving out items the user already interacted with.")
    p.add_argument("model", help="folder from mw recommend train")
    p.add_argument("--user", action="append", help="user id (repeatable or comma-separated)")
    p.add_argument("--users", help="file whose user column (or first column) lists the users")
    p.add_argument("--all-users", action="store_true", help="every user in the training data")
    p.add_argument("--items", help="comma-separated item ids: recommend for this history (anonymous)")
    p.add_argument("-k", type=int, default=10, help="items per user (default 10)")
    p.add_argument("--include-seen", action="store_true", help="allow items the user already had "
                                                                "(default for models trained with repeats on)")
    p.add_argument("--exclude-seen", action="store_true", help="never repeat items the user already had")
    p.add_argument("--diversity", type=float, default=0.0,
                   help="0..1: trade accuracy for variety within each list (MMR; default 0)")
    p.add_argument("--calibrate", type=float, default=0.0,
                   help="0..1: match each list's genres to the user's history (default 0)")
    p.add_argument("--columns", help="item file columns to add (default on screen: the title)")
    p.add_argument("-o", "--out", help="write a file (CSV, Parquet, JSON, JSONL; '-' = stdout)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_predict)

    s = rs.add_parser("similar", help="items similar to an item")
    s.add_argument("model")
    s.add_argument("item", help="item id")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--columns", help="item file columns to add")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_similar)

    i = rs.add_parser("info", help="describe a trained recommender")
    i.add_argument("model")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_info)

    a = rs.add_parser("algorithms", help="list recommendation algorithms")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_algorithms)

    sv = rs.add_parser("serve", help="serve a recommender over HTTP with Ray Serve")
    sv.add_argument("model")
    sv.add_argument("--name", help="route name (default: the folder name)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--replicas", default="1", help="number or 'auto'")
    for sp_ in (t, y, sv):
        sp_.add_argument("--ray-address", help="connect to an existing Ray cluster")
        sp_.add_argument("-v", "--verbose", action="store_true", help="show Ray logs")
    sv.set_defaults(func=cmd_serve)
