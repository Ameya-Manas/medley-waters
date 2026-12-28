"""Command-line interface (SPEC L).

    mw train  DATA --target COL [--task regression|classification] [--tune-threshold]
    mw check  DATA --target COL      leaks, repeated people or things, time order (SPEC DC)
    mw agent  [train|recommend|rag|finetune] DATA    help with any of the four (SPEC AG)
    mw study start|try|finish        the same study in steps, with your own ideas (SPEC AG)
    mw predict MODEL DATA [-o predictions.csv]
    mw serve  MODEL [--port 8000]
    mw info   MODEL
    mw algorithms [--task classification]
    mw doctor
    mw rag index ./docs  |  mw rag ask "question"   (retrieval-augmented generation, SPEC Q)
    mw finetune train examples.csv   fine-tune a small language model (SPEC FT)
    mw mcp [--root DIR]  MCP server for AI agents (Claude Desktop/Code, Cursor...; SPEC P)

Everything except DATA and --target has a default. The CLI only parses
arguments and prints; all work is done by the Python API, so a future UI can
call the same functions.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

TASKS = ("auto", "regression", "classification")


# ---- helpers ------------------------------------------------------------------
FEATURE_GROUPS = ("split", "id_groups", "ordinal", "years", "sums", "skew", "limits", "arithmetic", "target_encoding",
                  "group_stats")
TARGET_AWARE = ("arithmetic", "target_encoding", "group_stats")  # SPEC F-11..F-13


class CLIError(Exception):
    pass


def _quiet_ray() -> None:
    # Must run before Ray is imported: keeps Tune's progress tables out of the CLI output.
    os.environ.setdefault("RAY_AIR_NEW_OUTPUT", "0")
    os.environ.setdefault("RAY_DEDUP_LOGS", "1")
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")


def _init_ray(address: Optional[str], verbose: bool) -> None:
    import logging

    import ray

    if not ray.is_initialized():
        ray.init(address=address, ignore_reinit_error=True, log_to_driver=verbose,
                 logging_level=logging.INFO if verbose else logging.ERROR, include_dashboard=False)


def _split_list(value: Optional[str]) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()] if value else []


def _column_types(args) -> dict[str, str]:
    types: dict[str, str] = {}
    for item in args.column_type or []:
        if "=" not in item:
            raise CLIError(f"--column-type expects COLUMN=TYPE, got {item!r}")
        col, typ = item.split("=", 1)
        types[col.strip()] = typ.strip()
    for col in _split_list(args.text_columns):
        types[col] = "text"
    for col in _split_list(args.categorical_columns):
        types[col] = "categorical"
    return types


def _print(args, text: str = "") -> None:
    if not getattr(args, "json", False) and not getattr(args, "quiet", False):
        print(text)


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and v != v):
            return ""
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    widths = {c: max(len(c), *(len(fmt(r.get(c))) for r in rows)) for c in cols}
    lines = ["  ".join(c.ljust(widths[c]) for c in cols)]
    lines += ["  ".join(fmt(r.get(c)).ljust(widths[c]) for c in cols) for r in rows]
    return "\n".join(lines)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-") or "dataset"


# ---- train ---------------------------------------------------------------------
def cmd_train(args) -> int:
    import numpy as np
    import pandas as pd

    import medley_waters as mw
    from medley_waters.core.targets import infer_task
    from medley_waters.data.io import load_dataset, read_raw_text_columns
    from medley_waters.ray_backend.train import DEFAULT_MEMORY_LIMIT

    targets = _split_list(args.target)
    if not targets:
        raise CLIError("--target is required: the column(s) to predict")
    limit = int(args.memory_limit_gb * 1024**3) if args.memory_limit_gb else DEFAULT_MEMORY_LIMIT
    distributed = True if args.distributed else (False if args.in_memory else None)

    started = time.time()
    _print(args, f"Loading {args.data} ...")
    data = load_dataset(args.data, memory_limit_bytes=limit, distributed=distributed)
    in_memory = isinstance(data, pd.DataFrame)
    raw_index_source = data if in_memory else None

    if in_memory:
        missing = [t for t in targets if t not in data.columns]
        if missing:
            raise CLIError(f"Target column(s) {missing} not in the dataset. Columns: {list(data.columns)}")
        # Read before --drop, so that a column can order or group the rows without being a feature
        order_by = {}
        for flag, col in (("--group-col", args.group_col), ("--time-col", args.time_col)):
            if col and (col not in data.columns or col in targets):
                raise CLIError(f"{flag} {col!r} is not a feature column of the dataset")
            order_by[flag] = data[col] if col else None
        if args.drop:
            data = data.drop(columns=[c for c in _split_list(args.drop) if c in data.columns])
        if args.label_sep is not None:
            if len(targets) != 1:
                raise CLIError("--label-sep works with a single target column")
            col = targets[0]
            data[col] = [[] if (v is None or (isinstance(v, float) and np.isnan(v)) or str(v) == "")
                         else [p.strip() for p in str(v).split(args.label_sep) if p.strip()]
                         for v in data[col]]
        data = data.dropna(subset=[t for t in targets if args.label_sep is None or t != targets[0]])
        y = data[targets[0]] if len(targets) == 1 else data[targets]
        X = data.drop(columns=targets)
        _print(args, f"  {len(data):,} rows, {X.shape[1]} feature columns, in memory")
    else:
        if len(targets) != 1 or args.label_sep is not None:
            raise CLIError("Large or remote datasets support one single-label target column for now")
        X, y = data, None
        _print(args, "  large or remote dataset: using the distributed tier (Ray Data + Ray Train)")

    task = args.task
    if task == "auto":
        if not in_memory:
            raise CLIError("Give --task regression|classification for large or remote datasets")
        task = infer_task(y)
        _print(args, f"  task not given; inferred {task} from the target")
    if task == "classification" and in_memory and len(targets) == 1 and args.label_sep is None:
        # SPEC D-4: predict labels spelled exactly as in the training file (TRUE stays TRUE).
        raw = read_raw_text_columns(args.data, targets)
        if raw is not None and len(raw) == len(raw_index_source):
            y = raw[targets[0]].reindex(y.index).rename(targets[0])
    if task == "regression" and len(targets) > 1:
        raise CLIError("Several target columns means multi-label classification; use --task classification")
    if args.time_col and not in_memory:
        raise CLIError("--time-col is not built for the distributed tier yet")
    if args.time_col and (args.group_col or args.validation_data):
        raise CLIError("--time-col cannot go together with "
                       + ("--group-col: choose the one that matches how the model will be used" if args.group_col
                          else "--validation-data: both decide which rows validate"))

    validation = None
    if args.validation_data:
        vdf = load_dataset(args.validation_data, memory_limit_bytes=limit, distributed=False)
        validation = (vdf.drop(columns=targets), vdf[targets[0]] if len(targets) == 1 else vdf[targets])

    id_columns = None if not args.id_columns else (
        [] if args.id_columns == "none" else _split_list(args.id_columns))
    fe: Any = not args.no_feature_engineering
    if fe and (args.no_ordinal or args.ordinal_skip or args.no_skew_fix or args.no_limits
               or args.features):
        fe = {}
        for group in _split_list(args.features) or []:  # SPEC F-11..F-13, forced on
            if group not in TARGET_AWARE:
                raise CLIError(f"--features: unknown group {group!r}; options: {', '.join(TARGET_AWARE)}")
            fe[group] = True
        if args.no_ordinal:
            fe["ordinal"] = False
        if args.ordinal_skip:
            fe["ordinal_skip"] = _split_list(args.ordinal_skip)
        if args.no_skew_fix:
            fe["skew"] = False
        if args.no_limits:
            fe["limits"] = False
    if args.formula:  # SPEC F-15
        from medley_waters.data.formulas import split_formula

        fe = {**(fe if isinstance(fe, dict) else {} if fe else {g: False for g in FEATURE_GROUPS}),
              "formulas": dict(split_formula(f) for f in args.formula)}
    common = dict(
        cv="auto" if args.cv is None else args.cv,
        feature_engineering=fe, target_transform=args.target_transform,
        groups=order_by["--group-col"].loc[X.index].to_numpy() if args.group_col and in_memory else None,
        device=args.device, column_types=_column_types(args) or None, id_columns=id_columns,
        validation_size=args.validation_size, validation_data=validation,
        distributed=distributed if in_memory else True, num_workers=args.workers,
        memory_limit_bytes=limit, random_state=args.seed, explain=args.explain,
    )
    if args.time_col:  # SPEC V-7
        common["times"] = order_by["--time-col"].loc[X.index]
    if args.final != "refit":  # SPEC V-6
        common["final"] = args.final
    if args.text_features != "auto" or args.embedding_model:  # SPEC N-1
        from medley_waters.text.embed import resolve_text_features

        common["text_features"] = resolve_text_features(args.text_features)
        common["embedding_model"] = args.embedding_model
    if args.text_model and args.algorithm != "auto":
        raise CLIError("--text-model adds a candidate to --algorithm auto; to train only the "
                       "language model use --algorithm text_transformer")
    if args.tune_threshold:
        if task != "classification":
            raise CLIError("--tune-threshold is for classification; the target is being treated as "
                           "regression (pass --task classification if it holds classes)")
        common["tune_threshold"] = True if args.tune_threshold == "auto" else args.tune_threshold
    if args.explain:
        from medley_waters.explain import require_shap

        require_shap()  # fail before training, not after
    if not in_memory:
        common["target"] = targets[0]

    if task == "regression" and in_memory:  # SPEC G-6
        from medley_waters.core.targets import describe_profile, profile_regression_target
        from medley_waters.ray_backend.auto import loss_candidates

        profile = profile_regression_target(y)
        _print(args, f"  target shape: {describe_profile(profile)}")
        extra = loss_candidates(profile) if args.algorithm == "auto" and not args.candidates else []
        if extra:
            _print(args, f"    also trying {', '.join(extra)} (squared error is still tried)")
        if extra and not args.metric:
            _print(args, "    selecting on rmse, which every loss can win: it rewards predicting the "
                         "mean, as r2 does")
            if profile.get("zero_heavy"):
                _print(args, "    tweedie_deviance is also reported; --metric tweedie_deviance to "
                             "select on it")
            if profile.get("heavy_tails"):
                _print(args, "    --metric mae if the outliers are noise you do not need to predict")
        if profile.get("right_skewed"):  # SPEC Y-4
            if args.metric == "rmsle" or args.target_transform == "log":
                _print(args, "    training on log(1 + target); predictions come back in target units")
            else:
                _print(args, "    rmsle is also reported. If errors are judged relative to the value "
                             "(e.g. a score on log prices), use --metric rmsle: models then train on "
                             "log(1 + target)")

    data_check = None
    if in_memory and len(targets) == 1 and args.label_sep is None and not args.no_check:  # SPEC DC-7
        from medley_waters.check_cli import warn_before_training

        data_check = warn_before_training(
            X, y, targets[0], task, group_col=args.group_col, time_col=args.time_col,
            own_validation=validation is not None, id_columns=id_columns, column_types=common["column_types"],
            seed=args.seed, say=lambda text: _print(args, text))

    if args.algorithm == "auto":
        _print(args, f"Comparing algorithms for {task} ...")
        model, board = mw.auto_train(task, X, y, candidates=_split_list(args.candidates) or None,
                                     tune_samples=args.tune, metric=args.metric,
                                     ensemble=not args.no_ensemble, ensemble_size=args.ensemble_size,
                                     feature_check=not args.no_feature_check,
                                     text_model=_text_model_option(args.text_model),
                                     neural=args.neural, search=args.search,
                                     also=_split_list(args.also) or None, **common)
    else:
        tune = (mw.TuneOptions(num_samples=args.tune, metric=args.metric, search=args.search)
                if args.tune > 1 else None)
        _print(args, f"Training {task}/{args.algorithm} ...")
        model = mw.train(task, args.algorithm, X, y, tune_options=tune, **common)
        board = pd.DataFrame([{"algorithm": args.algorithm, **model.metrics}])

    out = Path(args.out) if args.out else Path("mw-models") / (
        f"{_slug(Path(str(args.data).rstrip('/')).stem)}-{model.algorithm}-{time.strftime('%Y%m%d-%H%M%S')}")
    model.save(out)
    board.to_csv(out / "leaderboard.csv", index=False)
    info = model.info()
    report = {"model_path": str(out.resolve()), "data": str(args.data), "target": targets,
              "seconds": round(time.time() - started, 1), "leaderboard": board.to_dict(orient="records"),
              **info}
    if data_check is not None:
        report["data_check"] = data_check
    if model.explanation is not None:
        report["importance"] = model.explanation
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))

    if args.json:
        print(json.dumps(report, default=str))
        return 0
    from medley_waters.ray_backend.metrics import DEFAULT_METRIC, METRIC_MODES

    primary = args.metric or (model.target_profile or {}).get("selection_metric") or \
        DEFAULT_METRIC[mw.Paradigm.parse(task)]
    validation = info.get("validation") or {}
    scheme = (f"{validation['folds']}-fold cross-validation" + (", grouped" if validation.get("grouped") else "")
              if validation.get("scheme") == "cv" else "holdout split")
    if validation.get("ordered_by"):
        scheme = (f"{validation['folds']} tests in time order by {validation['ordered_by']}"
                  if validation.get("scheme") == "cv" else f"tested on the latest rows by {validation['ordered_by']}")
    if len(board) > 1:
        records = board.to_dict(orient="records")
        for r in records:  # show the primary metric as "mean ± spread"
            std = r.get(f"{primary}_std")
            if isinstance(r.get(primary), float) and isinstance(std, float) and std == std:
                r[primary] = f"{r[primary]:.4f} ± {std:.4f}"
        others = [c for c in board.columns if c in METRIC_MODES and c != primary]
        cols = ["algorithm", primary] + others + (["device"] if "device" in board else [])
        _print(args, f"\nLeaderboard ({scheme}; ensembles scored on out-of-fold predictions)\n"
               + _table(records, cols))
        if "error" in board and board["error"].notna().any():
            for r in board[board["error"].notna()].itertuples():
                _print(args, f"  skipped {r.algorithm}: {r.error}")
    _print(args, f"\nBest: {model.key}  ({info['task']}, {info['tier']}, {info['device_used']}, {scheme})")
    if info.get("ensemble"):
        e = info["ensemble"]
        weights = f", weights {e['weights']}" if e.get("weights") else ""
        _print(args, f"  ensemble: {e['method']} of {', '.join(e['members'])}{weights}")
    if info.get("loss"):
        _print(args, f"  loss: {info['loss']}  (selected on {primary})")
    if info.get("id_columns"):
        _print(args, f"  id columns (not used as features, kept in predictions): {info['id_columns']}")
    eng = info.get("engineered_features") or {}
    for col, rule in (eng.get("split_columns") or {}).items():
        _print(args, f"  split {col!r} on {rule['delimiter']!r} into {rule['parts']} parts")
    for col, feats in (eng.get("id_group_features") or {}).items():
        _print(args, f"  from {col!r}: {', '.join(feats)}")
    if eng.get("ordinal_columns"):
        cols = eng["ordinal_columns"]
        _print(args, f"  ordered scales ({len(cols)} columns, kept as categories too): "
                     + ", ".join(f"{c} ({r['scale']})" for c, r in cols.items()))
    if eng.get("year_features"):
        yf = eng["year_features"]
        _print(args, f"  years before {yf['reference']}: {', '.join(yf['features'])}")
    for feat, text in (eng.get("formulas") or {}).items():
        _print(args, f"  {feat} = {text}")
    for feat, cols in (eng.get("sum_features") or {}).items():
        _print(args, f"  {feat} = {' + '.join(cols)}")
    fc = info.get("feature_check")
    if fc:
        refs = " and ".join(fc["reference_models"])
        for g, r in fc["groups"].items():
            gain, on = r["relative_gain"], r["on"]
            state = "on" if on is True else f"on for {'tree' if on == 'trees' else 'scaled'} models" \
                if on else "off"
            _print(args, f"  feature check, {g}: {state} "
                         f"(turning it {'on' if r['tried'] else 'off'} made {fc['metric']} "
                         f"{abs(gain):.2%} {'better' if gain > 0 else 'worse'} on average, {refs})")
    _print_text(args, info)
    if info.get("target_transform"):
        _print(args, f"  target: trained on log(1 + {', '.join(info.get('target') or ['y'])}), "
                     "predictions in target units")
    for k, v in model.metrics.items():
        if k.endswith("_std"):
            continue
        std = model.metrics.get(f"{k}_std")
        _print(args, f"  {k:<18} {v:.4f}" + (f" ± {std:.4f}" if std is not None else ""))
    if primary in (validation.get("latest") or {}):  # SPEC V-7
        _print(args, f"  the latest test alone: {primary} {validation['latest'][primary]:.4f} (closest to real use: "
                     "the newest rows, predicted by a model that saw nearly all earlier ones)")
    if model.decision:
        from medley_waters.ray_backend.threshold import describe

        d = model.decision
        if "score_tuned" in d:
            verdict = "applied" if d["applied"] else "not applied"
            _print(args, f"  threshold tuning ({verdict}): {d['metric']} {d['score_default']:.4f} at the "
                         f"default rule, {d['score_tuned']:.4f} tuned (cross-validated on out-of-fold "
                         "predictions)")
        _print(args, f"    {describe(d, model.classes)}")
        if d.get("metric_note"):
            _print(args, f"    note: {d['metric_note']}")
    if info.get("device_note"):
        _print(args, f"  note: {info['device_note']}")
    if model.explanation is not None:
        _print_importance(args, model.explanation)
    _print(args, f"\nSaved to {out}  ({report['seconds']}s)")
    _print(args, f"  predict:  mw predict {out} NEW_DATA -o predictions.csv")
    _print(args, f"  serve:    mw serve {out}")
    return 0


def _text_model_option(value):
    if not value:
        return None
    return True if value == "default" else value


def _print_text(args, info: dict) -> None:
    """SPEC N-5: how free-text columns were turned into features, and why."""
    tc = info.get("text_check")
    tf = info.get("text_features")
    if tc and tc.get("scores"):
        refs = " and ".join(tc["reference_models"])
        gains = ", ".join(f"{k} {v:+.2%}" for k, v in tc["gains"].items())
        _print(args, f"  text check ({', '.join(tc['text_columns'])}): {tc['chosen']} "
                     f"({tc['metric']} vs TF-IDF: {gains}; {refs}; {tc['embedding_model']})")
    elif tc and tc.get("note"):
        _print(args, f"  text columns {', '.join(tc['text_columns'])}: TF-IDF ({tc['note']})")
    if isinstance(tf, dict) and tf.get("features") == "fine-tuned language model":
        _print(args, f"  text: fine-tuned language model {tf['model']}")


def _print_importance(args, exp: dict, top: int = 10) -> None:
    units = "target units" if exp["units"] == "target" else "probability"
    about = f", explaining P({exp['explained_class']})" if "explained_class" in exp else ""
    _print(args, f"\nWhat drives the predictions (mean |SHAP|, {units}{about}; {exp['method']}, "
                 f"{exp['rows']:,} rows)")
    rows = [{"column": r["feature"], "mean |SHAP|": r["mean_abs_shap"], "share": f"{r['share']:.0%}"}
            for r in exp["by_column"][:top]]
    _print(args, _table(rows, ["column", "mean |SHAP|", "share"]))
    split = [r for r in exp["by_feature"] if r["feature"] not in {c["feature"] for c in exp["by_column"]}]
    if split:
        _print(args, "  engineered features: " + ", ".join(
            f"{r['feature']} {r['mean_abs_shap']:.3g}" for r in split[:6]))
    _print(args, "  charts and full tables: explanations/ in the model folder")


# ---- predict -------------------------------------------------------------------
def _write(df, path: str) -> None:
    if path == "-":
        df.to_csv(sys.stdout, index=False)
        return
    ext = Path(path).suffix.lower()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if ext in (".parquet", ".pq"):
        df.to_parquet(path, index=False)
    elif ext == ".jsonl":
        df.to_json(path, orient="records", lines=True)
    elif ext == ".json":
        df.to_json(path, orient="records")
    else:
        df.to_csv(path, index=False)


def cmd_predict(args) -> int:
    import pandas as pd

    import medley_waters as mw
    from medley_waters.data.io import load_dataset
    from medley_waters.ray_backend.distributed import read_any
    from medley_waters.ray_backend.train import DEFAULT_MEMORY_LIMIT

    model = mw.load(args.model)
    features = model.estimator.feature_names_ or []
    keep: Any = "ids" if args.ids_only else (
        args.keep_columns if args.keep_columns in ("ids", "all", "none") else _split_list(args.keep_columns))
    data = load_dataset(args.data, memory_limit_bytes=DEFAULT_MEMORY_LIMIT, distributed=None)

    def predict_frame(df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in features if c not in df.columns and c not in model.id_columns]
        if missing:
            raise CLIError(f"Dataset is missing feature columns the model needs: {missing}")
        if args.proba and not model.estimator.supports_proba:
            raise CLIError("This model does not produce probabilities")
        return model.predict_frame(df, keep=keep, proba=args.proba, label_sep=args.label_sep,
                                   explain=args.explain, explain_class=args.explain_class)

    if args.explain_class is not None and not args.explain:
        args.explain = True
    if args.explain:
        from medley_waters.explain import require_shap

        require_shap()
        if args.explain_class is not None and model.classes is not None and \
                str(args.explain_class) not in {str(c) for c in model.classes}:
            raise CLIError(f"--explain-class {args.explain_class!r} is not one of the classes {model.classes}")
        if model.background is None:
            print("note: the model was trained without --explain, so SHAP values use a sample of "
                  "this data as the reference rows", file=sys.stderr)

    if isinstance(data, pd.DataFrame):
        result = predict_frame(data)
        _write(result, args.out)
        if args.out != "-":
            print(f"Wrote {len(result):,} predictions to {args.out}", file=sys.stderr)
        return 0

    # Large or remote: stream through Ray Data and write a Parquet folder.
    _init_ray(args.ray_address, args.verbose)
    out = args.out if args.out not in ("-", "predictions.csv") else "predictions_parquet"
    read_any(data).map_batches(predict_frame, batch_format="pandas").write_parquet(out)
    print(f"Wrote predictions to {out}/ (Parquet, one file per block)", file=sys.stderr)
    return 0


# ---- serve / info / algorithms / doctor -------------------------------------------
def cmd_serve(args) -> int:
    import ray
    from ray import serve

    import medley_waters as mw

    model = mw.load(args.model)
    name = args.name or _slug(model.key.replace("/", "-"))
    serve.start(http_options={"host": args.host, "port": args.port})
    replicas: Any = "auto" if args.replicas == "auto" else int(args.replicas)
    mw.serve(model, name=name, num_replicas=replicas)
    print(f"Serving {model.key} at http://{args.host}:{args.port}/{name}")
    print(f"  GET  info:     curl http://localhost:{args.port}/{name}")
    print(f"  POST predict:  curl -X POST http://localhost:{args.port}/{name} "
          "-H 'Content-Type: application/json' -d '{\"instances\": [{...}]}'")
    print("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        mw.shutdown()
        ray.shutdown()
    return 0


def cmd_info(args) -> int:
    import medley_waters as mw

    info = mw.load(args.model).info()
    if args.json:
        print(json.dumps(info, default=str))
        return 0
    print(f"{info['algorithm']}  ({info['task']}, {info['tier']}, trained on {info['device_used']})")
    print("metrics:  " + ", ".join(f"{k}={v:.4f}" for k, v in info["metrics"].items()))
    if info.get("loss"):
        prof = info.get("target_profile") or {}
        print(f"loss:     {info['loss']}" + (f"  (selected on {prof['selection_metric']})"
                                            if prof.get("selection_metric") else ""))
    if info.get("classes"):
        print(f"classes:  {info['classes']}")
    if info.get("threshold"):
        from medley_waters.ray_backend.threshold import describe

        print(f"decision: {describe(info['threshold'], info.get('classes'))}")
    print("features:")
    for col, typ in (info.get("schema") or {}).items():
        print(f"  {col:<30} {typ}")
    exp = info.get("explanation")
    if exp:
        print(f"top columns (mean |SHAP|, {'target units' if exp['units'] == 'target' else 'probability'}):")
        for r in exp["top_columns"]:
            print(f"  {r['feature']:<30} {r['mean_abs_shap']:.4g}  ({r['share']:.0%})")
    return 0


def cmd_algorithms(args) -> int:
    import medley_waters as mw

    rows = mw.list_algorithms(None if args.task == "auto" else args.task)
    if args.json:
        print(json.dumps(rows))
        return 0
    view = [{"algorithm": r["key"], "family": r["family"], "installed": r["available"],
             "gpu": r["gpu"], "large data": r["distributed"],
             "multi-label": r.get("multilabel") or "", "description": r["description"]} for r in rows]
    print(_table(view, list(view[0])))
    return 0


def cmd_doctor(args) -> int:
    import medley_waters as mw

    hw = mw.hardware()
    if args.json:
        print(json.dumps(hw))
        return 0
    gpus = hw["local_gpus"]
    print("GPUs:", ", ".join(f"{g['name']} ({g['memory_mb']} MB)" for g in gpus) if gpus else "none found")
    print("Device policy:", hw["device_policy"], "(set MW_DEVICE=cpu|gpu|auto to change)")
    print("Backends:")
    for name, b in hw["backends"].items():
        state = "missing" if not b.get("installed") else f"{b.get('version', '')} cuda_build={b.get('cuda_build')}"
        print(f"  {name:<10} {state}")
    print("Suggested install:", hw["install_hint"])
    return 0


def cmd_mcp(args) -> int:
    """SPEC P: serve the tools over MCP. stdout belongs to the protocol in stdio mode,
    so every message here goes to stderr."""
    from .mcp_server import Workspace, require_mcp, run

    require_mcp()
    roots = args.root or [os.environ.get("MW_MCP_ROOT") or os.getcwd()]
    ws = Workspace(roots=[Path(r) for r in roots], allow_remote=args.allow_remote,
                   models_dir=args.models, rag_index=args.index)
    transport = "streamable-http" if args.http else "stdio"
    where = "stdio" if not args.http else f"http://{args.host}:{args.port}{args.path or '/mcp'}"
    print(f"medley-waters MCP server on {where}; workspace roots: "
          + ", ".join(str(r) for r in ws.roots), file=sys.stderr)
    if args.http and args.host not in ("127.0.0.1", "localhost", "::1"):
        print("warning: listening beyond this machine with no authentication; anyone who can "
              "reach the port can train models and read files inside the roots", file=sys.stderr)
    run(ws, transport=transport, host=args.host, port=args.port, max_jobs=args.max_jobs,
        path=args.path, keep_jobs=args.keep_jobs, allow_code=args.allow_code)
    return 0


# ---- parser --------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mw", description="Medley-Waters: pick an ML algorithm, train and serve it on Ray.")
    p.add_argument("--debug", action="store_true", help="show full tracebacks")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    t = sub.add_parser("train", help="train a model from a dataset location",
                       description="Train a model. Only DATA and --target are required.")
    t.add_argument("data", help="file, folder, glob or URI (csv, tsv, parquet, json, jsonl, xlsx; s3://, gs://)")
    t.add_argument("-t", "--target", required=True,
                   help="column to predict; several comma-separated columns = multi-label")
    t.add_argument("--task", choices=TASKS, default="auto",
                   help="regression or classification (default: inferred from the target)")
    t.add_argument("-a", "--algorithm", default="auto",
                   help="algorithm name, or 'auto' to compare a shortlist and keep the best (default)")
    t.add_argument("--candidates", help="comma-separated algorithms for --algorithm auto")
    t.add_argument("--also", metavar="ALGO,...", help="algorithms to compare in addition to the usual shortlist")
    t.add_argument("--tune", type=int, default=0, metavar="N",
                   help="hyperparameter search with N trials on the chosen algorithm")
    t.add_argument("--search", choices=("auto", "tpe", "random"), default="auto",
                   help="how --tune picks settings: tpe (Optuna, learns from earlier trials; "
                        "default when installed) or random. Both try the defaults first")
    t.add_argument("--final", choices=("refit", "bag"), default="refit",
                   help="model kept after cross-validation: refit the best settings on all rows "
                        "(default), or bag = average the fold models already trained (often a "
                        "little more accurate, k times slower to predict)")
    t.add_argument("--metric", help="metric to optimise (default: rmse for regression, f1_macro for "
                                    "classification). Regression also takes mae, r2, rmsle "
                                    "(RMSE of log(1 + y), i.e. relative errors; trains on the log "
                                    "target) and tweedie_deviance (targets >= 0)")
    t.add_argument("--target-transform", choices=("auto", "log", "none"), default="auto",
                   help="regression: 'log' trains on log(1 + target) and predicts back in target "
                        "units; 'auto' (default) does so when --metric is rmsle")
    t.add_argument("--label-sep", metavar="SEP",
                   help="target cells hold several labels separated by SEP (multi-label), e.g. '|'")
    t.add_argument("--drop", help="comma-separated columns to ignore (leaks, irrelevant columns)")
    t.add_argument("--id-columns",
                   help="row-id columns: not used as features, copied into predictions "
                        "(default: detected, e.g. PassengerId; 'none' to disable)")
    t.add_argument("--text-columns", help="force these columns to be treated as free text")
    t.add_argument("--text-features", choices=("auto", "tfidf", "embeddings", "both"),
                   default="auto",
                   help="free-text columns as TF-IDF, sentence embeddings, or both. auto (default): "
                        "with --algorithm auto and the 'text' extra installed, keep embeddings only "
                        "if they score better; otherwise TF-IDF")
    t.add_argument("--embedding-model", metavar="NAME",
                   help="sentence-embedding model from Hugging Face (default BAAI/bge-small-en-v1.5)")
    t.add_argument("--text-model", nargs="?", const="default", metavar="NAME",
                   help="also fine-tune a pretrained language model (default distilroberta-base, "
                        "or a Hugging Face NAME) as a candidate. Slow without a GPU")
    t.add_argument("--neural", choices=("auto", "on", "off"), default=None,
                   help="neural tabular models TabICL and TabM as auto-mode candidates. auto "
                        "(default): each up to its row limit (CPU: TabICL 3k rows, TabM 20k; "
                        "GPU: 100k, 1M); on: whatever the size; off: never. Default: env MW_NEURAL, "
                        "else auto")
    t.add_argument("--categorical-columns", help="force these columns to be treated as categories")
    t.add_argument("--column-type", action="append", metavar="COL=TYPE",
                   help="override a column type (numeric, boolean, categorical, text, datetime)")
    t.add_argument("--validation-data", help="separate validation dataset (default: hold out a split)")
    t.add_argument("--validation-size", type=float, default=0.2,
                   help="holdout fraction when cross-validation is off")
    t.add_argument("--cv", type=int, metavar="N",
                   help="N-fold cross-validation; 0 = single holdout (default: 5 folds up to "
                        "50k rows, holdout above)")
    t.add_argument("--group-col", metavar="COL",
                   help="keep rows with the same value in COL in the same fold (e.g. a family "
                        "or customer column)")
    t.add_argument("--time-col", metavar="COL",
                   help="a date or number that orders the rows in time: every test is on later rows than the "
                        "training rows. Use it when the model will predict the future")
    t.add_argument("--no-check", action="store_true",
                   help="skip the data check (mw check) that warns about leaks, repeated people or things, "
                        "and time order")
    t.add_argument("--no-feature-engineering", action="store_true",
                   help="don't split combined columns (e.g. 'B/0/P') or derive id-group features")
    t.add_argument("--no-ordinal", action="store_true",
                   help="don't add ordered versions of rating-scale columns (Po/Fa/TA/Gd/Ex, "
                        "Low/Medium/High, ...)")
    t.add_argument("--ordinal-skip", metavar="COLS",
                   help="comma-separated columns that are not ordered even if they look like a scale")
    t.add_argument("--no-skew-fix", action="store_true",
                   help="don't log-transform skewed numeric columns for linear/kernel/neural models")
    t.add_argument("--no-limits", action="store_true",
                   help="let linear/kernel/neural models use values, and give predictions, far "
                        "outside the training data")
    t.add_argument("--features", metavar="GROUPS",
                   help="force target-aware feature groups on: arithmetic (a+b, a-b, a*b, a/b of "
                        "numeric pairs), target_encoding (category -> mean target, out-of-fold), "
                        "group_stats (value minus its category's mean). Without it, auto mode "
                        "tries each and keeps it only if cross-validation improves")
    t.add_argument("--formula", action="append", metavar="NAME=EXPR",
                   help="add a column calculated from others, e.g. \"speed = distance / minutes\"; "
                        "repeatable. Allowed: + - * / ( ) **, comparisons, and, or, log, sqrt, abs, min, max; "
                        "`backticks` around names with spaces")
    t.add_argument("--no-feature-check", action="store_true",
                   help="with --algorithm auto: skip the cross-validated check that keeps optional "
                        "feature groups (ordered scales, years, name-based sums) only if they help")
    t.add_argument("--no-ensemble", action="store_true",
                   help="don't try ensembling the top models (with --algorithm auto)")
    t.add_argument("--ensemble-size", type=int, default=3, metavar="K",
                   help="how many top models an ensemble may combine (default 3)")
    t.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto",
                   help="auto uses a GPU when present (default)")
    g = t.add_mutually_exclusive_group()
    g.add_argument("--distributed", action="store_true", help="force the distributed tier")
    g.add_argument("--in-memory", action="store_true", help="force the in-memory tier")
    t.add_argument("--workers", type=int, help="Ray Train workers for the distributed tier")
    t.add_argument("--memory-limit-gb", type=float, help="above this, use the distributed tier (default 2)")
    t.add_argument("-o", "--out", help="model folder (default: mw-models/<data>-<algorithm>-<time>)")
    t.add_argument("--explain", action="store_true",
                   help="compute SHAP feature importance (saved with charts under explanations/)")
    t.add_argument("--tune-threshold", nargs="?", const="auto", metavar="METRIC",
                   help="classification: tune the decision cutoff on out-of-fold predictions "
                        "(binary: one cutoff; multi-label: one per label; multi-class: class "
                        "weights). Optimises --metric, or f1_macro when that metric ignores the "
                        "cutoff; or give a METRIC, e.g. --tune-threshold accuracy")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--json", action="store_true", help="print the result as one JSON object")
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="predict with a saved model")
    pr.add_argument("model", help="model folder from 'mw train'")
    pr.add_argument("data", help="dataset location with the same feature columns")
    pr.add_argument("-o", "--out", default="predictions.csv",
                    help="output file (.csv, .parquet, .json, .jsonl) or '-' for stdout")
    pr.add_argument("--proba", action="store_true", help="add class/label probabilities")
    pr.add_argument("--keep-columns", default="all",
                    help="input columns to copy into the output: 'all' (default), 'ids' (only id "
                         "columns such as PassengerId), 'none', or a comma list")
    pr.add_argument("--ids-only", action="store_true",
                    help="write only the id column(s) and the prediction, e.g. for a submission file")
    pr.add_argument("--label-sep", default="|", help="separator for multi-label predictions")
    pr.add_argument("--explain", action="store_true",
                    help="add SHAP columns: each input column's contribution to the prediction")
    pr.add_argument("--explain-class", metavar="LABEL",
                    help="explain this class's probability (default: the predicted class; "
                         "for yes/no targets the second class, e.g. True)")
    pr.set_defaults(func=cmd_predict)

    s = sub.add_parser("serve", help="serve a saved model over HTTP with Ray Serve")
    s.add_argument("model")
    s.add_argument("--name", help="URL path (default: from the algorithm)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--replicas", default="1", help="number of replicas, or 'auto' to autoscale")
    s.set_defaults(func=cmd_serve)

    i = sub.add_parser("info", help="describe a saved model")
    i.add_argument("model")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_info)

    a = sub.add_parser("algorithms", help="list available algorithms")
    a.add_argument("--task", choices=TASKS, default="auto")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_algorithms)

    d = sub.add_parser("doctor", help="show GPUs and installed backends")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_doctor)

    from .check_cli import add_check_parser

    add_check_parser(sub)

    from .study_cli import add_study_parser

    add_study_parser(sub)

    from .rag_cli import add_rag_parser

    add_rag_parser(sub)

    from .recommend_cli import add_recommend_parser

    add_recommend_parser(sub)

    from .finetune_cli import add_finetune_parser

    add_finetune_parser(sub)

    from .agent_cli import add_agent_parser             # last: it takes over options of the three above

    add_agent_parser(sub)

    m = sub.add_parser("mcp", help="MCP server so AI agents (Claude, Cursor, VS Code) can use mw",
                       description="Serve medley-waters tools over the Model Context Protocol. "
                                   "An MCP client starts this command; it talks over stdin/stdout "
                                   "unless --http is given.")
    m.add_argument("--root", action="append", metavar="DIR",
                   help="folder the agent may read and write (repeatable; default: env "
                        "MW_MCP_ROOT, else the current folder). Relative paths start at the first")
    m.add_argument("--models", metavar="DIR", help="where models are saved (default ROOT/mw-models)")
    m.add_argument("--index", metavar="DIR",
                   help="default RAG index (default: env MW_RAG_INDEX, else ROOT/mw-rag-index)")
    m.add_argument("--allow-remote", action="store_true",
                   help="let tools read remote datasets (s3://, gs://, https://)")
    m.add_argument("--allow-code", action="store_true",
                   help="let finetune_train run a scoring function from a Python file in the workspace")
    m.add_argument("--max-jobs", type=int, default=1,
                   help="jobs (training, prediction, indexing) that run at once; others queue")
    m.add_argument("--keep-jobs", action="store_true",
                   help="let running jobs finish after the server exits (default: stop them)")
    m.add_argument("--http", action="store_true",
                   help="serve over Streamable HTTP instead of stdio")
    m.add_argument("--host", default="127.0.0.1", help="with --http (default: this machine only)")
    m.add_argument("--port", type=int, default=8765, help="with --http")
    m.add_argument("--path", help="with --http: URL path (default /mcp)")
    m.set_defaults(func=cmd_mcp)

    for sp in (t, pr, s):
        sp.add_argument("--ray-address", help="connect to an existing Ray cluster (default: start locally)")
        sp.add_argument("-v", "--verbose", action="store_true", help="show Ray logs")
    t.add_argument("-q", "--quiet", action="store_true")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    from .agent_cli import one_word

    args = build_parser().parse_args(one_word(sys.argv[1:] if argv is None else argv))
    _quiet_ray()
    try:
        if args.command == "rag" and args.rag_command == "serve":
            _init_ray(None, False)
        if args.command == "finetune" and args.finetune_command in ("check", "advise", "train", "serve"):
            _init_ray(None, args.verbose)
        if args.command in ("train", "predict", "serve") and (args.command != "predict" or args.ray_address):
            _init_ray(args.ray_address, args.verbose)
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:  # output piped into e.g. `head`
        try:
            sys.stdout = open(os.devnull, "w")
        except OSError:
            pass
        return 0
    except Exception as exc:
        if args.debug:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
