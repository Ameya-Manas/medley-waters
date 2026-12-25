"""``mw check``: is this table safe to train on? (SPEC DC)"""
from __future__ import annotations

import json
import shlex
import textwrap
import time
from typing import Any, Optional

WIDTH = 100


def print_findings(findings: list[dict[str, Any]], say=print) -> None:
    for f in findings:
        mark = "!" if f["level"] == "warning" else "-"
        text = f["message"]
        if text.split()[0] in ("a", "answers", "columns", "only", "some", "your"):  # not a column's name
            text = text[0].upper() + text[1:]
        say(textwrap.fill(text + ".", WIDTH, initial_indent=f"  {mark} ",
                          subsequent_indent="    ", break_long_words=False, break_on_hyphens=False))
        if f["question"]:
            say(textwrap.fill(f["question"] + advice(f), WIDTH, initial_indent="    ", subsequent_indent="    ",
                              break_long_words=False, break_on_hyphens=False))


def advice(f: dict[str, Any]) -> str:
    """What to do for each answer to the question."""
    from .data.checks import train_flags

    if not f["option"]:
        return " If not, leave out one or more of them with --drop." if f["kind"] in ("formula", "too_easy") else ""
    flags = " ".join(shlex.quote(a) for a in train_flags(f["option"]))
    return f" If {'so' if f['kind'] in ('groups', 'time') else 'not'}: {flags}"


def warn_before_training(X, y, target: str, task: str, *, group_col: Optional[str], time_col: Optional[str],
                         own_validation: bool, id_columns, column_types, seed: int, say) -> dict[str, Any]:
    """The check inside ``mw train`` (SPEC DC-7): prints warnings, changes nothing, and never
    stops a training run."""
    from .data.checks import check_data

    try:
        chosen = {"group_col": group_col, "time_col": time_col}
        r = check_data(X.assign(**{target: y}), target, task=task, id_columns=id_columns, column_types=column_types,
                       random_state=seed, choose_split=not (group_col or time_col or own_validation),
                       **{k: v if v in X.columns else None for k, v in chosen.items()})
    except Exception as exc:  # the check is a service, not a condition
        say(f"  data check skipped: {exc}")
        return {"error": str(exc)}
    warned = [f for f in r["findings"] if f["level"] == "warning"]
    if warned:
        n = len(warned)
        say(f"\nData check: {n} thing{'s' if n > 1 else ''} could make the scores below look better than they are")
        print_findings(warned, say)
        say("  Nothing was changed. mw check shows the notes too; --no-check skips this.\n")
    return r


def cmd_check(args) -> int:
    from .cli import CLIError, _column_types, _split_list
    from .data.checks import check_data, train_flags
    from .data.io import load_dataset

    targets = _split_list(args.target)
    if len(targets) != 1:
        raise CLIError("mw check looks at one target column at a time")
    say = (lambda *_: None) if args.json else print
    started = time.time()
    data = load_dataset(args.data, memory_limit_bytes=0, distributed=False)
    if args.drop:
        data = data.drop(columns=[c for c in _split_list(args.drop) if c in data.columns])
    new = load_dataset(args.new_data, memory_limit_bytes=0, distributed=False) if args.new_data else None
    ids = None if not args.id_columns else [] if args.id_columns == "none" else _split_list(args.id_columns)
    r = check_data(data, targets[0], task=args.task, new_data=new, id_columns=ids,
                   column_types=_column_types(args) or None, random_state=args.seed)
    drop = _split_list(args.drop) + [c for c in r["options"].get("drop", [])]
    options = {**r["options"], **({"drop": drop} if drop else {})}
    argv = ["mw", "train", str(args.data), "--target", targets[0]]
    if args.task != "auto":
        argv += ["--task", args.task]
    r["command"] = " ".join(shlex.quote(a) for a in argv + train_flags(options))
    r["seconds"] = round(time.time() - started, 1)
    if args.json:
        print(json.dumps(r, default=str))
        return 0
    say(f"{args.data}: {r['rows']:,} rows, {r['columns']} columns, {r['task']} of {r['target']}")
    warned = [f for f in r["findings"] if f["level"] == "warning"]
    notes = [f for f in r["findings"] if f["level"] != "warning"]
    if warned:
        say(f"\nWarnings ({len(warned)})")
        print_findings(warned, say)
    else:
        say("\nNo warnings. That is no proof: a column that leaks only a little looks like a good column.")
    if notes:
        say(f"\nNotes ({len(notes)})")
        print_findings(notes, say)
    if r["options"]:
        say("\nThe careful choice, if you are not sure about an answer:")
        say(f"  {r['command']}")
    if new is None and warned:
        say("\nWith --new-data FILE (a sample of the rows to predict) the check can answer some of these itself.")
    return 0


def add_check_parser(sub) -> None:
    from .cli import TASKS

    c = sub.add_parser("check", help="look for leaks, repeated people or things, and time order in a table",
                       description="Look for reasons why a model trained on this table would look better than it "
                                   "is. Trains only small test models and changes nothing.")
    c.add_argument("data", help="file, folder or glob (csv, tsv, parquet, json, jsonl, xlsx)")
    c.add_argument("-t", "--target", required=True, help="column to predict")
    c.add_argument("--task", choices=TASKS, default="auto")
    c.add_argument("--new-data", metavar="FILE",
                   help="a sample of the rows you will predict later: shows which columns are missing there, "
                        "whether people or things are new, and whether dates are later")
    c.add_argument("--drop", help="comma-separated columns to leave out")
    c.add_argument("--id-columns", help="row-id columns (default: detected; 'none' to disable)")
    c.add_argument("--text-columns", help="force these columns to be treated as free text")
    c.add_argument("--categorical-columns", help="force these columns to be treated as categories")
    c.add_argument("--column-type", action="append", metavar="COL=TYPE",
                   help="override a column type (numeric, boolean, categorical, text, datetime)")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--json", action="store_true", help="print the result as one JSON object")
    c.set_defaults(func=cmd_check)
