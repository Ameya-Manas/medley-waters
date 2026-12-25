"""``mw study``: a study in steps, for whoever has the ideas (SPEC AG-13).

``mw agent`` runs a whole study with one language model. Here each step is a command, so a
person or an assistant (through ``mw mcp``) can bring the ideas. The study lives in its folder
between the steps, and the rules are the same: this module only opens it and prints the result.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from .agent_cli import _interactive, add_table_options, ask_in_terminal, labels_as_written, print_report, settings_from


def _say(args):
    """With --json the result is alone on stdout, and progress goes to stderr."""
    return lambda text="": print(text, file=sys.stderr if args.json else sys.stdout, flush=True)


def _answers(values: Optional[list[str]]) -> dict[str, Optional[bool]]:
    from .cli import CLIError

    meaning = {"yes": True, "no": False, "unknown": None}
    out: dict[str, Optional[bool]] = {}
    for v in values or []:
        question, _, said = v.rpartition("=")
        if not question or said.strip().lower() not in meaning:
            raise CLIError(f"--answer expects QUESTION=yes, no or unknown, got {v!r}")
        out[question.strip()] = meaning[said.strip().lower()]
    return out


def _print_questions(questions: list[dict[str, Any]]) -> None:
    print("\nNothing was started, because only you can answer this:")
    for q in questions:
        print(f"\n  {q['finding']}.\n  {q['question']}")
        for word, key in (("yes", "yes"), ("no", "no"), ("unknown", "not_known")):
            print(f"    --answer \"{q['id']}={word}\"  to {q[key]}")


def cmd_start(args) -> int:
    from .agent import OpenQuestions, Study, StudySettings
    from .cli import CLIError, _init_ray
    from .data.io import load_dataset
    from .rag.storage import atomic_write_text

    if not (args.data and args.target):
        raise CLIError("A study needs a table and a column to predict: mw study start DATA -t TARGET")
    say, given = _say(args), {**settings_from(args), "data": str(args.data)}
    how: dict[str, Any] = {"answers": _answers(args.answer), "careful": args.careful, "answered_by": args.answered_by}
    if _interactive(args) and not (args.answer or args.careful):
        how = {"ask": ask_in_terminal}
    df = load_dataset(args.data, memory_limit_bytes=0, distributed=False)
    say(f"{args.data}: {len(df):,} rows, {df.shape[1]} columns. Checking the data")
    labels_as_written(df, args.data, args.target, given)
    _init_ray(None, args.verbose)
    out = Path(args.out or Path("mw-models") / f"study-{args.target}-{time.strftime('%Y%m%d-%H%M%S')}")
    try:
        study = Study(df, StudySettings(target=args.target, **given), out, say=say, **how)
    except OpenQuestions as exc:
        if args.json:
            print(json.dumps({"status": "needs_answers", "questions": exc.questions}))
            return 0
        _print_questions(exc.questions)
        return 2
    view = study.view(args.share_examples)
    atomic_write_text(study.folder / "table.txt", view["table"])
    if args.json:
        print(json.dumps({"status": "ready", **view}, default=str))
        return 0
    for d in study.decisions:
        print(f"  {d['finding']}\n    -> {d['action']}" + ("  (my assumption)" if d["by"] == "assumed" else ""))
    print(f"\n{view['table']}\n\nLocked away for the final test: {view['locked']['rows']:,} rows.\n\n"
          f"Try ideas:  mw study try {out} --add \"rate = a / b\" --drop c\n"
          f"End it:     mw study finish {out}")
    return 0


def _reopen(args):
    from .agent import Study, StudySettings
    from .cli import CLIError, _init_ray
    from .data.io import load_dataset

    folder = Path(args.study)
    if not (folder / "study.json").exists():
        raise CLIError(f"{folder} holds no study. Begin one with: mw study start DATA -t TARGET")
    if (folder / "report.json").exists():
        raise CLIError(f"This study is finished: see {folder / 'report.md'}")
    given = json.loads((folder / "study.json").read_text(encoding="utf-8"))["settings"]
    df = load_dataset(given["data"], memory_limit_bytes=0, distributed=False)
    labels_as_written(df, given["data"], given["target"], given)
    _init_ray(None, args.verbose)
    return Study(df, StudySettings(**given), folder, say=_say(args), resume=True)


def _ideas(args) -> list[Any]:
    from .cli import CLIError, _split_list

    ideas: list[Any] = []
    if args.ideas:
        try:
            ideas = json.loads(Path(args.ideas).read_text(encoding="utf-8"))
        except ValueError as exc:
            raise CLIError(f"{args.ideas} is not JSON: {exc}") from exc
        if not isinstance(ideas, list):
            raise CLIError(f"{args.ideas} must hold a list of ideas")
    for text in args.add or []:
        name, equals, formula = text.partition("=")
        if not equals:
            raise CLIError(f"--add expects \"NAME = FORMULA\", got {text!r}")
        ideas.append({"do": "add_column", "name": name.strip(), "formula": formula.strip()})
    ideas += [{"do": "drop_columns", "columns": _split_list(text)} for text in args.drop or []]
    ideas += [{"do": "try_algorithm", "name": name} for name in _split_list(args.algorithm)]
    return ideas + ([{"do": "tune"}] if args.tune else [])


def cmd_try(args) -> int:
    from .agent.ideas import line
    from .cli import CLIError

    ideas = _ideas(args)
    if not ideas:
        raise CLIError("Which ideas? For example: --add \"rate = amount / income\" --drop column")
    study = _reopen(args)
    if len(ideas) > study.s.batch_size:
        raise CLIError(f"{len(ideas)} ideas at once. Try at most {study.s.batch_size}, and learn from the results")
    if why := study.over():
        raise CLIError(f"No more ideas: {why}. End the study with: mw study finish {args.study}")
    study.say(f"Measuring {len(ideas)} idea{'s' if len(ideas) > 1 else ''}")
    results = study.try_batch(ideas, source=args.source)
    view = study.view()
    if args.json:
        print(json.dumps({"study": view["study"], "results": view["tried"][-len(results):], "kept": view["kept"],
                          "left": view["left"]}, default=str))
        return 0
    for r in results:
        print(line(r))
    left = view["left"]
    print(f"\n{'No more ideas: ' + left['over'] if left['over'] else 'Batches left: ' + str(left['batches'])}. "
          f"End it with: mw study finish {args.study}")
    return 0


def cmd_finish(args) -> int:
    report = _reopen(args).finish()
    if args.json:
        print(json.dumps(report, default=str))
    else:
        print_report(report)
    return 0


def add_study_parser(sub) -> None:
    s = sub.add_parser("study", help="test your own ideas for a table under the rules of mw agent",
                       description="You bring the ideas. mw checks the data, locks a test away, keeps only ideas that "
                                   "clearly help, and compares the result with plain mw train.")
    steps = s.add_subparsers(dest="step", required=True)
    a = steps.add_parser("start", help="check the data and lock a test away")
    add_table_options(a)
    a.add_argument("--answer", action="append", metavar="QUESTION=yes|no|unknown",
                   help="answer a question of the data check (repeatable); the questions are printed with their names")
    a.add_argument("--careful", action="store_true",
                   help="take the careful choice for every question without an answer, and report it")
    a.add_argument("--answered-by", default="you", help=argparse.SUPPRESS)
    a.add_argument("--share-examples", action="store_true", help="show example values in the description of the table")
    a.set_defaults(func=cmd_start, yes=False)

    b = steps.add_parser("try", help="measure up to 8 ideas and keep those that clearly help")
    b.add_argument("study", help="folder of the study")
    b.add_argument("--add", action="append", metavar="NAME=FORMULA", help="a new column: \"rate = amount / income\"")
    b.add_argument("--drop", action="append", metavar="COLUMNS", help="leave these columns out, as one idea (repeatable)")
    b.add_argument("--algorithm", metavar="NAMES", help="algorithms to add to the final comparison")
    b.add_argument("--tune", action="store_true", help="tune the final models for longer")
    b.add_argument("--ideas", metavar="FILE", help="a JSON list of ideas (SPEC AG-4)")
    b.add_argument("--source", default="you", help=argparse.SUPPRESS)
    b.set_defaults(func=cmd_try)

    c = steps.add_parser("finish", help="open the locked test: your ideas against plain mw train")
    c.add_argument("study", help="folder of the study")
    c.set_defaults(func=cmd_finish)
    for p in (b, c):
        p.add_argument("--json", action="store_true", help="print the result as one JSON object")
        p.add_argument("--verbose", action="store_true")
