"""``mw agent``: a language model proposes, plain code decides (SPEC AG)."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Optional


def _interactive(args) -> bool:
    return not (args.json or args.yes) and sys.stdin is not None and sys.stdin.isatty()


def _hear(prompt: str = "> ") -> str:
    try:
        return input(prompt)
    except EOFError:
        raise KeyboardInterrupt from None


def converse(c, given: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Ask until the plan is right. None: the person does not want to start."""
    from .agent.talk import NO, YES

    print("I have a few questions first. Press Enter if you do not know.\n")
    while True:
        while (question := c.question()) is not None:
            print(question)
            said = c.answer(_hear())
            print(f"{said}\n" if said else "")
        print("This is the plan:")
        print(c.plan())
        print("\nShall I start? (yes, no" + (", or tell me what to change)" if c.llm else ")"))
        reply = _hear().strip()
        low = reply.lower().rstrip(".!")
        if low in YES:
            return {**given, **c.settings()}
        if low in NO or c.llm is None:
            return None
        said = c.answer(reply)
        print(f"{said}\n" if said else "")


def ask_in_terminal(finding: dict) -> Optional[bool]:
    from .agent.talk import NO, YES

    print(f"\n{finding['message']}.\n{finding['question']}")
    while True:
        low = _hear("yes / no / Enter if you do not know > ").strip().lower().rstrip(".!")
        if not low:
            return None
        if low in YES or low in NO:
            return low in YES


def settings_from(args) -> dict[str, Any]:
    """The settings of a study from the command line."""
    from .cli import _column_types, _split_list

    return {
        "goal": args.goal or "", "task": args.task, "metric": args.metric, "drop": _split_list(args.drop),
        "keep": _split_list(args.keep), "group_col": args.group_col, "time_col": args.time_col,
        "id_columns": ([] if args.id_columns == "none" else _split_list(args.id_columns)) if args.id_columns else None,
        "column_types": _column_types(args) or None, "max_hours": args.max_hours, "max_batches": args.max_batches,
        "test_size": args.test_size, "neural": args.neural, "device": args.device, "seed": args.seed}


def labels_as_written(df, data, target: Optional[str], given: dict[str, Any]) -> None:
    """SPEC D-4: labels come back spelled as in the file."""
    from .core.targets import infer_task
    from .data.io import read_raw_text_columns

    raw = read_raw_text_columns(data, [target]) if target in df.columns else None
    if raw is None or len(raw) != len(df):
        return
    task = given.get("task") or "auto"
    if (infer_task(df[target].dropna()) if task == "auto" else task) == "classification":
        given["task"] = "classification"
        df[target] = raw[target].where(df[target].notna()).to_numpy()


TABLE_ONLY = {"target": None, "task": "auto", "metric": None, "max_hours": 1.0, "max_batches": 5, "drop": None,
              "keep": None, "group_col": None, "time_col": None, "id_columns": None, "text_columns": None,
              "categorical_columns": None, "column_type": None, "test_size": .2, "neural": None}


def enter(door) -> bool:
    """Hold the conversation at the front door. False: the person does not want to start."""
    from .agent.kinds import KINDS
    from .agent.door import kind_from_words
    from .agent.talk import NO, YES

    print(door.found())
    while True:
        while (question := door.question()) is not None:
            print(f"\n{question}")
            if said := door.answer(_hear()):
                print(said)
        if (why := door.problem()) is not None:
            print(f"\n{why}.")
            door.reconsider()
            continue
        if door.kind == "train":
            return True
        print(f"\nThis is the plan to {KINDS[door.kind]}:\n{door.plan()}")
        print(f"\nShall I start? (yes, no, or what to build instead: {', '.join(k for k in KINDS if k != door.kind)})")
        while (low := _hear().strip().lower().rstrip(".!")) not in YES | NO:
            if kind := kind_from_words(low):
                door.choose(kind)
                break
            print("Please answer yes, no, or " + " or ".join(k for k in KINDS if k != door.kind) + ".")
        else:
            return low in YES


def carry_out(door, talk: bool, as_json: bool) -> int:
    """Run the plain commands that the front door ended in."""
    import contextlib
    import io

    from .agent.door import in_words
    from .agent.talk import YES
    from .cli import main

    done = []
    for i, command in enumerate(door.commands()):
        if door.kind == "finetune" and i and talk:
            print("\nShall I train it now? (yes, no)")
            if _hear().strip().lower().rstrip(".!") not in YES:
                print(f"Nothing was trained. Later: {in_words(command)}")
                return 0
        if as_json:
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                code = main([*command, "--json"])
            done.append({"command": in_words(command), "result": json.loads(text.getvalue()) if code == 0 else None})
        else:
            print(f"\n> {in_words(command)}\n", flush=True)
            code = main(command)
        if code:
            return code
    if door.kind == "finetune" and door.answers.get("advice"):
        if code := follow_advice(door, talk, as_json, done):
            return code
    if as_json:
        print(json.dumps({"kind": door.kind, **door.look.describe(), "steps": done}, default=str))
    elif door.kind == "rag" and talk:
        print("\nTry it with a question whose answer you know. Press Enter to stop.")
        while question := _hear().strip():
            print()
            main(door.ask_command(question))
            print()
        print(f"More questions: {in_words(door.ask_command('your question'))}")
    return 0


def follow_advice(door, talk: bool, as_json: bool, done: list[dict[str, Any]]) -> int:
    """Go on with the way that the advice names, after an OK."""
    import contextlib
    import io

    from .agent.door import in_words
    from .agent.talk import YES
    from .cli import main

    advice = json.loads((Path(door.advice_folder) / "advice.json").read_text(encoding="utf-8"))
    command = advice["command"]
    if command is None:                                    # the advice has said what is left to do
        return 0
    if talk:
        print(f"\nShall I go on with {in_words(command)}? (yes, no)")
        if _hear().strip().lower().rstrip(".!") not in YES:
            return 0
    if not as_json:
        print(f"\n> {in_words(command)}\n", flush=True)
        return main(command)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = main([*command, "--json"])
    done.append({"command": in_words(command), "result": json.loads(text.getvalue()) if code == 0 else None})
    return code


def front_door(args, talk: bool, llm: Any, flags: Optional[list[list[str]]] = None):
    """Look at the data and settle what to build. None: the person does not want to start. ``flags``: options
    typed after ``mw agent KIND``."""
    from . import agent
    from .cli import CLIError

    typed = {} if flags is None else {"given": given_options(args), "flags": flags, "takes": options_of}
    door = agent.FrontDoor(agent.look(args.data), llm, kind=args.kind if args.kind != "auto" else None,
                           goal=args.goal or "", llm_name=args.llm, llm_url=args.llm_url, local_only=args.local_only,
                           out=args.out, device=args.device, seed=args.seed, **typed)
    if talk:
        if not enter(door):
            return None
    else:
        if not args.json:
            print(door.found(), flush=True)
        if door.kind is None:
            options = "; ".join(f"{g.kind}: {agent.KINDS[g.kind]}" + (f" ({g.why})" if g.why else "")
                                for g in door.look.options())
            raise CLIError(f"It is not plain what to build from this. Say it with one word: mw agent WORD {args.data}. {options}")
        if (why := door.problem()) is not None:
            raise CLIError(why)
        while door.kind != "train" and door.question() is not None:
            if door.current.default is None:
                option = f", or add --{door.current.key.replace('_', '-')}" if door.named and door.current.key.endswith("_col") else ""
                raise CLIError(f"{door.current.text} Nobody can answer here: run it in a terminal{option}, or use "
                               f"mw {door.kind} directly")
            door.answer("")
    if door.kind != "train" and flags is None:
        unused = [k for k, usual in TABLE_ONLY.items() if getattr(args, k) != usual]
        if unused and not args.json:
            print("Not used here, they are for predicting a column: " + ", ".join(f"--{k.replace('_', '-')}" for k in unused))
    return door


# ---- mw agent recommend | rag | finetune: the same options as the command that it ends in ----------------
ENDS_IN = {"recommend": ("study", "try more settings, and score the best on events that stay locked away"),
           "rag": ("study", "find the setup that finds the most in your documents, and make them searchable"),
           "finetune": ("advise", "find out whether fine-tuning is worth it, and go on with what is")}
OWN = {"help", "llm", "llm_url", "local_only", "device", "seed", "out", "json"}     # options that the agent reads itself


def one_word(argv: list[str]) -> list[str]:
    """``mw agent rag DOCS``: the two words name one command. A folder called rag is ./rag."""
    from .agent.kinds import KINDS

    i = next((i for i, a in enumerate(argv) if not a.startswith("-")), None)
    if i is not None and argv[i] == "agent" and i + 1 < len(argv) and argv[i + 1] in KINDS:
        return [*argv[:i], f"agent {argv[i + 1]}", *argv[i + 2:]]
    return argv


def given_options(args) -> dict[str, Any]:
    """What was typed; everything else is absent (see ``add_agent_kinds``)."""
    return {a.dest: getattr(args, a.dest) for a in args.actions if hasattr(args, a.dest)}


def given_flags(args) -> list[list[str]]:
    """The same as words of a command line, one list for each option."""
    out = []
    for a in args.actions:
        value, flag = getattr(args, a.dest, None), a.option_strings[-1]
        if hasattr(args, a.dest):
            out += [[flag]] if a.nargs == 0 else [[flag, str(v)] for v in (value if isinstance(value, list) else [value])]
    return out


def options_of(command: list[str]) -> set[str]:
    """The options that ``mw`` knows for this command."""
    from .cli import build_parser

    p = build_parser()
    for word in command[:2]:
        p = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction)).choices[word]
    return {s for a in p._actions for s in a.option_strings}


def where_is_it(args, talk: bool) -> str:
    """The data, if the command does not name it."""
    from .cli import CLIError

    hint = f"To use the {'folder' if Path(args.kind).is_dir() else 'file'} {args.kind}: mw agent ./{args.kind}" \
        if Path(args.kind).exists() else ""
    if not talk:
        word = "" if args.kind == "auto" else f"{args.kind} "
        raise CLIError(f"Which data? {hint or f'mw agent {word}DATA'}")
    print("Where is your data? Give a file or a folder: a table, a list of who bought what, documents, or "
          "questions with answers." + (f"\n({hint})" if hint else ""))
    return _hear().strip().strip("'\"")


def cmd_agent_kind(args) -> int:
    """``mw agent recommend | rag | finetune DATA``."""
    from . import agent
    from .cli import main

    talk = _interactive(args)
    args.data = args.data or where_is_it(args, talk)
    llm = agent.choose_llm(args.llm, url=args.llm_url, local_only=args.local_only, device=args.device)
    door = front_door(args, talk, llm, given_flags(args))
    if door is None:
        print("Nothing was started.")
        return 0
    if door.kind == "train":                               # changed their mind on the way
        same = [part for flag, value, usual in (
            ("--llm", args.llm, "auto"), ("--llm-url", args.llm_url, None), ("--device", args.device, "auto"),
            ("--seed", args.seed, 0), ("--goal", args.goal, None), ("-o", args.out, None)) if value != usual
            for part in (flag, str(value))]
        return main(["agent", "train", str(door.look.data), *same, *(["--local-only"] if args.local_only else [])])
    if not talk and not args.json:
        print(f"This is the plan:\n{door.plan()}", flush=True)
    return carry_out(door, talk, args.json)


def cmd_agent(args) -> int:
    from . import agent
    from .cli import CLIError
    from .data.io import load_dataset

    say = (lambda *_: None) if args.json else (lambda text="": print(text, flush=True))
    talk = _interactive(args)
    out = Path(args.resume or args.out) if args.resume or args.out else None
    given = settings_from(args)
    data, target = args.data, args.target
    if args.resume:
        state = out / "study.json"
        if not state.exists():
            raise CLIError(f"{out} holds no study to continue")
        given = json.loads(state.read_text(encoding="utf-8"))["settings"]
        target, data = given.pop("target"), data or given["data"]
    elif not data:
        data = args.data = where_is_it(args, talk)
    if target and args.kind not in ("auto", "train"):
        raise CLIError(f"--target is for predicting a column, not for --kind {args.kind}")

    llm = agent.choose_llm(args.llm, url=args.llm_url, local_only=args.local_only, device=args.device)
    suggested = None
    if not args.resume and not target:
        door = front_door(args, talk, llm)
        if door is None:
            print("Nothing was started.")
            return 0
        if door.kind != "train":
            return carry_out(door, talk, args.json)
        data, suggested = door.look.data, door.look.guess("train").settings.get("target")
        if args.kind == "auto" and door.look.sure:
            say(f"(For something else: mw agent recommend, rag or finetune {args.data})\n")
        target = None if talk else suggested
        if target:
            say(f"To predict: {target}, the column that the test file lacks")
    given["data"] = str(data)

    df = load_dataset(data, memory_limit_bytes=0, distributed=False)
    say(f"{data}: {len(df):,} rows, {df.shape[1]} columns")
    if llm is None and args.llm == "auto":
        say(f"No language model found, so a fixed plan of simple ideas is tried. {agent.models.HINT}.")
    ask = None
    if not args.resume and talk:
        chosen = {k: v for k, v in given.items() if k in ("goal", "metric", "drop", "keep", "group_col", "time_col")}
        if args.task != "auto":
            chosen["task"] = args.task
        if args.max_hours != 1.0:
            chosen["max_hours"] = args.max_hours
        share = args.share_examples or (llm is not None and not agent.is_online(llm))
        c = agent.Conversation(df, llm, target=target, share_examples=share, suggested=suggested, **chosen)
        planned = converse(c, given)
        if planned is None:
            print("Nothing was started.")
            return 0
        given, target, ask = planned, planned.pop("target"), c.ask
    elif not target:
        raise CLIError("--target is required when nobody can answer questions")

    labels_as_written(df, data, target, given)
    from .cli import _init_ray

    _init_ray(None, args.verbose)
    report = agent.run(df, target, llm=llm, out=out, ask=ask, say=say, share_examples=args.share_examples or None,
                       max_tokens=args.max_tokens, resume=bool(args.resume), **given)
    if args.json:
        print(json.dumps(report, default=str))
    else:
        print_report(report)
    return 0


def print_report(report: dict[str, Any]) -> None:
    from .agent.report import summary

    print()
    for text in summary(report):
        print(text)
    folder = Path(report["model_path"]).parent
    print(f"\nReport:  {folder / 'report.md'}")
    print(f"Model:   {folder / 'model'}   (mw predict {folder / 'model'} NEW_DATA -o predictions.csv)")
    print(f"By hand: {report['commands'][report['delivered']]}")


def add_table_options(a) -> None:
    """The table and the settings of a study, for ``mw agent`` and ``mw study start``."""
    from .cli import TASKS

    a.add_argument("data", nargs="?", help="file, folder or glob (csv, tsv, parquet, json, jsonl, xlsx)")
    a.add_argument("-t", "--target", help="column to predict")
    a.add_argument("--goal", help="what the prediction is for and when you need it, in your own words")
    a.add_argument("--task", choices=TASKS, default="auto")
    a.add_argument("--metric", help="as in mw train")
    a.add_argument("--max-hours", type=float, default=1.0,
                   help="time for ideas and tuning (default 1); the two final trainings take as long as mw train does")
    a.add_argument("--max-batches", type=int, default=5, help="batches of up to 8 ideas (default 5)")
    a.add_argument("--drop", help="comma-separated columns to leave out")
    a.add_argument("--keep", help="columns that you know in time, although the data check doubts it")
    a.add_argument("--group-col", metavar="COL", help="as in mw train")
    a.add_argument("--time-col", metavar="COL", help="as in mw train")
    a.add_argument("--id-columns", help="row-id columns (default: detected; 'none' to disable)")
    a.add_argument("--text-columns", help="force these columns to be treated as free text")
    a.add_argument("--categorical-columns", help="force these columns to be treated as categories")
    a.add_argument("--column-type", action="append", metavar="COL=TYPE", help="override a column type")
    a.add_argument("--test-size", type=float, default=.2, help="share of rows locked away for the final test")
    a.add_argument("--neural", choices=("auto", "on", "off"), default=None, help="as in mw train")
    a.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    a.add_argument("-o", "--out", help="study folder (default: in mw-models, named after the target and the time)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--verbose", action="store_true")
    a.add_argument("--json", action="store_true", help="print the result as one JSON object; asks nothing")


def add_agent_parser(sub) -> None:
    from .agent.kinds import KINDS

    a = sub.add_parser(
        "agent", help="point it at any data: it says what can be built, asks what you need, and builds it",
        epilog="If you know what to build: mw agent train, mw agent recommend, mw agent rag or mw agent finetune, then DATA.",
        description="Point it at a file or a folder. It recognises a table to predict from, a list of who had what, "
                    "documents, or questions with answers, asks if that is not plain, and runs the command that fits: "
                    "for the last three an ordinary mw recommend, mw rag or mw finetune, after your OK. "
                    "For a table it asks what you need, checks the data, locks a test away, tries the ideas "
                    "of a language model (experimental: they help on some tables, by about 1%), and says honestly "
                    "whether they beat plain mw train. In a terminal it holds "
                    "a conversation first; with --yes, --json or no terminal a table needs --target.")
    add_table_options(a)
    a.add_argument("--kind", choices=("auto", *KINDS), default="auto",
                   help="the same as mw agent KIND DATA: train = predict a column, recommend = items for people, rag = "
                        "answers from documents, finetune = teach a language model. auto (default): look at the data, "
                        "and ask if it is not plain")
    add_study_options(a)
    a.set_defaults(func=cmd_agent)

    t = sub.add_parser(
        "agent train", prog="mw agent train", help="mw train with help: check the data, try ideas, and compare on locked rows",
        description="For a table with a column to predict. Asks what you need, checks the data, locks a test away, tries the "
                    "ideas of a language model, and says honestly whether they beat plain mw train.")
    add_table_options(t)
    add_study_options(t)
    t.set_defaults(func=cmd_agent, kind="train")
    add_agent_kinds(sub)


def add_agent_kinds(sub) -> None:
    """``mw agent recommend | rag | finetune``: the options of the command that each ends in. They have no usual value
    here, so that only what was typed is passed on."""
    from .agent.models import PROVIDERS

    for kind, (word, does) in ENDS_IN.items():
        nested = next(a for a in sub.choices[kind]._actions if isinstance(a, argparse._SubParsersAction))
        a = sub.add_parser(
            f"agent {kind}", prog=f"mw agent {kind}", help=f"mw {kind} with help: {does}",
            description=f"Looks at your data, asks what only you can know, shows the plan, and after your OK runs mw {kind} {word}: "
                        f"{does}. Options that you give are not asked for. With --yes, --json or no terminal nothing is asked.")
        a.add_argument("data", nargs="?", help="file, folder or glob")
        actions = []
        for old in nested.choices[word]._actions:
            if old.option_strings and old.dest not in OWN:
                new = copy.copy(old)
                new.default, new.container = argparse.SUPPRESS, a
                actions.append(a._add_action(new))
        a.add_argument("--goal", help="what it is for, in your own words")
        a.add_argument("--llm", default="auto", metavar="PROVIDER[:MODEL]",
                       help=f"a language model: {', '.join(PROVIDERS)}, each with :MODEL if you like. It understands your own words "
                            "in the conversation" + {"rag": ", and writes test questions", "finetune": ", and is compared as the "
                            "stronger model"}.get(kind, "") + ". auto (default): what is there; none: without")
        a.add_argument("--llm-url", help="Ollama or OpenAI-compatible server (vLLM, LM Studio, ...)")
        a.add_argument("--local-only", action="store_true", help="never use an online model")
        a.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
        a.add_argument("--seed", type=int, default=0)
        a.add_argument("-o", "--out", help="folder for the result")
        a.add_argument("--json", action="store_true", help="print the result as one JSON object; asks nothing")
        a.add_argument("-y", "--yes", action="store_true", help="ask nothing: take the usual answers")
        a.set_defaults(func=cmd_agent_kind, kind=kind, actions=actions)


def add_study_options(a) -> None:
    from .agent.models import PROVIDERS

    a.add_argument("--llm", default="auto", metavar="PROVIDER[:MODEL]",
                   help=f"who has the ideas: {', '.join(PROVIDERS)}; e.g. ollama:qwen3.5:9b, hf:Qwen/Qwen3.5-4B, "
                        "anthropic, openai:MODEL. auto (default): Ollama if running, else Claude or OpenAI if their "
                        "key is set, else on a GPU a small local model, else none. none: a fixed plan")
    a.add_argument("--llm-url", help="Ollama or OpenAI-compatible server (vLLM, LM Studio, ...)")
    a.add_argument("--local-only", action="store_true", help="never use an online model")
    a.add_argument("--share-examples", action="store_true",
                   help="also send example values to an online model (default: names, types and summary numbers)")
    a.add_argument("--max-tokens", type=int, default=200_000, help="language model tokens for the whole study")
    a.add_argument("--resume", metavar="FOLDER", help="continue an interrupted study")
    a.add_argument("-y", "--yes", action="store_true", help="ask nothing: take the careful choice and report it")
