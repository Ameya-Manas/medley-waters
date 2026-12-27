"""`mw finetune ...`: fine-tune a small language model from the command line (SPEC FT, L-13)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional


METRICS = {"loss": "loss (lower is better)", "exact_match": "exact match", "word_f1": "word overlap",
           "custom": "your metric", "reward": "reward", "answer_words": "words per answer"}


def _kept(training: dict[str, Any]) -> str:
    return f"update {training['best_update']:,}" if training["best_update"] else "the model as it was before training"


def _options(args) -> dict[str, Any]:
    """Only the options the user gave; Settings holds the defaults."""
    from dataclasses import fields

    from .finetune.settings import Settings

    given = {f.name: getattr(args, f.name, None) for f in fields(Settings)}
    return {k: v for k, v in given.items() if v is not None and v is not False}


def _show(event: dict[str, Any]) -> None:
    from .finetune.progress import duration

    if event.get("message"):
        print(f"[{duration(event['seconds']):>8}] {event['message']}", flush=True)


def _json(data: Any) -> int:
    print(json.dumps(data, ensure_ascii=False, default=str))
    return 0


def print_comparison(c: dict[str, Any]) -> None:
    from .finetune.evaluate import LABELS, MIN_QUESTIONS, label

    name_of = {k: label(k, c.get("method")) for k in LABELS}
    model = name_of["tuned"].capitalize()
    metrics = list(next(iter(c["scores"].values())))
    print(f"\nHeld-out test: {c['test_examples']:,} examples"
          + (" with the teacher's answers" if c.get("agreement_only") else "")
          + (f", written answers for {c['generated_examples']:,}" if c["generated_examples"] else ""))
    width = max(len(v) for v in LABELS.values()) + 2
    cols = [METRICS[m] + (" *" if m == c["primary_metric"] else "") for m in metrics]
    print("  " + " " * width + "  ".join(f"{x:<16}" for x in cols))
    for name, row in c["scores"].items():
        cells = [f"{row[m]:.1f}" if m == "answer_words" and m in row else f"{row[m]:.4f}" if m in row else "-"
                 for m in metrics]
        print(f"  {name_of[name]:<{width}}" + "  ".join(f"{v:<{max(16, len(x))}}" for v, x in zip(cells, cols)))
    print("  * decides the verdict")
    for rival, rows in c["differences"].items():
        d = rows[c["primary_metric"]]
        if d["questions"] < MIN_QUESTIONS:
            print(f"{model} vs {LABELS[rival]}: too few test questions to tell ({d['questions']}; at least "
                  f"{MIN_QUESTIONS} are needed), difference {d['difference']:+.4f}")
            continue
        print(f"{model} vs {LABELS[rival]}: {d['verdict']} ({d['difference']:+.4f}, 95% interval "
              f"{d['low']:+.4f} to {d['high']:+.4f})")
    if "teacher" in c:
        _print_gap(c)
    if "seconds_per_answer" in c:
        s = c["seconds_per_answer"]
        print(f"Time per answer: {s['tuned']:.2g} s distilled, {s['teacher']:.2g} s teacher (many at once, on this machine)")
    print(c["advice"])


def _print_gap(c: dict[str, Any]) -> None:
    from .finetune.evaluate import LABELS

    t, before = c["teacher"], LABELS[c["teacher"]["ahead_of"]]
    if t["gap_closed"] is not None:
        print(f"The teacher is {t['ahead_by']['difference']:+.4f} against the small model {before}; "
              f"distillation closed {t['gap_closed']:.0%} of that gap")
    else:
        print(f"The teacher itself is not clearly better than the small model {before} on this test "
              f"({t['ahead_by']['difference']:+.4f})")


def cmd_check(args) -> int:
    from . import finetune
    from .finetune.progress import duration

    r = finetune.check(args.data, show=None if args.json else _show, **_options(args))
    if args.json:
        return _json(r)
    t, h, e, tok = r["training"], r["hardware"], r["examples"], r["tokens"]
    print(f"\nModel:     {r['model']} with LoRA" + (", 4-bit" if h["quantized"] else ""))
    print(f"Examples:  {e['train']:,} to train, {e['valid']:,} to pick the best checkpoint, {e['test']:,} to test")
    print(f"Length:    typically {tok['median_example']:,} tokens, limit {tok['max_length']:,}"
          + _too_long(tok))
    mem = f", {h['peak_memory_gb']:.1f} GB of memory at peak" if h["peak_memory_gb"] else ""
    print(f"Hardware:  {_gpu_name(h)}, {h['precision']}{mem}")
    if "teacher" in r:
        return _print_teacher(r, args)
    print(f"Training:  up to about {duration(t['estimated_training_seconds'])} for {t['planned_updates']:,} updates, "
          "plus the comparison with the original model")
    if t.get("tried_before"):
        return _print_tried(t, args)
    print("Nothing was trained. Next: mw finetune train " + str(args.data))
    return 0


def _short(text: str, n: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "..."


def _question(text: str) -> str:
    text = " ".join(text.split())  # its end differs from row to row; the start is often an instruction
    return text if len(text) <= 160 else "..." + text[-160:]


def _print_teacher(r: dict[str, Any], args) -> int:
    """What the teacher can do and how long all three steps take (SPEC FT-39)."""
    from .finetune.progress import duration

    t, e = r["teacher"], r["estimate"]
    if t.get("file"):
        print(f"Teacher:   answers from {t['name']}")
    else:
        how = ", 4-bit" if t["quantized"] else ""
        shots = f" with {t['examples_in_prompt']} of your examples in its prompt" if t["examples_in_prompt"] else ""
        print(f"Teacher:   {t['name']}{shots}{how}; about {duration(e['teacher_writes'])} to answer "
              f"{e['answers_to_write']:,} questions")
        tried = t["tried"]
        if tried["with_your_answers"]:
            print(f"           {METRICS[tried['metric']]} {tried['score']:.2f} on {tried['questions']} questions "
                  "that you answered")
        if tried["unusable"]:
            print(f"           {tried['unusable']:.0%} of its answers are empty or cut off")
        x = tried["example"]
        print(f"Example:   {_question(x['question'])}\n  teacher  {_short(x['teacher']) or '(empty)'}"
              + (f"\n  yours    {_short(x['yours'])}" if x["yours"] else ""))
    if e["tuned_directly"] is not None:
        print(f"Rival:     up to about {duration(e['tuned_directly'])} to tune the small model on your answers alone")
    print(f"Learning:  up to about {duration(e['distilled'])} to tune it on your answers and the teacher's")
    print(f"Nothing was trained. Next: mw finetune train {args.data} with the same options")
    return 0


def _print_tried(t: dict[str, Any], args) -> int:
    """What the reward said about real answers (SPEC FT-33)."""
    tried, x = t["tried_before"], t["tried_before"]["example"]
    print(f"Reward:    {t['reward']}: {tried['mean_reward']:.2f} on average over {tried['answers_per_question']} answers "
          f"to each of {tried['questions']} questions")
    print(f"           Different scores within {tried['questions_that_differ']:.0%} of the questions "
          "(GRPO learns from these differences)")
    if tried["cut_off"]:
        print(f"           {tried['cut_off']:.0%} of the answers were cut off at the length limit")

    print(f"Example:   {_question(x['question'])}")
    print(f"  best     {x['best']['reward']:.2f}  {_short(x['best']['answer'])}")
    print(f"  worst    {x['worst']['reward']:.2f}  {_short(x['worst']['answer'])}")
    if tried["verdict"] == "ok":
        print(f"Nothing was trained. Next: mw finetune train {args.data} with the same options")
    else:
        print(f"Training would not help: {tried['verdict']}")
    return 0


def _gpu_name(h: dict[str, Any]) -> str:
    return (f"{h['gpus']} x " if h["gpus"] > 1 else "") + (h["gpu"] or "CPU")


def _too_long(tok: dict[str, Any]) -> str:
    n = sum(tok["left_out_too_long"].values())
    return f" ({n:,} longer example(s) left out)" if n else ""


def cmd_advise(args) -> int:
    from . import finetune
    from .agent.models import choose_llm, is_online

    llm = choose_llm(args.llm, url=args.llm_url, local_only=args.local_only, device=args.device or "auto")
    show = None if args.json or args.quiet else _show
    if llm is not None and show:
        print(f"{llm.name} gets some of your examples to answer" + (
            ". It is an online service, so they leave this computer" if is_online(llm) else ", on your own machine"), flush=True)
    r = finetune.advise(args.data, out=args.out, llm=llm, trial=not args.no_trial, show=show, **_options(args))
    if args.json:
        return _json(r)
    print_advice(r)
    return 0


def print_advice(r: dict[str, Any]) -> None:
    from .finetune.advice import describe

    print("\n" + describe(r))


def cmd_train(args) -> int:
    from . import finetune
    from .finetune.progress import duration

    show = None if args.json or args.quiet else _show
    if args.resume:
        extra = sorted(set(_options(args)) - {"max_hours", "gpus"})
        if extra or args.out:
            raise ValueError("--resume keeps the settings of the run; only --max-hours and --gpus can be given with it")
        model = finetune.resume(args.resume, args.data, show=show, max_hours=args.max_hours, gpus=args.gpus)
    else:
        if not args.data:
            raise ValueError("Give the data file (or --resume RUN)")
        model = finetune.train(args.data, out=args.out, show=show, **_options(args))
    if args.json:
        return _json({**model.report, "model_path": str(model.folder)})
    r = model.report
    t = r["training"]
    if r["method"] == "distill":
        print(_taught(r))
    how = f"trained with GRPO on {r['examples']['train']:,} questions" if r["method"] == "grpo" else (
        f"fine-tuned on {r['examples']['train']:,} examples")
    print(f"\n{r['base_model']} {how} in {duration(t['seconds'])}; "
          f"stopped after {t['updates']:,} updates ({t['stopped_because']}), kept {_kept(t)}")
    if sum(r["tokens"]["left_out_too_long"].values()):
        print("Length limit" + _too_long(r["tokens"]) + f": {r['tokens']['max_length']:,} tokens")
    print_comparison(r["comparison"])
    print(f"\nSaved to {model.folder}")
    print("Next:")
    print(f"  mw finetune predict {model.folder} new_questions.csv -o answers.csv")
    if model.merged_path:
        print(f'  mw rag ask "..." --llm hf:{model.merged_path}')
    print(f"  {model.folder / 'test_answers.jsonl'}: the models' test answers side by side")
    if r["method"] == "distill":
        print(f"  {model.folder / 'teacher_answers.jsonl'}: what the teacher wrote; correct it and train again with "
              "--teacher and this file")
    return 0


def _taught(r: dict[str, Any]) -> str:
    t = r["teacher"]
    left = ", ".join(f"{n:,} {why}" for why, n in t["left_out"].items())
    if t["never_asked"]:
        left += (", " if left else "") + f"{t['never_asked']:,} questions without one"
    return f"\nTeacher: {t['name']}, {t['written']:,} usable answers" + (f" (left out: {left})" if left else "")


def cmd_predict(args) -> int:
    from . import finetune
    from .cli import _write

    model = finetune.load(args.model)

    def tick(done: int) -> None:
        print(f"\r{done:,} answered", end="", file=sys.stderr, flush=True)

    df = model.predict(args.data, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, device=args.device,
                       on_batch=tick if sys.stderr.isatty() else None)
    _write(df, args.out)
    if args.out != "-":
        if args.json:
            return _json({"path": args.out, "rows": len(df), "answer_column": model.shape.answer_col})
        print(f"\rWrote {len(df):,} answers to {args.out} (column '{model.shape.answer_col}')", file=sys.stderr)
    return 0


def cmd_eval(args) -> int:
    from . import finetune

    model = finetune.load(args.model)
    c = model.evaluate(args.data, metric=args.metric, generate=args.generate, device=args.device,
                       show=None if args.json else lambda m: print(m, flush=True))
    if args.json:
        return _json(c)
    print_comparison(c)
    return 0


def cmd_info(args) -> int:
    from . import finetune

    i = finetune.load(args.model).info()
    if args.json:
        return _json(i)
    if i["method"] == "prompt":
        p = i["prompt"]
        print(f"{i['base_model']}, not tuned: it is asked with a good prompt")
        print(f"instruction: {p['instruction']}")
        print(f"examples:    the {p['examples_per_question']} most similar ones before each question")
        print(f"data:        {i['data']['source'] or 'a table in memory'}; {i['data']['description']}")
        return 0
    t, h = i["training"], i["hardware"]
    print(f"{i['base_model']} fine-tuned with {i['method'].upper()} (LoRA rank {t['lora_rank']})")
    if i["start"]:
        print(f"started:   from {i['start']}")
    if i["teacher"]:
        print(f"teacher:   {i['teacher']['name']}, {i['teacher']['written']:,} usable answers")
    if t.get("reward"):
        print(f"reward:    {t['reward']}, {t['answers_per_question']} answers per question")
    print(f"data:      {i['data']['source'] or 'a table in memory'}; {i['data']['description']}")
    print(f"examples:  {i['examples']['train']:,} train, {i['examples']['valid']:,} validation, "
          f"{i['examples']['test']:,} test")
    print(f"training:  {t['updates']:,} updates, kept {_kept(t)}, stopped: {t['stopped_because']}")
    print(f"hardware:  {_gpu_name(h)}, {h['precision']}" + (", 4-bit" if h["quantized"] else ""))
    print(f"model:     {i['merged'] or 'adapter only (needs ' + i['base_model'] + ')'}")
    print_comparison(i["comparison"])
    return 0


def cmd_serve(args) -> int:
    import re
    import time
    from pathlib import Path

    import ray
    from ray import serve

    from . import finetune

    model = finetune.load(args.model)
    finetune.require_finetune()
    name = args.name or re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(args.model).resolve().name)
    serve.start(http_options={"host": args.host, "port": args.port})
    print(f"Loading {args.model}", flush=True)
    finetune.serve(model, name=name, num_replicas=args.replicas, device=args.device)
    url = f"http://localhost:{args.port}/{name}"
    print(f"Serving {args.model} at http://{args.host}:{args.port}/{name}")
    print(f"  GET  info:  curl {url}")
    print(f"  POST ask:   curl -X POST {url} -H 'Content-Type: application/json' "
          "-d '{\"question\": \"...\"}'")
    print("  (also {\"questions\": [...]}, {\"messages\": [...]} or {\"instances\": [{column: value}]})")
    print(f"  OpenAI-style clients: base URL {url}/v1, model {name}, any API key")
    print("Press Ctrl+C to stop.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        serve.shutdown()
        ray.shutdown()
    return 0


def cmd_options(args) -> int:
    from .finetune import describe_options

    rows = describe_options()
    if args.json:
        return _json(rows)
    for r in rows:
        print(f"  {r['flag']:<15} {r['help']}")
    return 0


def add_finetune_parser(sub) -> None:
    from .finetune.settings import add_arguments

    f = sub.add_parser("finetune", help="fine-tune a small language model on your own question-answer examples",
                       description="Adapt a small open language model to your examples with LoRA, then measure "
                                   "whether it beats the original model.")
    fs = f.add_subparsers(dest="finetune_command", required=True)

    c = fs.add_parser("check", help="read the data, test memory and estimate the time; trains nothing")
    c.add_argument("data", help="file, folder or glob with a question and an answer column, or chat messages")
    add_arguments(c)
    c.set_defaults(func=cmd_check)

    a = fs.add_parser("advise", help="is fine-tuning worth it for these examples, or does something simpler do?",
                      description="Answers held-out questions without a language model, with a good prompt, with a stronger "
                                  "model if you name one, and after a small trial training. Then says which way to "
                                  "take, and the command for it.")
    a.add_argument("data", help="file, folder or glob with a question and an answer column, or chat messages")
    add_arguments(a, skip=("method", "teacher", "start", "reward", "samples", "generate", "adapter_only", "max_hours"))
    a.add_argument("--max-hours", type=float, metavar="H", help="time for the whole comparison (default 1)")
    a.add_argument("--no-trial", action="store_true", help="only prompts and simple methods, no trial training")
    a.add_argument("--llm", default="none", metavar="PROVIDER[:MODEL]",
                   help="a stronger model to compare with, e.g. ollama:qwen3.5:9b, anthropic, openai:MODEL (default none). "
                        "It receives up to 40 of your questions with similar examples")
    a.add_argument("--llm-url", help="Ollama or OpenAI-compatible server (vLLM, LM Studio, ...)")
    a.add_argument("--local-only", action="store_true", help="never use an online model")
    a.add_argument("-o", "--out", help="folder for the result (default mw-models/<data>-advice-<time>)")
    a.add_argument("-q", "--quiet", action="store_true")
    a.set_defaults(func=cmd_advise)

    t = fs.add_parser("train", help="fine-tune and compare with the original model",
                      description="Only DATA is required (and --reward with --method grpo, --teacher with distill). Columns are recognised by name: prompt/completion, "
                                  "question/answer, instruction/input/output, or messages.")
    t.add_argument("data", nargs="?", help="file, folder or glob (csv, jsonl, parquet, xlsx...)")
    add_arguments(t)
    t.add_argument("--resume", metavar="RUN", help="continue an interrupted run from its last checkpoint")
    t.add_argument("-o", "--out", help="model folder (default mw-models/<data>-<method>-<time>)")
    t.add_argument("-q", "--quiet", action="store_true")
    t.set_defaults(func=cmd_train)

    p = fs.add_parser("predict", help="answer the questions in a file")
    p.add_argument("model", help="folder from mw finetune train")
    p.add_argument("data", help="file with the same question column (or messages)")
    p.add_argument("-o", "--out", default="answers.csv", help="output file (.csv, .parquet, .json, .jsonl) or '-'")
    p.add_argument("--max-new-tokens", type=int, help="longest answer in tokens (default: from the training answers)")
    p.add_argument("--batch-size", type=int, default=8)
    p.set_defaults(func=cmd_predict)

    e = fs.add_parser("eval", help="repeat the comparison with the original model on other examples")
    e.add_argument("model")
    e.add_argument("data", help="file with questions and answers")
    e.add_argument("--metric", metavar="FILE.py:FUNCTION", help="your own score: function(answer, row)")
    e.add_argument("--generate", type=int, metavar="N", help="examples to write answers for (default 200)")
    e.set_defaults(func=cmd_eval)

    i = fs.add_parser("info", help="describe a fine-tuned model")
    i.add_argument("model")
    i.set_defaults(func=cmd_info)

    s = fs.add_parser("serve", help="answer questions over HTTP with Ray Serve")
    s.add_argument("model", help="folder from mw finetune train")
    s.add_argument("--name", help="route name (default: the folder name)")
    s.add_argument("--host", default="127.0.0.1", help="default: this machine only")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--replicas", type=int, default=1, help="copies of the model, one per GPU")
    s.set_defaults(func=cmd_serve)

    o = fs.add_parser("options", help="list the training options (--json for a UI or an agent)")
    o.set_defaults(func=cmd_options)

    for sp in (p, e, s):
        sp.add_argument("--device", choices=("auto", "gpu", "cpu"), help="default auto (env MW_DEVICE)")
    for sp in (c, a, t, s):
        sp.add_argument("-v", "--verbose", action="store_true", help="show Ray logs")
    for sp in (c, a, t, p, e, i, o):
        sp.add_argument("--json", action="store_true", help="print one JSON object")
