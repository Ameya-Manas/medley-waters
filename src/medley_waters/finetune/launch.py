"""Start a fine-tuning run as a Ray Train job (SPEC FT-5) and turn its folder into a model."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .data import FEW_EXAMPLES, Examples, load_examples, split_examples
from .model import PROMPT, REPORT, FineTunedModel, load
from .progress import Follow, Progress
from .settings import (DEFAULT_MODEL_CPU, DEFAULT_MODEL_GPU, FinetuneError, Settings, call_score, load_function,
                       require_finetune)

STATE = "run.json"  # what --resume needs
QUESTIONS = "questions.json"  # fingerprints of the questions used, for --start (FT-36)


def train(data: Any, *, out: Optional[str | Path] = None, show: Optional[Callable[[dict], None]] = None,
          **options: Any) -> FineTunedModel:
    """Fine-tune on `data` (a file or a DataFrame) and compare with the original model.

    `options` are the fields of `Settings`. `show` receives each progress event (FT-4).
    """
    folder, settings, prepared = _plan(data, options, out)
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / f).exists() for f in (STATE, REPORT)):
        raise FinetuneError(f"{folder} already holds a run; choose another --out, or continue it with --resume {folder}")
    state = {"settings": settings.to_dict(), "data": prepared["data"]}
    (folder / STATE).write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    if settings.method == "distill":
        from . import distill

        return distill.run(folder, settings, prepared, show)
    return _finish(folder, settings, prepared, _launch(folder, settings, prepared, "train", show))


def resume(run: str | Path, data: Any = None, *, show: Optional[Callable[[dict], None]] = None,
           max_hours: Optional[float] = None, gpus: Optional[int | str] = None) -> FineTunedModel:
    """Continue an interrupted run from its last checkpoint, with the same settings and data.
    Only the time budget and the number of GPUs may differ."""
    folder = Path(run).absolute()  # the job runs in another process, with its own working directory
    if (folder / REPORT).exists():
        raise FinetuneError(f"{folder} is already finished; see: mw finetune info {folder}")
    if not (folder / STATE).exists():
        raise FinetuneError(f"{folder} is not a fine-tuning run")
    state = json.loads((folder / STATE).read_text(encoding="utf-8"))
    settings = Settings.from_dict(state["settings"])
    settings.max_hours = max_hours  # the budget is per session
    if gpus is not None:
        settings.gpus = str(gpus)
    source = data if data is not None else state["data"]["source"]
    if source is None:
        raise FinetuneError("This run was started from a table in memory; pass the same data again to resume it")
    settings.validate()
    require_finetune()
    prepared = _prepare(source, settings)
    if prepared["data"]["fingerprint"] != state["data"]["fingerprint"]:
        raise FinetuneError("The data has changed since this run started, so it cannot be resumed; start a new run")
    if settings.method == "distill":
        from . import distill

        return distill.run(folder, settings, prepared, show, resuming=True)
    return _finish(folder, settings, prepared, _launch(folder, settings, prepared, "train", show, resuming=True))


def check(data: Any, *, show: Optional[Callable[[dict], None]] = None, **options: Any) -> dict[str, Any]:
    """Everything up to the first training step: what the data holds, what fits, how long it takes."""
    folder, settings, prepared = _plan(data, options, tempfile.mkdtemp(prefix="mw-finetune-check-"))
    try:
        if settings.method == "distill":
            from . import distill

            Path(folder).mkdir(parents=True, exist_ok=True)
            result = distill.check(folder, settings, prepared, show)
        else:
            result = _launch(folder, settings, prepared, "check", show)
        return {"model": settings.model, "data": prepared["data"], **result}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ---- before the job ----------------------------------------------------------------
def _device(settings: Settings) -> str:
    from ..devices import device_policy, gpu_available_here

    policy = "cpu" if settings.gpus == "0" else device_policy(settings.device)
    if policy == "cpu":
        return "cpu"
    if gpu_available_here():
        return "cuda"
    if policy == "gpu" or settings.gpus != "auto":
        raise FinetuneError("No GPU found (mw doctor shows what mw can see)")
    return "cpu"


def _visible_gpus() -> int:
    from ..devices import local_gpus

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return len(local_gpus()) if visible is None else len([v for v in visible.split(",") if v.strip()])


def _workers(settings: Settings, device: str) -> int:
    """One training process per GPU (FT-17), all on this machine."""
    if device == "cpu":
        return 1
    have = _visible_gpus()
    if settings.gpus == "auto":
        return have if sys.platform == "linux" else 1
    asked = int(settings.gpus)
    if asked > have:
        raise FinetuneError(f"--gpus {asked}: this machine has {have} GPU{'s' if have != 1 else ''}")
    if asked > 1 and sys.platform != "linux":
        raise FinetuneError(f"--gpus {asked}: training on several GPUs works on Linux only (WSL counts); use --gpus 1")
    return asked


def _plan(data: Any, options: dict[str, Any], out: Optional[str | Path], kind: Optional[str] = None
          ) -> tuple[Path, Settings, dict[str, Any]]:
    try:
        settings = Settings(**options)
    except TypeError as exc:
        raise FinetuneError(f"Unknown option: {str(exc).split('argument')[-1].strip()}") from exc
    settings.validate()
    require_finetune()
    device = _device(settings)  # a missing GPU should show before anything is written
    _workers(settings, device)
    if settings.start:
        _open_start(settings)
    if settings.teacher:
        from .distill import open_teacher

        open_teacher(settings)
    if settings.model is None:
        settings.model = DEFAULT_MODEL_GPU if device == "cuda" and settings.method != "distill" else DEFAULT_MODEL_CPU
    if settings.metric:
        settings.metric = _absolute_metric(settings.metric)
    if settings.reward:
        from .rewards import absolute

        settings.reward = absolute(settings.reward)
    if settings.eval_data:
        settings.eval_data = str(Path(settings.eval_data).absolute())
    if Path(settings.model).is_dir():
        settings.model = str(Path(settings.model).absolute())
    if settings.teacher == settings.model:
        raise FinetuneError(f"--teacher and --model are the same model, {settings.model}. The teacher should be bigger, or "
                            "tuned on your answers")
    prepared = _prepare(data, settings)
    first = prepared["split"]["test"][0]  # a mistake in the user's function should show now, not after training
    if settings.metric and first.has_answer:
        call_score(load_function(settings.metric), first.answer, first.row)
    if settings.reward:
        from .rewards import Reward

        Reward(settings.reward)(first.answer, first)
    if out is None:
        stem = "data" if prepared["data"]["source"] is None else Path(str(data).rstrip("/\\")).stem.split("*")[0]
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or "data"
        out = Path("mw-models") / f"{slug}-{kind or settings.method}-{time.strftime('%Y%m%d-%H%M%S')}"
    return Path(out).absolute(), settings, prepared


def _absolute_metric(spec: str) -> str:
    load_function(spec)
    path, _, name = spec.rpartition(":")
    return f"{Path(path).absolute()}:{name}"


def _open_start(s: Settings) -> None:
    """FT-36: the run to continue from decides the base model, the adapter's size and,
    unless another one is given, the system prompt."""
    run = load(s.start)
    if run.report["method"] == "prompt":
        raise FinetuneError(f"--start {run.folder} holds a prompt, not a tuned model; there is nothing to continue")
    s.start = str(run.folder.absolute())
    base = run.report["base_model"]
    if s.model not in (None, base):
        raise FinetuneError(f"--start {run.folder} was trained from {base}, so --model {s.model} cannot be used with it")
    rank = json.loads((run.folder / "adapter" / "adapter_config.json").read_text(encoding="utf-8"))["r"]
    if s.rank not in (None, rank):
        raise FinetuneError(f"--start {run.folder} has LoRA rank {rank}; leave out --rank")
    s.model, s.rank = base, rank
    s.system = s.system if s.system is not None else run.settings.system


def _questions_of(run: str) -> dict[str, Any]:
    path = Path(run) / QUESTIONS
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _prepare(data: Any, s: Settings) -> dict[str, Any]:
    from .rewards import needs_answers

    need_answer = s.method != "grpo" or needs_answers(s.reward)
    asked: Optional[list] = [] if s.method == "distill" else None  # questions for the teacher
    examples = load_examples(data, s.prompt_col, s.answer_col, s.system, need_answer=need_answer and asked is None,
                             unanswered=asked)
    test: Optional[Examples] = None
    if s.eval_data:
        test = load_examples(s.eval_data, s.prompt_col, s.answer_col, s.system, need_answer=need_answer)
    seen = _questions_of(s.start or s.teacher) if s.start or s.teacher else {}
    if asked is None:
        parts = {"split": split_examples(examples.examples, s.seed, test.examples if test else None, seen)}
    else:
        from . import distill

        everything = [*examples.examples, *asked]
        parts = distill.split(examples.examples, asked, s.seed, test.examples if test else None, seen)
        examples.examples = everything
    split = parts["split"]
    source = None if examples.source is None else os.path.abspath(examples.source)
    info = {"source": source, "rows": examples.rows, "usable": len(examples.examples),
            "dropped": examples.dropped, "shape": examples.shape.kind, "columns": examples.shape.columns,
            "answer_column": examples.shape.answer_col, "description": examples.shape.describe(),
            "few_examples": len(examples.examples) < FEW_EXAMPLES,
            "fingerprint": examples.fingerprint() + (test.fingerprint() if test else ""),
            "test_from": s.eval_data or "held out from the data",
            "split": {k: len(v) for k, v in split.items()}}
    if asked is not None:
        info["unanswered"] = len(asked)
    if test:
        held = {e.group() for e in test.examples}
        info["training_rows_also_in_eval_data"] = sum(e.group() in held for e in examples.examples)
    if s.start or (s.teacher and Path(s.teacher).is_dir() and (Path(s.teacher) / REPORT).exists()):
        known = {*seen.get("train", ()), *seen.get("valid", ())}
        info["test_questions_seen_by_start" if s.start else "test_questions_seen_by_teacher"] = sum(e.key() in known for e in split["test"]) if known else None
    return {"data": info, **parts, "shape": examples.shape, "seen": seen}


def _announce(progress: Progress, prepared: dict[str, Any], settings: Settings) -> None:
    """What was read, and what to be careful about."""
    info = prepared["data"]
    lost = sum(info["dropped"].values())
    note = f"; {lost:,} left out ({', '.join(f'{n:,} {w}' for w, n in info['dropped'].items())})" if lost else ""
    open_ = f", {info['unanswered']:,} of them without an answer" if info.get("unanswered") else ""
    progress.write("data", f"{info['description']}. {info['usable']:,} usable examples{open_}{note}")
    if info["few_examples"]:
        progress.write("data", f"Warning: fewer than {FEW_EXAMPLES} examples, so expect an uncertain result",
                       warning=True)
    who, option = ("start", "--start") if settings.start else ("teacher", "--teacher")
    known = info.get(f"test_questions_seen_by_{who}", 0)
    if known != 0:
        progress.write("data", "Warning: " + (
            f"{known:,} of the {info['split']['test']:,} test questions were already in the data of the model given "
            f"with {option}" if known else f"the run given with {option} does not say which questions it was trained on")
            + (", so the test may look better than it is" if settings.start else ", so the teacher's own score may look "
               "better than it is"), warning=True)


# ---- the job -----------------------------------------------------------------------
def _launch(folder: Path, settings: Settings, prepared: dict[str, Any], mode: str,
            show: Optional[Callable[[dict], None]], resuming: bool = False,
            step: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Run one job and return its report. `step` describes one of several jobs of a run (see
    distill.py): which class does the work, a line to announce it, and what it needs."""
    import ray
    from ray.train import FailureConfig, RunConfig, ScalingConfig
    from ray.train.torch import TorchTrainer

    from .worker import OUTCOME, run

    recipe = _recipe(folder, prepared) if mode == "train" and (step or {}).get("job") not in ("teach", "advise") else None
    if not ray.is_initialized():
        ray.init(include_dashboard=False, log_to_driver=False, ignore_reinit_error=True)
    device = _device(settings)
    workers = _workers(settings, device)
    (folder / OUTCOME).unlink(missing_ok=True)
    free = ray.cluster_resources().get("CPU", 1)
    # Ray's own processes need some of a CPU too. Each worker gets an equal part of the
    # rest, less than one when there are more GPUs than CPUs.
    part = (free - 1) / workers
    cpus = max(1, int(part)) if workers == 1 else int(part) if part >= 1 else max(0.01, round(part, 2))
    config = {"folder": str(folder), "settings": settings.to_dict(), "split": prepared["split"], "device": device,
              "mode": mode, "resume": resuming, "started": time.time(), "recipe": recipe,
              "threads": max(1, min(int(cpus), os.cpu_count() or 1)), **(step or {})}
    watched = config.get("progress") or folder
    storage = tempfile.mkdtemp(prefix="mw-ray-")
    with Follow(watched, show):
        progress = Progress(watched, config["started"])
        if config.get("note"):
            progress.write("step", config["note"])
        else:
            _announce(progress, prepared, settings)
        trainer = TorchTrainer(
            run, train_loop_config=config,
            scaling_config=ScalingConfig(num_workers=workers, use_gpu=device == "cuda",
                                         placement_strategy="STRICT_PACK",  # all on the machine with the run folder
                                         resources_per_worker={"CPU": cpus, **({"GPU": 1} if device == "cuda" else {})}),
            run_config=RunConfig(name="mw-finetune", storage_path=storage,
                                 failure_config=FailureConfig(max_failures=0)))
        try:
            trainer.fit()
        except Exception as exc:
            if not (folder / OUTCOME).exists():
                root = config.get("root")  # a run of several jobs can always go on: finished ones are kept
                hint = f" Resume with: mw finetune train --resume {root or folder}" if root or _has_checkpoint(folder) else ""
                raise RuntimeError(f"The training job failed: {_cause(exc)}.{hint}") from exc
        finally:
            shutil.rmtree(storage, ignore_errors=True)
    outcome = json.loads((folder / OUTCOME).read_text(encoding="utf-8"))
    (folder / OUTCOME).unlink(missing_ok=True)
    if not outcome.pop("ok"):
        raise FinetuneError(outcome["error"])
    return outcome


def _recipe(folder: Path, prepared: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The good prompt that the tuned model has to beat (FT-42). It belongs to the data, so the
    jobs of one run share it."""
    from .recipe import Recipe

    if "recipe" not in prepared:
        prepared["recipe"] = Recipe(prepared["split"]["train"])
    return prepared["recipe"].plan(prepared["split"]["test"])


def _has_checkpoint(folder: Path) -> bool:
    from .worker import CHECKPOINTS

    return any((folder / CHECKPOINTS).glob("checkpoint-*"))


def _cause(exc: BaseException) -> str:
    failures = getattr(exc, "worker_failures", None)
    if failures:
        exc = next(iter(failures.values()))
    if "out of memory issue" in str(exc) or "OutOfMemoryError" in type(exc).__name__:  # Ray stopped the process
        return ("this computer ran out of memory (RAM). Close other programs, or use a smaller model (--model) or "
                "shorter examples (--max-length 512)")
    lines = [ln for ln in str(exc).strip().splitlines() if ln.strip()]
    return (lines[-1].strip() if lines else type(exc).__name__).rstrip(".")


def save_prompt(folder: Path, recipe: Any, report: dict[str, Any]) -> dict[str, Any]:
    """The original model with the good prompt, as a model of its own (FT-42)."""
    from .worker import write_json

    info = recipe.save(folder)
    keep = {k: report[k] for k in ("kind", "base_model", "data", "settings", "generation", "examples", "hardware", "versions")
            if k in report}
    write_json(folder / REPORT, {**keep, "method": "prompt", "prompt": info})
    return info


def _finish(folder: Path, settings: Settings, prepared: dict[str, Any], result: dict[str, Any]) -> FineTunedModel:
    from importlib.metadata import version

    from .worker import BASELINE, CHECKPOINTS, write_json

    versions = {}
    for p in ("medley-waters", "ray", "torch", "transformers", "trl", "peft"):
        try:
            versions[p] = version(p)
        except Exception:
            versions[p] = None
    report = {"kind": "finetune", "base_model": settings.model, "method": settings.method, "data": prepared["data"],
              "settings": settings.to_dict(), **result, "versions": versions}
    write_json(folder / QUESTIONS, {part: sorted({e.key() for e in prepared["split"][part]} | set(
        prepared["seen"].get(part, ()))) for part in ("train", "valid")})
    if prepared.get("recipe") and prepared["recipe"].k:
        report["prompt"] = save_prompt(folder / PROMPT, prepared["recipe"], report)
    write_json(folder / REPORT, report)
    shutil.rmtree(folder / CHECKPOINTS, ignore_errors=True)
    for f in (STATE, BASELINE, "fit.json"):
        (folder / f).unlink(missing_ok=True)
    return load(folder)


