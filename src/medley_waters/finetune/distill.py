"""Distillation: a stronger model answers the questions you have not answered, and a small
model learns from your answers and from those (SPEC FT-37 .. FT-41).

Three jobs run one after the other, so only one model is in memory at a time:

1. `Direct` tunes the small model on your answers alone. It is the rival to beat.
2. `Teach` checks the teacher on held-out questions, then lets it write.
3. `Distilled` tunes the small model on both kinds of answers and compares.

A finished job leaves its result in the run folder, so a resumed run does not repeat it.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .data import MIN_EXAMPLES, Example, _take, split_examples
from .evaluate import (DIRECT, HIGHER, TEACHER, TUNED, answer_text, generate_ids, paired_difference, pick_shots,
                       primary_metric, score_answers, with_shots)
from .settings import MAX_LENGTH_CAP, FinetuneError, Settings, load_function
from .team import Team
from .worker import Job, longest_answer, with_arrays, write_json

ANSWERS = "teacher_answers.jsonl"
TAUGHT = "teacher.json"  # what the finished `Teach` job reported
DIRECT_FOLDER = "direct"
RESULTS = "results.json"  # scores of the `Direct` job, for the two that follow
NO_ANSWERS_LENGTH = 256
TRIED_QUESTIONS = 32  # answered by the teacher in `check`
AT_ONCE = 64  # answers per GPU between two saves
MAX_TAUGHT_VALID = 200
# With --max-hours: the part of it after which the first and the second job stop.
DIRECT_UNTIL, TEACHER_UNTIL = 0.3, 0.6


# ---- the data ----------------------------------------------------------------------
def split(answered: list[Example], asked: list[Example], seed: int, test: Optional[list[Example]],
          seen: dict[str, list[str]]) -> dict[str, Any]:
    """Who answers what (FT-37). With enough answers of your own, they alone are the test and
    can train a rival; otherwise the held-out questions get the teacher's answers as well."""
    if not asked:
        raise FinetuneError("Every row already has an answer, so there is nothing for a teacher to do. Leave out "
                            "--method distill, or add rows with an empty answer")
    direct = len(answered) >= MIN_EXAMPLES
    if direct:
        parts = split_examples(answered, seed, test, seen)
        held = {e.group() for part in ("valid", "test") for e in parts[part]}
        asked = [e for e in asked if e.group() not in held]
        if not asked:
            raise FinetuneError("Every question without an answer is also a test or validation question")
        random.Random(seed).shuffle(asked)  # when time runs out, what is missing should be a random part
    else:
        parts = split_examples(asked, seed, test, seen)
        held = {e.group() for part in ("valid", "test") for e in parts[part]}
        asked, parts["train"] = parts["train"], [e for e in answered if e.group() not in held]
    return {"split": parts, "asked": asked, "direct": direct, "truth": direct or test is not None}


def to_ask(prepared: dict[str, Any]) -> list[Example]:
    held = [e for part in ("valid", "test") for e in prepared["split"][part] if not e.has_answer]
    return held + prepared["asked"]


def read_answers(path: Path) -> dict[str, dict[str, Any]]:
    """Written answers by question. A line cut off by an interruption is skipped."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                out[row["id"]] = row
            except (ValueError, KeyError, TypeError):
                continue
    return out


def usable(row: Optional[dict[str, Any]]) -> bool:
    return bool(row) and not row.get("problem") and bool(str(row.get("answer") or "").strip())


def add_answers(prepared: dict[str, Any], written: dict[str, dict[str, Any]], seed: int) -> dict[str, Any]:
    """The split for the last job: every question that has an answer by now."""
    def filled(examples: list[Example]) -> list[Example]:
        out = []
        for e in examples:
            row = written.get(e.context_key())
            if e.has_answer:
                out.append(e)
            elif usable(row):
                out.append(e.answered(str(row["answer"]).strip()))
        return out

    parts, taught = {k: filled(v) for k, v in prepared["split"].items()}, filled(prepared["asked"])
    if not taught or not parts["valid"] or not parts["test"]:
        raise FinetuneError("The teacher wrote no usable answers (all empty or cut off). Look at teacher_answers.jsonl in "
                            "the run folder; a higher --max-new-tokens or another --teacher may help")
    if prepared["direct"]:  # your few validation answers alone would be a noisy signal to stop on
        by_group: dict[str, list[Example]] = {}
        for e in taught:
            by_group.setdefault(e.group(), []).append(e)
        more, rest = _take(list(by_group.values()), min(MAX_TAUGHT_VALID, len(taught) // 10))
        parts["valid"], taught = parts["valid"] + more, [e for g in rest for e in g]
    parts["train"] = parts["train"] + taught
    random.Random(seed + 2).shuffle(parts["train"])
    return parts


# ---- the three jobs ------------------------------------------------------------------
class Direct(Job):
    """An ordinary fine-tuning run that also answers the validation questions, which decide
    whether the teacher is any better (FT-39)."""
    tuned_label = "small model tuned directly on your answers"

    def after_training(self) -> None:
        self.on_valid = self.score(TUNED, part="valid")

    def reserve_seconds(self) -> float:
        return super().reserve_seconds() + 1.3 * self.test_seconds * len(self.held["valid"]) / len(self.held["test"])

    def finish(self, baseline: dict[str, Any], tuned: dict[str, Any]) -> None:
        results = self.contestants(baseline, tuned)
        results[DIRECT] = results.pop(TUNED)
        write_json(self.folder / RESULTS, {
            "results": results, "valid": self.on_valid,
            "held": {k: [e.index for e in v] for k, v in self.held.items()},
            "max_length": self.max_length, "max_new_tokens": self.max_new})
        super().finish(baseline, tuned)


class Teach:
    """The teacher answers held-out questions, then all that have no answer (FT-38, FT-39)."""

    def __init__(self, config: dict[str, Any]) -> None:
        from .progress import Progress

        self.cfg, self.s = config, Settings.from_dict(config["settings"])
        self.folder, self.device, self.started = Path(config["folder"]), config["device"], config["started"]
        self.team = Team.current()
        self.progress = Progress(config.get("progress") or self.folder, self.started, silent=not self.team.lead)
        self.teacher: dict[str, Any] = config["teacher"]
        self.batch = 16 if self.device == "cuda" else 4
        self.seconds, self.count = 0.0, 0  # spent on writing, by this process

    def run(self) -> dict[str, Any]:
        import os

        import torch
        import transformers

        transformers.logging.set_verbosity_error()
        transformers.utils.logging.disable_progress_bar()
        if self.device == "cpu":
            torch.set_num_threads(int(self.cfg.get("threads") or os.cpu_count() or 1))
        self.load()
        if self.cfg["mode"] == "check":
            tried = self.try_out()  # first, because it also times the teacher
            return {"teacher": {**self.describe(), "tried": tried}}
        held = self.answer_held()
        self.write()
        out = {**self.describe(), "held": held}
        if self.team.lead:
            write_json(self.folder / TAUGHT, out)
        return {"teacher": out}

    # ---- the model --------------------------------------------------------------------
    def load(self) -> None:
        import torch
        from transformers import AutoConfig

        from .chat import Chat
        from .hardware import Precision, load_tokenizer, model_limit, pick_precision

        base, adapter = self.teacher["model"], self.teacher.get("adapter")
        self.progress.write("load", f"Loading the teacher, {self.teacher['name']}")
        try:
            self.chat = Chat(load_tokenizer(adapter or base))
            limit = model_limit(AutoConfig.from_pretrained(base)) or 2 * MAX_LENGTH_CAP
        except (OSError, ValueError) as exc:
            raise FinetuneError(f"Could not load the teacher {base}: {str(exc).strip().splitlines()[0]}") from exc
        yours: list[Example] = self.cfg["yours"]
        self.max_new = self.cfg.get("max_new_tokens") or (
            longest_answer([len(self.chat.ids(e.answer)) + 1 for e in yours]) if len(yours) >= MIN_EXAMPLES
            else min(NO_ANSWERS_LENGTH, limit // 2))
        questions = [e.context for e in self.cfg["held"]["valid"] + self.cfg["held"]["test"] + self.cfg["asked"]]
        budget = min(2 * MAX_LENGTH_CAP, limit)
        self.room = budget - self.max_new  # for the question
        longest = max((c for c in questions if self.fits(c)), default=None, key=lambda c: len(self.chat.prompt_ids(c)))
        if longest is None:
            raise FinetuneError(f"Every question is longer than the {self.room:,} tokens that the teacher can read")
        self.shots = [] if adapter else pick_shots(yours, self.s.seed, lambda shots: self.fits(with_shots(longest, shots)))
        self.precision = Precision("fp32", "cuda") if self.teacher.get("precision") == "fp32" and self.device == "cuda" \
            else pick_precision(self.device)
        plans = {"auto": [False, True] if self.device == "cuda" else [False], "none": [False],
                 "4bit": [True]}[self.s.quantize]
        for self.four_bit in plans:
            if all(self.team.gather(self._loads(base, adapter, longest))):
                break
            if not self.four_bit and len(plans) > 1:
                self.progress.write("load", "Not enough GPU memory for the teacher at full size; trying 4-bit")
        else:
            total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1024**3
            raise FinetuneError(f"The teacher {base} does not fit in {total:.0f} GB of GPU memory. Use a smaller one")

    def fits(self, context: list[dict]) -> bool:
        return len(self.chat.prompt_ids(context)) <= self.room

    def _loads(self, base: str, adapter: Optional[str], longest: list[dict]) -> bool:
        """Load the model and answer the longest question once."""
        import torch

        from .hardware import free_memory, load_model

        self.model = None
        free_memory()
        try:
            model = load_model(base, self.precision, self.four_bit)
            if adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter)
            self.model = model.eval()
            self._ids([longest])
            return True
        except torch.OutOfMemoryError:
            return False

    def describe(self) -> dict[str, Any]:
        peak = None
        if self.device == "cuda":
            import torch

            peak = round(max(self.team.gather(torch.cuda.max_memory_reserved())) / 1024**3, 2)
        return {"name": self.teacher["name"], "model": self.teacher["model"], "tuned": bool(self.teacher.get("adapter")),
                "examples_in_prompt": len(self.shots) // 2, "max_new_tokens": self.max_new,
                "precision": self.precision.name, "quantized": "4bit" if self.four_bit else None,
                "peak_memory_gb": peak, "seconds_per_answer": self.seconds / max(1, self.count)}

    # ---- answering --------------------------------------------------------------------
    def _ids(self, contexts: list[list[dict]]) -> list[list[int]]:
        prompts = [self.chat.prompt_ids(with_shots(c, self.shots)) for c in contexts]
        ids, self.batch = generate_ids(self.model, self.chat, prompts, self.max_new, self.precision.autocast, self.batch)
        return ids

    def answer(self, examples: list[Example]) -> list[tuple[str, str]]:
        """(answer, what is wrong with it) for each question, on every process."""
        mine = self.team.share(examples)
        readable = [i for i, e in enumerate(mine) if self.fits(e.context)]
        out = [("", "question too long")] * len(mine)
        t = time.time()
        ids = self._ids([mine[i].context for i in readable]) if readable else []
        self.seconds, self.count = self.seconds + time.time() - t, self.count + len(readable)
        for i, row in zip(readable, ids):
            text = answer_text(self.chat, row)
            cut = not row or row[-1] not in self.chat.stop_ids
            out[i] = (text, "cut off" if cut else "" if text else "empty")
        return self.team.merge(out)

    def score(self, answers: list[str], examples: list[Example]) -> dict[str, np.ndarray]:
        return score_answers(answers, examples, load_function(self.s.metric) if self.s.metric else None)

    def try_out(self) -> dict[str, Any]:
        """`check`: a few answers, to time the teacher and to show what it writes."""
        known = [e for e in self.cfg["held"]["valid"] + self.cfg["held"]["test"] if e.has_answer]
        chosen = (known or self.cfg["asked"])[:TRIED_QUESTIONS]
        self.progress.write("evaluate", f"Trying the teacher on {len(chosen)} questions")
        answers = self.answer(chosen)
        texts = [a for a, _ in answers]
        out: dict[str, Any] = {"questions": len(chosen), "with_your_answers": bool(known), "answers": texts,
                               "unusable": sum(bool(p) for _, p in answers) / len(answers),
                               "example": {"question": chosen[0].context[-1]["content"], "teacher": texts[0],
                                           "yours": chosen[0].answer or None}}
        if known and self.team.lead:
            metric = primary_metric([e.answer for e in chosen], bool(self.s.metric), True)
            out.update({"metric": metric, "score": float(self.score(texts, chosen)[metric].mean())})
        return out

    def answer_held(self) -> dict[str, Any]:
        """Test and validation answers. The run stops here when the teacher is clearly no
        better than the small model tuned directly: its answers could only do harm."""
        rival = self.cfg.get("rival")
        valid = [e for e in self.cfg["held"]["valid"] if e.has_answer]
        test = [e for e in self.cfg["held"]["test"] if e.has_answer][:self.s.generate]
        if rival:
            valid = valid[:len(rival["answers"])]
        if not valid and not test:
            return {}
        self.progress.write("evaluate", f"Scoring the teacher on {len(valid) + len(test)} held-out questions")
        texts = [a for a, _ in self.answer(valid + test)]
        out = {"test": {str(e.index): a for e, a in zip(test, texts[len(valid):])}}
        if rival and self.team.lead:
            metric = primary_metric([e.answer for e in valid], bool(self.s.metric), True)
            mine, small = self.score(texts[:len(valid)], valid)[metric], np.array(rival["scores"][metric])
            ahead = paired_difference(small, mine, [e.group() for e in valid], HIGHER[metric], self.s.seed)
            out["ahead_in_validation"] = {"metric": metric, "teacher": float(mine.mean()), "small": float(small.mean()),
                                          **ahead}
            numbers = f"{mine.mean():.3f} against {small.mean():.3f} on {len(valid)} validation questions"
            if ahead["verdict"] == "worse":
                raise FinetuneError(
                    f"The teacher is worse than the small model tuned directly on your answers ({numbers}), so learning "
                    f"from it would likely do harm. The directly tuned model is ready to use: {self.folder / DIRECT_FOLDER}")
            warn = ahead["difference"] <= 0
            self.progress.write("evaluate", ("Warning: the teacher is not ahead of" if warn else "The teacher is ahead of")
                                + f" the small model tuned directly: {numbers}", **({"warning": True} if warn else {}))
        return out

    def write(self) -> None:
        """One line per question, saved as they come, so nothing is written twice."""
        from .progress import duration

        path = self.folder / ANSWERS
        done = read_answers(path)
        if self.team.lead:
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
        self.team.wait()
        left = [e for e in self.cfg["asked"] if e.context_key() not in done]
        total, limit = len(self.cfg["asked"]), self.s.max_hours
        if done:
            self.progress.write("teach", f"{len(done):,} of {total:,} answers are already there")
        size, t = AT_ONCE * self.team.size, time.time()
        for at in range(0, len(left), size):
            if limit and any(self.team.gather(time.time() - self.started > TEACHER_UNTIL * limit * 3600)):
                self.progress.write("teach", f"Warning: {len(left) - at:,} questions stay without an answer, because the time "
                                             f"budget of {limit:g} h also has to cover the training", warning=True)
                break
            part = left[at:at + size]
            answers = self.answer(part)
            if self.team.lead:
                with open(path, "a", encoding="utf-8") as fh:
                    for e, (text, problem) in zip(part, answers):
                        fh.write(json.dumps({"id": e.context_key(), "row": e.index, "question": e.context[-1]["content"],
                                             "answer": text, "problem": problem}, ensure_ascii=False) + "\n")
            n = at + len(part)
            wait = (time.time() - t) / n * (len(left) - n)
            tenth = n * 10 // len(left) > at * 10 // len(left)
            self.progress.write("teach", f"The teacher has written {len(done) + n:,} of {total:,} answers"
                                + (f", about {duration(wait)} left" if wait >= 1 else "") if tenth else "",
                                done=len(done) + n, of=total, seconds_left=round(wait, 1))


class Distilled(Job):
    """The small model learns from your answers and the teacher's. Its rivals were scored by
    `Direct`, on the same test."""
    tuned_label = "distilled model"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        path = self.folder / DIRECT_FOLDER / RESULTS
        self.before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def prepare(self) -> None:
        super().prepare()
        self.report["examples"]["train_from_teacher"] = sum(e.taught for e in self.shot_pool)
        if self.before:
            if [e.index for e in self.held["test"]] != self.before["held"]["test"]:
                raise RuntimeError("The test questions differ from those of the directly tuned model")
            self.max_new = self.before["max_new_tokens"]

    def baseline(self) -> dict[str, Any]:
        if not self.before:
            return super().baseline()
        return {k: with_arrays(v) for k, v in self.before["results"].items()}

    def contestants(self, baseline: dict[str, Any], tuned: dict[str, Any]) -> dict[str, Any]:
        out = super().contestants(baseline, tuned)
        written = (self.cfg["teacher"].get("held") or {}).get("test") or {}
        test = self.held["test"][:len(tuned["answers"])]
        if self.cfg["truth"] and all(str(e.index) in written for e in test):
            answers = [written[str(e.index)] for e in test]
            scores = score_answers(answers, test, load_function(self.s.metric) if self.s.metric else None)
            out[TEACHER] = {"loss": None, "answers": answers, "scores": scores,
                            "seconds_per_answer": self.cfg["teacher"]["seconds_per_answer"]}
        return out


JOBS = {"direct": Direct, "teach": Teach, "distill": Distilled}


# ---- running them ------------------------------------------------------------------
def open_teacher(s: Settings) -> None:
    """Make `s.teacher` a full path, and use the system prompt a tuned teacher knows (FT-38)."""
    from .model import REPORT, load

    path = Path(s.teacher)
    if path.suffix == ".jsonl":
        if not read_answers(path):
            raise FinetuneError(f"--teacher {s.teacher}: no answers written by mw there" if path.exists()
                                else f"--teacher: no file at {s.teacher}")
        s.teacher = str(path.absolute())
    elif (path / "config.json").exists() and not (path.parent / REPORT).exists():
        s.teacher = str(path.absolute())
    elif path.exists():
        run = load(path)
        if run.report["method"] == "prompt":
            raise FinetuneError(f"--teacher {run.folder} holds a prompt. Give the model itself: --teacher {run.report['base_model']}")
        s.teacher = str(run.folder.absolute())
        s.system = s.system if s.system is not None else run.settings.system


def _teacher(s: Settings) -> dict[str, Any]:
    from .model import REPORT, load

    path = Path(s.teacher)
    if not (path / REPORT).exists():
        return {"name": s.teacher, "model": s.teacher}
    run = load(path)
    return {"name": f"{run.report['base_model']} tuned in {run.folder}", "model": run.report["base_model"],
            "adapter": str(run.folder / "adapter"), "precision": (run.report.get("hardware") or {}).get("precision")}


def _from_file(s: Settings, prepared: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Answers of an earlier run, perhaps corrected by hand, instead of a model."""
    had = read_answers(Path(s.teacher))
    rows = [had[k] for k in dict.fromkeys(e.context_key() for e in to_ask(prepared)) if k in had]
    if not rows:
        raise FinetuneError(f"--teacher {s.teacher} answers none of these questions")
    (folder / ANSWERS).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    out = {"name": s.teacher, "model": None, "file": True}
    write_json(folder / TAUGHT, out)
    return out


def run(folder: Path, settings: Settings, prepared: dict[str, Any], show: Optional[Callable[[dict], None]],
        resuming: bool = False):
    from .launch import _announce, _finish, _launch
    from .model import REPORT
    from .progress import Follow, Progress

    started, data = time.time(), prepared["data"]
    steps = 3 if prepared["direct"] else 2
    with Follow(folder, show):
        progress = Progress(folder, started)
        _announce(progress, prepared, settings)
        if not prepared["direct"]:
            progress.write("data", f"Warning: fewer than {MIN_EXAMPLES} rows have an answer of yours, so " + (
                "there is no small model tuned directly to compare with" if prepared["truth"] else
                "the test can only show how often the small model agrees with the teacher, not whether either is right"),
                warning=True)

    def job(name: str, where: Path, s: Settings, p: dict[str, Any], text: str, resume: bool, **more: Any) -> dict[str, Any]:
        return _launch(where, s, p, "train", show, resume, {"job": name, "started": started, "progress": str(folder),
                                                            "root": str(folder), "note": text, **more})

    # 1. The small model, tuned on your answers alone.
    direct, before = folder / DIRECT_FOLDER, None
    if prepared["direct"]:
        if not (direct / REPORT).exists():
            direct.mkdir(exist_ok=True)
            alone = replace(settings, method="sft", teacher=None, adapter_only=True,
                            max_hours=settings.max_hours and DIRECT_UNTIL * settings.max_hours)
            result = job("direct", direct, alone, prepared,
                         f"Step 1 of 3: tuning the small model directly on your {data['split']['train']:,} training answers",
                         resuming)
            _finish(direct, alone, prepared, result)
        before = json.loads((direct / RESULTS).read_text(encoding="utf-8"))

    # 2. The teacher's answers.
    held = {k: prepared["split"][k] for k in ("valid", "test")}
    if before:
        held = {k: [e for e in v if e.index in set(before["held"][k])] for k, v in held.items()}
    if (folder / TAUGHT).exists():
        taught = json.loads((folder / TAUGHT).read_text(encoding="utf-8"))
    elif Path(settings.teacher).suffix == ".jsonl":
        taught = _from_file(settings, prepared, folder)
    else:
        ask = to_ask(prepared)
        taught = job("teach", folder, settings, prepared,
                     f"Step {steps - 1} of {steps}: the teacher answers {len(ask):,} questions", False,
                     teacher=_teacher(settings), asked=ask, held=held, yours=prepared["split"]["train"],
                     max_new_tokens=settings.max_new_tokens or (before or {}).get("max_new_tokens"),
                     rival=before and before["valid"])["teacher"]

    # 3. The small model, tuned on both.
    written = read_answers(folder / ANSWERS)
    prepared = {**prepared, "split": add_answers({**prepared, "split": {**prepared["split"], **held}}, written,
                                                 settings.seed)}
    prepared["data"] = {**data, "split": {k: len(v) for k, v in prepared["split"].items()}}
    problems: dict[str, int] = {}
    for row in written.values():
        if not usable(row):
            why = row.get("problem") or "empty"
            problems[why] = problems.get(why, 0) + 1
    good = len(written) - sum(problems.values())
    left = f" ({', '.join(f'{n:,} {w}' for w, n in problems.items())} left out)" if problems else ""
    result = job("distill", folder, settings, prepared,
                 f"Step {steps} of {steps}: tuning the small model on your answers and {good:,} of the teacher's{left}",
                 resuming, teacher=taught, truth=prepared["truth"],
                 max_length_at_least=(before or {}).get("max_length"))
    result["teacher"] = {**{k: v for k, v in taught.items() if k != "held"}, "written": good, "left_out": problems,
                         "never_asked": len(to_ask({**prepared, "split": held})) - len(written),
                         **({"ahead_in_validation": taught["held"]["ahead_in_validation"]}
                            if (taught.get("held") or {}).get("ahead_in_validation") else {})}
    _comment(result["comparison"], prepared, direct)
    model = _finish(folder, settings, prepared, result)
    for done in (folder / TAUGHT, direct / RESULTS):
        done.unlink(missing_ok=True)
    return model


def _comment(c: dict[str, Any], prepared: dict[str, Any], direct: Path) -> None:
    """What the reader has to know to judge the comparison (FT-40)."""
    c["method"], c["agreement_only"] = "distill", not prepared["truth"]
    if c["agreement_only"]:
        c["advice"] = ("The data has too few answers of yours for a test, so these scores only say how often the small model "
                       "agrees with the teacher, not whether either is right. Read test_answers.jsonl, or answer at least "
                       f"{MIN_EXAMPLES} of the rows yourself (better a few hundred).")
    elif prepared["direct"]:
        report = json.loads((direct / "report.json").read_text(encoding="utf-8"))
        if "time budget" in report["training"]["stopped_because"]:
            c["advice"] += (" Careful: the time budget cut the direct tuning short, which makes distillation look better "
                            "than it is. Repeat with a higher --max-hours.")


def check(folder: Path, settings: Settings, prepared: dict[str, Any], show: Optional[Callable[[dict], None]]
          ) -> dict[str, Any]:
    """What fits and how long each step takes. Trains nothing."""
    from .launch import _launch

    small = replace(settings, method="sft", teacher=None)
    parts, asked = prepared["split"], to_ask(prepared)
    written: dict[str, Any] = {}
    if Path(settings.teacher).suffix != ".jsonl":
        written = _launch(folder, settings, prepared, "check", show, False, {
            "job": "teach", "teacher": _teacher(settings), "asked": asked, "yours": parts["train"],
            "held": {k: parts[k] for k in ("valid", "test")}, "max_new_tokens": settings.max_new_tokens})["teacher"]
        answers = written["tried"].pop("answers")
        if not prepared["direct"]:  # its first answers show how long the texts to learn from are
            tried = [e.answered(a or "?") for e, a in zip(asked, answers)]
            parts = {"train": parts["train"] + tried, "valid": tried[:4], "test": tried[:4]}
    elif not prepared["direct"]:
        parts = add_answers(prepared, read_answers(Path(settings.teacher)), settings.seed)
    result = _launch(folder, small, {**prepared, "split": parts}, "check", show, False, {"note": "Now the small model"})
    t = result["training"]
    each = t["estimated_training_seconds"] / (t["planned_updates"] * t["batch_size"])
    total = len(prepared["split"]["train"]) + len(asked)
    size = max(1, result["hardware"]["processes"])
    result["estimate"] = {
        "tuned_directly": t["estimated_training_seconds"] if prepared["direct"] else None,
        "teacher_writes": written["seconds_per_answer"] * len(asked) / size if written else 0.0,
        "distilled": each * total * settings.epochs, "answers_to_write": len(asked)}
    result["examples"] = {**result["examples"], **({} if prepared["direct"] else {
        k: len(prepared["split"][k]) for k in ("train", "valid", "test")})}
    return {**result, "teacher": written or {"name": settings.teacher, "file": True}}
