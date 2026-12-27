"""Is fine-tuning worth it for these examples? (SPEC FT-43 to FT-47)

Four ways to answer the same held-out questions: without a language model (the answer of the
most similar example, a plain classifier), the model with a good prompt, a stronger model
with the same prompt if one is given, and the model after a small trial training. Plain code
compares them and says what to do next. The test questions of `mw finetune train` stay
locked: nothing here looks at them.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .data import Example, _take
from .evaluate import generate_answers, paired_difference, primary_metric, score_answers, word_f1
from .progress import duration
from .recipe import Recipe, json_of, labels_of, question_of
from .model import PROMPT
from .settings import FinetuneError, Settings, flag, load_function
from .worker import CHECKPOINTS, Job, effective_batch, write_json

JUDGED, MIN_JUDGED, JUDGED_SHARE = 100, 30, .25   # questions that decide, and at most this part of the data
CHUNK = 8                                         # questions between two looks at the clock
TRIAL, MIN_TRIAL, TRIAL_VALID = 200, 50, 30       # examples for the trial training
HOURS = 1.0
PROMPT_SHARE = .4                                 # of the time, for the answers to prompts
STRONGER_QUESTIONS = 40
POOR, LITTLE = .5, .15                            # nothing works: below the first, and this little of the way from the most
                                                  # common answer to a perfect score
LONG_ANSWER, SHORT_ANSWER = 20, 3                                  # words; shared words say little about longer answers
REWRITING = .7                                    # answers that share so many words with their questions correct them
EXACT = .2                                        # when a way gets this part exactly right, exact match decides
RARE, KNOWN = .01, .2                             # words in at most this part of the answers; a model that has fewer invents
CLOSE = .03                                       # a cheaper way may be this much worse
WEIGHT = 10 ** .5                                 # of the features: larger means less regularisation
ANSWERS, ADVICE = "answers.jsonl", "advice.json"

COMMON, ECHO, NEAREST, CLASSIFIER = "common", "echo", "nearest", "classifier"
INSTRUCTION, PROMPTED, STRONGER, TRIED = "instruction", "prompt", "stronger", "trial"


# ---- what the examples look like ---------------------------------------------------------
def look(examples: list[Example]) -> dict[str, Any]:
    """Facts that need no model."""
    answers = [e.answer for e in examples]
    counts: dict[str, int] = {}
    asked: dict[str, set[str]] = {}
    for e in examples:
        counts[e.answer] = counts.get(e.answer, 0) + 1
        asked.setdefault(e.group(), set()).add(" ".join(e.answer.split()).casefold())
    labels, top = labels_of(answers), max(counts, key=counts.get)
    kind = "classes" if labels else "json" if json_of(answers) is not None else "text"
    return {"examples": len(examples), "kind": kind, "different_answers": len(counts), "labels": labels,
            "most_common": {"answer": top, "share": counts[top] / len(examples)},
            "answer_words": float(np.median([len(a.split()) for a in answers])),
            "question_words": float(np.median([len(question_of(e).split()) for e in examples])),
            "contradictions": sum(len(v) > 1 for v in asked.values()),
            "answer_in_question": float(np.mean([" ".join(e.answer.split()).casefold() in
                                                 " ".join(question_of(e).split()).casefold() for e in examples]))}


def hold_out(train: list[Example], valid: list[Example], seed: int) -> dict[str, list[Example]]:
    """Questions that decide, a few that tell the trial when to stop, and the examples to learn from."""
    groups: dict[str, list[Example]] = {}
    for e in [*valid, *train]:
        groups.setdefault(e.group(), []).append(e)
    rows = list(groups.values())
    random.Random(seed + 3).shuffle(rows)
    n = sum(map(len, rows))
    judge, rows = _take(rows, max(1, min(JUDGED, round(JUDGED_SHARE * n))))
    stop, rows = _take(rows, max(1, min(TRIAL_VALID, round(.1 * n))))
    return {"train": [e for g in rows for e in g], "valid": stop, "test": judge}


# ---- without a language model --------------------------------------------------------------
def plain_rivals(recipe: Recipe, train: list[Example], judge: list[Example]) -> dict[str, list[str]]:
    """What a few lines of ordinary code reach."""
    answers = [e.answer for e in train]
    common = max(dict.fromkeys(answers), key=answers.count)
    out = {COMMON: [common] * len(judge), ECHO: [question_of(e) for e in judge]}
    if recipe.k:
        out[NEAREST] = [near[0].answer for near in recipe.nearest(judge)]
    if labels_of(answers) and recipe.similar:
        out[CLASSIFIER] = _classify(recipe.similar, answers, train, judge)
    return out


def _classify(similar: Any, answers: list[str], train: list[Example], judge: list[Example]) -> list[str]:
    """Logistic regression on words and, where there is an embedding model, on meaning."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.linear_model import LogisticRegression

    def features(rows: list[Example]) -> Any:
        texts = [question_of(e) for e in rows]
        parts = [t.transform(texts) for t, _ in similar.by_words]
        if similar.encode is not None:
            parts.append(csr_matrix(2 * similar.encode(texts)))
        return (WEIGHT * hstack(parts)).tocsr()

    return [str(a) for a in LogisticRegression(max_iter=2000).fit(features(train), answers).predict(features(judge))]


# ---- with one: the job on the GPU or CPU ------------------------------------------------------
class Advise(Job):
    """The prompts, then a small trial training, within a time budget."""

    def run(self) -> dict[str, Any]:
        self.quiet()
        self.prepare()
        self.load_and_fit()
        self.report["full_training"] = self.full_training()
        if self.cfg["mode"] != "check":
            self.spent: dict[str, float] = {}
            self.report["answers"] = self.ask_prompts()
            self.report["trial"] = self.try_training()
            self.report.update({"judged": [e.index for e in self.judge], "seconds_per_answer": self.spent,
                                "generation": {"max_new_tokens": self.max_new}})
        return self.report

    @property
    def left(self) -> float:
        return self.s.max_hours * 3600 - (time.time() - self.started)

    def full_training(self) -> dict[str, Any]:
        """What `mw finetune train` would need for all examples on this machine."""
        n = self.cfg["all_examples"]
        batch = effective_batch(self.s.batch_size, n, self.team.size)
        updates = max(1, math.ceil(n / batch * self.s.epochs))
        each = self.fit.seconds_per_step / self.batch
        checks = min(self.checks_per_run, updates) * n / 8 / 3
        return {"examples": n, "updates": updates, "seconds": each * (updates * batch + checks)}

    # ---- prompts ----------------------------------------------------------------------------------
    def write_answers(self, name: str, contexts: list[list[dict]]) -> list[str]:
        t, batch = time.time(), 16 if self.device == "cuda" else 4
        self.model.eval()
        self.model.gradient_checkpointing_disable()
        mine = generate_answers(self.model, self.chat, self.team.share(contexts), self.max_new, self.precision.autocast, batch)
        answers = self.team.merge(mine)
        self.spent[name] = (time.time() - t) / max(1, len(contexts))
        return answers

    def ask_prompts(self) -> dict[str, list[str]]:
        """The good prompt decides how many questions there is time for; all others get the same ones."""
        test, out = self.held["test"], []
        self.progress.write("evaluate", f"Asking {self.s.model} with a good prompt")
        contexts, budget, t = self.good_prompts(test), PROMPT_SHARE * self.left, time.time()
        with self.model.disable_adapter():
            while len(out) < len(test):
                out += self.write_answers(PROMPTED, contexts[len(out):len(out) + CHUNK])
                each = (time.time() - t) / len(out)
                late = len(out) >= MIN_JUDGED and each * (1.6 * len(out) + CHUNK) > budget
                if any(self.team.gather(late)):
                    break
            self.spent[PROMPTED] = (time.time() - t) / len(out)
            self.judge = test[:len(out)]
            alone = self.write_answers(INSTRUCTION, self.good_prompts(self.judge, near=False))
        return {INSTRUCTION: alone, PROMPTED: out}

    # ---- the trial ---------------------------------------------------------------------------------
    def try_training(self) -> dict[str, Any]:
        from .hardware import Fit

        if not self.cfg["trial"]:
            return {"skipped": "you asked for no trial training"}
        each = self.fit.seconds_per_step / self.batch
        after = 1.3 * len(self.judge) * self.spent[INSTRUCTION] + 30
        have, left = len(self.train_items), self.left - after
        n = min(have, TRIAL, int(left / (each * (self.s.epochs + self.checks_per_run * min(.1, len(self.held["valid"]) / TRIAL)))))
        n = min(self.team.gather(n))
        if n < min(have, MIN_TRIAL):
            need = each * MIN_TRIAL * (self.s.epochs + 1) + after
            return {"skipped": f"even {MIN_TRIAL} examples would take about {need / 60:.0f} minutes on this machine, more than is "
                               "left of the time"}
        old = self.batch
        self.train_items = self.train_items[:n]
        self.set_batch()
        self.updates = max(1, math.ceil(n / self.batch * self.s.epochs))
        micro = next(b for b in range(min(self.fit.micro_batch, self.share), 0, -1) if self.share % b == 0)
        self.fit = Fit(micro, self.share // micro, self.fit.peak_gb, self.fit.seconds_per_step * self.batch / old)
        self.progress.write("train", f"Trial training on {n:,} of {self.cfg['all_examples']:,} examples")
        self.test_seconds = after / 1.3
        full = {k: self.report["training"][k] for k in ("planned_updates", "estimated_training_seconds")}
        self.train()
        done = self.report.pop("training")
        self.report["training"] = {**{k: done[k] for k in ("method", "lora_rank", "learning_rate", "batch_size")}, **full}
        self.report["answers"][TRIED] = self.write_answers(TRIED, [e.context for e in self.judge])
        return {"examples": n, **{k: done[k] for k in ("updates", "best_update", "stopped_because", "seconds")}}

    def reserve_seconds(self) -> float:
        return 1.3 * self.test_seconds


# ---- comparing ------------------------------------------------------------------------------------
def right_changes(question: str, answer: str, reference: str) -> float:
    """For answers that repeat most of the question, such as corrections: the overlap (F1) of the
    changes made with the changes wanted. Repeating everything scores 0 where a change was wanted."""
    import difflib
    import re

    def changes(text: str) -> set[tuple]:
        a, b = (re.findall(r"\w+|[^\w\s]", t) for t in (question, text))
        return {(i, j, tuple(b[k:n])) for op, i, j, k, n in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
                if op != "equal"}

    made, wanted = changes(answer), changes(reference)
    return 2 * len(made & wanted) / (len(made) + len(wanted)) if made or wanted else 1.0


def particulars(texts: list[str], judge: list[Example], train: list[Example]) -> dict[str, float]:
    """The names, numbers and rare words that the user's answers add to the question: how many there are in an
    answer, and which part of them these texts have. A model that only learned the style has hardly any."""
    import re

    def words(text: str) -> set[str]:
        return {w.casefold() for w in re.findall(r"\w[\w'%.,-]*\w|\w", text)}

    seen: dict[str, int] = {}
    for e in train:
        for w in words(e.answer):
            seen[w] = seen.get(w, 0) + 1
    often = {w for w, n in seen.items() if n > max(1, RARE * len(train))}
    wanted = [words(e.answer) - words(question_of(e)) - often for e in judge]
    total = sum(map(len, wanted))
    return {"in_an_answer": total / max(1, len(judge)),
            "right": sum(len(w & words(t)) for w, t in zip(wanted, texts)) / max(1, total)}


def score_all(answers: dict[str, list[str]], judge: list[Example], metric: Optional[str], seed: int
              ) -> dict[str, Any]:
    """Scores of all contestants, and how sure the differences are."""
    from .rewards import json_score

    custom = load_function(metric) if metric else None
    is_json = json_of([e.answer for e in judge]) is not None
    primary = "json" if is_json and not metric else primary_metric([e.answer for e in judge], bool(metric), True)
    echo = np.mean([word_f1(question_of(e), e.answer) for e in judge])
    if primary == "word_f1" and echo > REWRITING:
        primary = "right_changes"
    scores = {}
    for name, texts in answers.items():
        scores[name] = score_answers(texts, judge[:len(texts)], custom)
        if is_json:
            scores[name]["json"] = np.array([json_score(a, e.answer) for a, e in zip(texts, judge)])
        if primary == "right_changes":
            scores[name][primary] = np.array([right_changes(question_of(e), a, e.answer) for a, e in zip(texts, judge)])
    # Shared words and shared fields reach 0.9 for answers that are still wrong, such as an SQL query with
    # one wrong column. Where a way gets a fair part exactly right, that is what counts.
    if not metric and max(float(v["exact_match"].mean()) for k, v in scores.items() if k != STRONGER) >= EXACT:
        primary = "exact_match"
    groups = [e.group() for e in judge]

    def against(a: str, b: str) -> Optional[dict[str, Any]]:
        if a not in scores or b not in scores:
            return None
        n = min(len(scores[a][primary]), len(scores[b][primary]))
        return paired_difference(scores[a][primary][:n], scores[b][primary][:n], groups[:n], True, seed)

    return {"metric": primary, "questions": len(judge), "means": {k: float(v[primary].mean()) for k, v in scores.items()},
            "all": {k: {m: float(x.mean()) for m, x in v.items()} for k, v in scores.items()}, "against": against}


# ---- the verdict --------------------------------------------------------------------------------------
WAYS = {COMMON: "always the most common answer", NEAREST: "the answer of the most similar example",
        ECHO: "the question itself, unchanged", CLASSIFIER: "a plain classifier", INSTRUCTION: "{model} with an instruction",
        PROMPTED: "{model} with a good prompt (similar examples too)", TRIED: "{model} after a trial on {n} examples",
        STRONGER: "{stronger} with the same good prompt"}


def decide(scores: dict[str, Any], found: dict[str, Any], trial: dict[str, Any], full: dict[str, Any]
           ) -> dict[str, Any]:
    """Which way to take: the cheapest one that comes close to the best. `scores` is what `score_all` returned."""
    m, against = scores["means"], scores["against"]
    classes, asked = found["kind"] == "classes", max((PROMPTED, INSTRUCTION), key=m.get)
    plain = max((k for k in (CLASSIFIER, NEAREST) if k in m), key=m.get, default=None)
    ways = ([plain] if classes and plain else []) + [asked] + ([TRIED] if TRIED in m else [])
    top = max(m[w] for w in ways)
    way = next(w for w in ways if m[w] >= top - CLOSE)
    reasons, sure = [], all(against(w, way)["verdict"] == "better" for w in ways if w != way)
    more = trial.get("examples") and full["examples"] >= 2 * trial["examples"]
    hours = duration(full["seconds"])

    if scores["questions"] < MIN_JUDGED:
        reasons.append(f"Only {scores['questions']} questions could be held out, too few to be sure of anything. A few hundred "
                       "examples give a much clearer answer.")
    if m[ECHO] >= top - CLOSE and m[ECHO] > POOR:
        reasons.append("Repeating the question unchanged scores as well as the best way, so this score cannot tell good answers from "
                       "bad ones here. Read the answers, or give a score of your own (--metric FILE.py:FUNCTION).")
        sure = False
    # Two good answers of many words share only half of them, so the score cannot tell a good one from a bad one.
    vague = scores["metric"] == "word_f1" and found["answer_words"] >= LONG_ANSWER
    if vague:
        reasons.append("Your answers are long, and shared words say little about long answers: a good one can use other words, and a "
                       "wrong one the same style. Read some side by side before you decide, or give a score of your own (--metric "
                       "FILE.py:FUNCTION).")
        sure = False
    copied = not classes and m.get(NEAREST, 0) >= top - CLOSE
    best = max(top, m.get(NEAREST, 0))
    if best < POOR and best < m[COMMON] + LITTLE * (1 - m[COMMON]):
        reasons.append("If the answers stand in documents, let mw look them up instead: mw rag index DOCUMENTS. Small models "
                       "do not learn facts by heart well.")
        if m.get(STRONGER, 0) >= top + LITTLE:
            reasons.append(f"The stronger model reaches {m[STRONGER]:.2f}, so the task may simply be too hard for this small one.")
        elif STRONGER not in m:
            reasons.append("If they do not, the task may be too hard for this small model: compare with a bigger --model or a "
                           "stronger one (--llm).")
        if found["answer_words"] <= SHORT_ANSWER and not classes:
            reasons.append("If the answer has to be worked out, as in maths, write the steps in front of it in your examples: a bare "
                           "result teaches little.")
        reasons.append("Or the questions lack what is needed for the answer. Read some answers side by side.")
        return {"choice": "none", "advice": "Do not train: nothing here learned to answer these questions, neither the prompts nor "
                "the training." if TRIED in m else "Do not train yet: no prompt gets close to your answers.",
                "reasons": reasons, "sure": not vague}
    if copied:
        reasons.append(f"The answer of the most similar example, copied as it is, already scores {m[NEAREST]:.2f}. So your examples hold "
                       "the answers, and looking them up is safer than hoping that a model learns them by heart. With many "
                       "documents: mw rag index DOCUMENTS.")
        return {"choice": "prompt", "advice": "Your questions come back in other words: use the good prompt, which looks up similar "
                "examples, instead of training.", "reasons": reasons, "sure": sure and against(NEAREST, asked)["verdict"] != "worse"}
    if way in (CLASSIFIER, NEAREST):
        return {"choice": "classifier", "sure": sure, "reasons": reasons, "advice":
                f"Your answers are {found['different_answers']} classes, and a plain classifier does as well as the language "
                "model or better. Train one: it takes minutes and answers thousands of questions per second."}
    if way == TRIED:
        facts = trial.get("particulars", {"in_an_answer": 0, "right": 1})
        choice, text = "finetune", (f"Fine-tuning is {'' if sure else 'probably '}worth it: after a trial on {trial['examples']} examples the model "
                                      "does better than with a good prompt.")
        reasons.append(f"Training on all {full['examples']:,} examples takes up to about {hours} on this machine"
                       + (", and more examples usually help further." if more else "."))
        short_question = found["question_words"] < found["answer_words"]      # a long one, such as a text to sum up, brings the facts
        if vague and short_question and facts["in_an_answer"] >= 1 and facts["right"] < KNOWN:
            text = ("Fine-tune only if you want the style of your answers. The trial has copied it, but not the facts.")
            reasons.insert(0, f"Each of your answers has about {facts['in_an_answer']:.0f} names, numbers or rare words that are not in the "
                              f"question. The trial got {facts['right']:.0%} of them and made up others. If facts matter, let mw look them "
                              "up: mw rag index DOCUMENTS.")
    else:
        choice, text = "prompt", "A good prompt does as well as a trial training: you do not need fine-tuning now."
        if TRIED not in m:
            text = "Without a trial training only this much is known: the good prompt is the best of the simple ways."
        elif more and m[TRIED] >= top - CLOSE:
            reasons.append(f"They are close, and the trial saw only {trial['examples']} of your {full['examples']:,} examples. A full "
                           f"training (up to about {hours}) may get ahead, and a tuned model answers faster because its prompt is short.")
    return {"choice": choice, "advice": text, "reasons": reasons, "sure": sure}


# GB of GPU memory that tuning with LoRA needs, from https://unsloth.ai/docs/models/qwen3.5/fine-tune
SIZES = {"Qwen/Qwen3.5-0.8B": 3, "Qwen/Qwen3.5-2B": 5, "Qwen/Qwen3.5-4B": 10, "Qwen/Qwen3.5-9B": 22, "Qwen/Qwen3.5-27B": 56}
LONG = 2 * 3600                                    # seconds; a longer training without a GPU is worth moving


def hardware_note(model: str, gpu_gb: Optional[float], seconds: float) -> Optional[str]:
    """Which model and machine suit a full training. `gpu_gb` is the memory of one GPU, None without one."""
    if gpu_gb is None:
        return ("Without a GPU that is long. A free GPU at Kaggle takes minutes and can train a bigger, better model: "
                "examples/finetune_kaggle.ipynb.") if seconds > LONG else None
    fitting = [m for m, need in SIZES.items() if need <= gpu_gb]
    if model in SIZES and fitting and SIZES[fitting[-1]] > SIZES[model]:
        return (f"Your GPU ({gpu_gb:.0f} GB) also has room for {fitting[-1]} (about {SIZES[fitting[-1]]} GB). Bigger models are usually "
                f"better, and slower: add --model {fitting[-1]}.")
    return None


# ---- running it -----------------------------------------------------------------------------------------
def advise(data: Any, *, out: Optional[str | Path] = None, llm: Any = None, trial: bool = True,
           show: Optional[Callable[[dict], None]] = None, **options: Any) -> dict[str, Any]:
    """Compare the ways to answer questions like these, and say which one to take.

    `llm` is a stronger model with a `generate` method (`agent.models.choose_llm`), or None.
    `options` are fields of `Settings`; `max_hours` limits the whole comparison (default 1)."""
    from ..devices import local_gpus
    from .launch import _launch, _plan, save_prompt
    from .progress import Follow, Progress

    started = time.time()
    options.setdefault("max_hours", HOURS)
    folder, s, prepared = _plan(data, {**options, "method": "sft"}, out, kind="advice")
    if (folder / ADVICE).exists():
        raise FinetuneError(f"{folder} already holds an advice; choose another --out")
    folder.mkdir(parents=True, exist_ok=True)
    split = prepared["split"]
    found = look([*split["train"], *split["valid"]])
    parts = hold_out(split["train"], split["valid"], s.seed)
    with Follow(folder, show):
        progress = Progress(folder, started)
        progress.write("data", f"{prepared['data']['description']}. {prepared['data']['usable']:,} usable examples")
        progress.write("data", "Comparing on questions held out from training; the test questions of mw finetune train "
                               "stay locked")
        recipe = Recipe(parts["train"])
        recipe_plan = recipe.plan(parts["test"])
    job = _launch(folder, s, {**prepared, "split": parts, "recipe": recipe}, "train", show, step={
        "job": "advise", "trial": trial, "all_examples": len(split["train"]), "started": started, "recipe": recipe_plan,
        "note": f"Up to {s.max_hours:g} h for prompts and a trial training"})
    by_index = {e.index: e for e in parts["test"]}
    judge = [by_index[i] for i in job.pop("judged")]
    answers = {**plain_rivals(recipe, parts["train"], judge), **job.pop("answers")}
    if llm is not None:
        with Follow(folder, show):
            Progress(folder, started).write("evaluate", f"Asking {llm.name} with the same prompt")
        answers[STRONGER] = ask_stronger(llm, recipe, judge[:STRONGER_QUESTIONS], job["generation"]["max_new_tokens"])
    scores = score_all(answers, judge, s.metric, s.seed)
    if TRIED in answers:
        job["trial"]["particulars"] = particulars(answers[TRIED], judge, parts["train"])
    verdict = decide(scores, found, job["trial"], job["full_training"])
    result = {
        "kind": "finetune-advice", "folder": str(folder), "data": prepared["data"]["source"], "model": s.model,
        "stronger_model": getattr(llm, "name", None), "examples": found, "learned_from": len(parts["train"]),
        **verdict, "metric": scores["metric"], "questions": scores["questions"], "scores": scores["means"],
        "all_scores": scores["all"], **{k: job[k] for k in ("trial", "full_training", "hardware", "seconds_per_answer")},
        "prompt": str(folder / PROMPT), "answers_side_by_side": str(folder / ANSWERS),
        "hours": round((time.time() - started) / 3600, 2)}
    if verdict["choice"] == "finetune":
        gpus = local_gpus() if job["hardware"]["device"] == "gpu" else []
        note = hardware_note(s.model, min(g["memory_mb"] for g in gpus) / 1024 if gpus else None,
                             job["full_training"]["seconds"])
        result["reasons"] = [*result["reasons"], *([note] if note else [])]
    result["command"] = command(result, prepared, s, options, folder)
    save_prompt(folder / PROMPT, recipe, {"kind": "finetune", "base_model": s.model, "data": prepared["data"],
                                          "settings": s.to_dict(), "generation": job["generation"]})
    with open(folder / ANSWERS, "w", encoding="utf-8") as fh:
        for i, e in enumerate(judge):
            row = {"row": e.index, "question": e.context[-1]["content"], "reference": e.answer}
            fh.write(json.dumps({**row, **{k: v[i] for k, v in answers.items() if i < len(v)}}, ensure_ascii=False) + "\n")
    write_json(folder / ADVICE, result)
    shutil.rmtree(folder / CHECKPOINTS, ignore_errors=True)
    (folder / "fit.json").unlink(missing_ok=True)
    return result


def command(r: dict[str, Any], prepared: dict[str, Any], s: Settings, options: dict[str, Any], folder: Path
            ) -> Optional[list[str]]:
    """The `mw` command that goes on from here, without the leading `mw`; None when a person has to act first."""
    data, columns = r["data"], prepared["shape"].columns
    if data is None:
        return None
    if r["choice"] == "classifier" and "messages" not in columns:
        return ["train", data, "--target", prepared["shape"].answer_col]
    if r["choice"] == "finetune":
        flags = []
        for name in ("model", "prompt_col", "answer_col", "system", "eval_data", "metric", "max_length", "quantize", "gpus",
                     "device", "seed"):
            if options.get(name) not in (None, False):
                flags += [flag(name), str(options[name])]
        return ["finetune", "train", data, *flags]
    return None


def describe(r: dict[str, Any]) -> str:
    """The result for a person."""
    from ..agent.door import in_words

    x, better = r["examples"], sorted(r["scores"].items(), key=lambda kv: kv[1])
    names = {"model": r["model"], "n": r["trial"].get("examples"), "stronger": r["stronger_model"]}
    ways = [(WAYS[k].format(**names), v) for k, v in better]
    width = max(len(w) for w, _ in ways)
    metric = {"exact_match": "right answers", "word_f1": "word overlap", "json": "right JSON",
              "right_changes": "right changes to the question", "custom": "your metric"}[r["metric"]]
    lines = [f"Examples:  {x['examples']:,}, {x['different_answers']:,} different answers"
             + (f" (the most common one in {x['most_common']['share']:.0%})" if x["kind"] == "classes" else "")]
    if x["contradictions"]:
        lines.append(f"           {x['contradictions']:,} questions have more than one answer: nothing can get all of them right")
    lines += [f"Scores:    {metric}, on {r['questions']} questions that nothing here learned from"]
    lines += [f"           {w:<{width}}  {v:.2f}" for w, v in ways]
    if r["trial"].get("skipped"):
        lines.append(f"           No trial training: {r['trial']['skipped']}")
    if not r["sure"]:
        lines.append("           Some of these are closer together than chance allows to tell apart.")
    lines += [f"Advice:    {r['advice']}"] + [f"           {t}" for t in r["reasons"]]
    if r["command"]:
        lines.append(f"Next:      {in_words(r['command'])}")
    use = f"mw finetune predict {r['prompt']} new_questions.csv"
    if r["choice"] == "prompt":
        lines.append(f"Next:      {use}")
    elif r["choice"] != "none":
        lines.append(f"Without training you can also use the good prompt: {use}")
    lines.append(f"All answers side by side: {r['answers_side_by_side']}")
    return "\n".join(lines)


def ask_stronger(llm: Any, recipe: Recipe, judge: list[Example], max_new: int) -> list[str]:
    from concurrent.futures import ThreadPoolExecutor

    from ..agent.models import is_online

    def ask(context: list[dict]) -> str:
        system = context[0]["content"] if context[0]["role"] == "system" else ""
        turns = [m for m in context if m["role"] != "system"]
        return llm.generate(system, turns, max_tokens=max(64, 2 * max_new)).text.strip()

    prompts = recipe.prompts(judge, lambda c: sum(len(m["content"]) for m in c) <= 24_000)
    with ThreadPoolExecutor(4 if is_online(llm) else 1) as pool:
        return list(pool.map(ask, prompts))
