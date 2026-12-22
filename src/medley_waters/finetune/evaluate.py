"""Compare the original model, the original model with examples in its prompt, and the
fine-tuned model on held-out examples (SPEC FT-20 .. FT-24)."""
from __future__ import annotations

import inspect
import re
from collections import Counter
from typing import Any, Callable, Optional

import numpy as np

from .chat import IGNORE, Chat, Encoded
from .data import Example

ORIGINAL, EXAMPLES, TUNED = "original", "original_with_examples", "tuned"
LABELS = {ORIGINAL: "original model", EXAMPLES: "original + examples in prompt", TUNED: "fine-tuned"}
SHORT_ANSWER_WORDS = 5
SHOTS = 3
HIGHER = {"loss": False, "exact_match": True, "word_f1": True, "custom": True}


# ---- scores ------------------------------------------------------------------------
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def exact_match(answer: str, reference: str) -> float:
    return float(_norm(answer) == _norm(reference))


def word_f1(answer: str, reference: str) -> float:
    a, r = re.findall(r"\w+", answer.casefold()), re.findall(r"\w+", reference.casefold())
    if not a or not r:
        return float(_norm(answer) == _norm(reference))
    common = sum((Counter(a) & Counter(r)).values())
    return 2 * common / (len(a) + len(r))


def pick_shots(train: list[Example], seed: int, fits: Callable[[list[dict]], bool]) -> list[dict[str, str]]:
    """Up to three training examples as earlier turns of the chat, with different answers
    where possible, so a yes/no task shows both."""
    import random

    pool = [e for e in train if len([m for m in e.messages if m["role"] != "system"]) == 2]
    random.Random(seed).shuffle(pool)
    chosen: list[Example] = []
    for distinct in (True, False):
        for e in pool:
            if len(chosen) == SHOTS:
                break
            if e in chosen or (distinct and any(_norm(e.answer) == _norm(c.answer) for c in chosen)):
                continue
            turns = [m for c in chosen + [e] for m in c.messages if m["role"] != "system"]
            if fits(turns):
                chosen.append(e)
    return [m for c in chosen for m in c.messages if m["role"] != "system"]


def with_shots(context: list[dict], shots: list[dict]) -> list[dict]:
    head = 1 if context and context[0]["role"] == "system" else 0
    return context[:head] + shots + context[head:]


# ---- running the model -------------------------------------------------------------
def _batches(lengths: list[int], batch: int) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])  # longest first: fails early if at all
    return [order[i:i + batch] for i in range(0, len(order), batch)]


def _halve_on_oom(run: Callable[[int], Any], batch: int) -> Any:
    import gc

    import torch

    while True:
        try:
            return run(batch)
        except torch.OutOfMemoryError:
            if batch == 1:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        batch = max(1, batch // 2)


def answer_losses(model, items: list[Encoded], pad_id: int, autocast: Callable, batch: int = 8) -> np.ndarray:
    """Mean loss per answer token for each example."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    trims = "logits_to_keep" in inspect.signature(base.forward).parameters
    out = np.full(len(items), np.nan)

    def run(size: int) -> None:
        for idx in _batches([len(e) for e in items], size):
            width = max(len(items[i]) for i in idx)
            ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            labels = torch.full((len(idx), width), IGNORE, dtype=torch.long)
            for r, i in enumerate(idx):
                n = len(items[i])
                ids[r, :n], mask[r, :n] = torch.tensor(items[i].input_ids), 1
                labels[r, :n] = torch.tensor(items[i].labels)
            # Only answers need predictions; over a 250,000-word vocabulary that saves gigabytes.
            first = int((labels != IGNORE).any(0).nonzero()[0]) - 1
            extra = {"logits_to_keep": width - first} if trims else {}
            with torch.inference_mode(), autocast():
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False,
                               **extra).logits
            logits = logits[:, -(width - first):]
            for r, i in enumerate(idx):
                target = labels[r, first + 1:].to(device)
                keep = target != IGNORE
                out[i] = float(F.cross_entropy(logits[r, :-1][keep].float(), target[keep]))

    _halve_on_oom(run, batch)
    return out


def generate_answers(model, chat: Chat, contexts: list[list[dict]], max_new_tokens: int, autocast: Callable,
                     batch: int = 8, on_batch: Optional[Callable[[int], None]] = None) -> list[str]:
    """Greedy answers: the same question always gets the same answer."""
    import torch

    prompts = [chat.prompt_ids(c) for c in contexts]
    device = next(model.parameters()).device
    out: list[Optional[str]] = [None] * len(prompts)

    def run(size: int) -> None:
        for idx in _batches([len(p) for p in prompts], size):
            idx = [i for i in idx if out[i] is None]
            if not idx:
                continue
            width = max(len(prompts[i]) for i in idx)
            ids = torch.full((len(idx), width), chat.pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):  # left padding: every answer starts right after its question
                n = len(prompts[i])
                ids[r, width - n:], mask[r, width - n:] = torch.tensor(prompts[i]), 1
            with torch.inference_mode(), autocast():
                got = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), do_sample=False,
                                     temperature=None, top_p=None, top_k=None, max_new_tokens=max_new_tokens,
                                     eos_token_id=chat.stop_ids, pad_token_id=chat.pad_id, use_cache=True)
            for r, i in enumerate(idx):
                text = chat.tok.decode(got[r, width:], skip_special_tokens=True)
                out[i] = re.sub(r"^\s*<think>.*?</think>", "", text, flags=re.S).strip()
            if on_batch:
                on_batch(sum(o is not None for o in out))

    _halve_on_oom(run, batch)
    return [o or "" for o in out]


# ---- statistics --------------------------------------------------------------------
MIN_QUESTIONS = 10


def paired_difference(a: np.ndarray, b: np.ndarray, groups: list[str], higher: bool, seed: int = 0,
                      rounds: int = 4000) -> dict[str, Any]:
    """Mean of b - a with a 95% bootstrap interval (FT-22). Questions, not rows, are
    resampled, because answers to the same question are not independent."""
    diff = np.asarray(b, float) - np.asarray(a, float)
    codes = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    which = np.array([codes[g] for g in groups])
    sums = np.bincount(which, weights=diff, minlength=len(codes))
    counts = np.bincount(which, minlength=len(codes))
    pick = np.random.default_rng(seed).integers(0, len(codes), size=(rounds, len(codes)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    low, high = (float(x) for x in np.quantile(means, [0.025, 0.975]))
    # With a handful of questions a bootstrap interval is far too narrow to trust.
    enough = len(codes) >= MIN_QUESTIONS
    good, bad = (low > 0, high < 0) if higher else (high < 0, low > 0)
    verdict = "better" if good and enough else "worse" if bad and enough else "no clear difference"
    return {"difference": float(diff.mean()), "low": low, "high": high, "questions": len(codes),
            "verdict": verdict}


def primary_metric(references: list[str], custom: bool, generated: bool) -> str:
    if custom and generated:
        return "custom"
    if not generated:
        return "loss"
    words = float(np.median([len(r.split()) for r in references]))
    return "exact_match" if words <= SHORT_ANSWER_WORDS else "word_f1"


def score_answers(answers: list[str], examples: list[Example], custom: Optional[Callable]) -> dict[str, np.ndarray]:
    from .settings import call_score

    out = {"exact_match": np.array([exact_match(a, e.answer) for a, e in zip(answers, examples)]),
           "word_f1": np.array([word_f1(a, e.answer) for a, e in zip(answers, examples)])}
    if custom is not None:
        out["custom"] = np.array([call_score(custom, a, e.row) for a, e in zip(answers, examples)])
    return out


def summarize(results: dict[str, dict[str, Any]], examples: list[Example], custom: bool, seed: int = 0) -> dict[str, Any]:
    """`results[contestant] = {"loss": array over all test examples, "answers": [...],
    "scores": {metric: array over the first len(answers) examples}}`."""
    generated = len(results[TUNED].get("answers") or [])
    primary = primary_metric([e.answer for e in examples], custom, generated > 0)
    groups = [e.group() for e in examples]

    def values(name: str, metric: str) -> Optional[np.ndarray]:
        r = results.get(name)
        if r is None:
            return None
        return r["loss"] if metric == "loss" else (r.get("scores") or {}).get(metric)

    metrics = ["loss"] + (["exact_match", "word_f1"] + (["custom"] if custom else []) if generated else [])
    out: dict[str, Any] = {"primary_metric": primary, "test_examples": len(examples),
                           "generated_examples": generated, "scores": {}, "differences": {}}
    for name in results:
        out["scores"][name] = {m: float(np.mean(values(name, m))) for m in metrics if values(name, m) is not None}
    for rival in (ORIGINAL, EXAMPLES):
        if rival not in results:
            continue
        rows = {}
        for m in metrics:
            a, b = values(rival, m), values(TUNED, m)
            if a is not None and b is not None:
                rows[m] = paired_difference(a, b, groups[:len(b)], HIGHER[m], seed)
        out["differences"][rival] = rows
    out["verdict"] = {rival: rows[primary]["verdict"] for rival, rows in out["differences"].items()}
    out["advice"] = advice(out["verdict"])
    return out


def advice(verdict: dict[str, str]) -> str:
    base, shots = verdict.get(ORIGINAL), verdict.get(EXAMPLES)
    if base == "worse" or shots == "worse":
        better = "the original model" if base == "worse" else "the original model with a few examples in its prompt"
        return f"Fine-tuning made answers worse: use {better} instead."
    if base == "no clear difference":
        return ("No clear gain over the original model on this test. More or cleaner examples may help; "
                "a larger test set would also make small gains visible.")
    if shots == "no clear difference":
        return ("Better than the original model, but a few examples in the prompt do about as well: "
                "you may not need fine-tuning here.")
    return "Fine-tuning helped: it beats the original model" + (
        ", with and without examples in the prompt." if shots == "better" else ".")
