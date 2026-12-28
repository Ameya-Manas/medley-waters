"""A saved fine-tuned model: predict, evaluate again, describe (SPEC FT-2, FT-3)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from .data import Example, Shape, detect_shape, load_examples, read_table, row_messages
from .settings import MAX_LENGTH_CAP, FinetuneError, Settings, load_function, require_finetune

REPORT = "report.json"
PROMPT = "prompt"  # inside a run: the original model with a good prompt (FT-42)


class FineTunedModel:
    def __init__(self, folder: str | Path, report: dict[str, Any]) -> None:
        self.folder, self.report = Path(folder), report
        self.settings = Settings.from_dict(report["settings"])
        self._tuned = self._chat = self._original = None

    # ---- describing --------------------------------------------------------------------
    @property
    def merged_path(self) -> Optional[Path]:
        p = self.folder / "merged"
        return p if (p / "config.json").exists() else None

    @property
    def shape(self) -> Shape:
        d = self.report["data"]
        return Shape(d["shape"], d["columns"], d["answer_column"])

    def info(self) -> dict[str, Any]:
        r = self.report
        return {"kind": "finetune", "path": str(self.folder), "base_model": r["base_model"], "method": r["method"],
                "start": self.settings.start, "teacher": r.get("teacher"),
                "merged": None if self.merged_path is None else str(self.merged_path),
                "data": {k: v for k, v in r["data"].items() if k != "fingerprint"}, "examples": r.get("examples"),
                "hardware": r.get("hardware"),
                "training": {k: v for k, v in r.get("training", {}).items() if k != "validation_history"},
                "comparison": r.get("comparison"), "versions": r.get("versions")}

    # ---- loading -----------------------------------------------------------------------
    def _ready(self, device: Optional[str] = None):
        """The tuned model and its chat format, loaded once, on a GPU when there is one. It is
        the original model plus the adapter, exactly what was tested; the merged copy is for
        other programs, and used here only if the original cannot be loaded."""
        if self._tuned is None:
            require_finetune()
            from ..devices import device_policy, gpu_available_here
            from .chat import Chat
            from .hardware import load_model, load_tokenizer, pick_precision

            use_gpu = device_policy(device) != "cpu" and gpu_available_here()
            self._precision = pick_precision("cuda" if use_gpu else "cpu")
            self._chat = Chat(load_tokenizer(str(self.folder / "adapter")))
            try:
                original = load_model(self.report["base_model"], self._precision)
            except OSError:  # no internet and not in the cache, or a local model that was moved
                if not self.merged_path:
                    raise
                self._tuned = load_model(str(self.merged_path), self._precision)
            else:
                from peft import PeftModel

                self._tuned = PeftModel.from_pretrained(original, str(self.folder / "adapter"))
            self._tuned.eval()
        return self._tuned, self._chat, self._precision

    def count_tokens(self, text: str) -> int:
        return len(self._ready()[1].ids(text))

    def warm_up(self, device: Optional[str] = None) -> "FineTunedModel":
        """Load the weights now instead of at the first question."""
        self._ready(device)
        return self

    # ---- predicting --------------------------------------------------------------------
    def answer(self, conversations: list[list[dict[str, str]]], max_new_tokens: Optional[int] = None,
               batch_size: int = 8, device: Optional[str] = None,
               on_batch: Optional[Callable[[int], None]] = None) -> list[str]:
        """Answers for chats that end with a user message."""
        from .evaluate import generate_answers

        model, chat, precision = self._ready(device)
        new = max_new_tokens or self.report["generation"]["max_new_tokens"]
        return generate_answers(model, chat, conversations, new, precision.autocast, batch_size, on_batch)

    def predict(self, data: Any, *, max_new_tokens: Optional[int] = None, batch_size: int = 8,
                device: Optional[str] = None, on_batch: Optional[Callable[[int], None]] = None) -> pd.DataFrame:
        """Every input column, then the answer under the training file's answer column name."""
        df = read_table(data)
        shape = self.shape
        need = [v for k, v in shape.columns.items() if k in ("prompt", "messages")]
        absent = [c for c in need if c not in df.columns]
        if absent:
            raise FinetuneError(f"Column {absent[0]!r} (the question) is not in the data. "
                                f"Columns: {', '.join(map(str, df.columns))}")
        chats, where = [], []
        text = df if isinstance(data, pd.DataFrame) or "messages" in shape.columns else read_table(
            data, [v for k, v in shape.columns.items() if k != "answer" and v in df.columns])
        for i, row in enumerate(text.to_dict(orient="records")):
            msgs, _ = row_messages(row, shape, self.settings.system, with_answer=False)
            if msgs is not None:
                chats.append(msgs)
                where.append(i)
        answers: list[Optional[str]] = [None] * len(df)  # an empty question gets an empty answer
        for i, a in zip(where, self.answer(chats, max_new_tokens, batch_size, device, on_batch) if chats else []):
            answers[i] = a
        out = df.drop(columns=[shape.answer_col], errors="ignore")
        out[shape.answer_col] = answers
        return out

    # ---- comparing again ---------------------------------------------------------------
    def evaluate(self, data: Any, *, metric: Optional[str] = None, generate: Optional[int] = None,
                 device: Optional[str] = None, show: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
        """The same comparison on other examples (FT-20)."""
        from .evaluate import (DIRECT, EXAMPLES, ORIGINAL, START, TUNED, answer_losses, generate_answers, label,
                               score_answers, summarize, with_shots)
        from .recipe import Recipe
        from .hardware import free_memory, load_model
        from .rewards import Reward

        shape = self._shape_for(data)
        examples = load_examples(data, system=self.settings.system, shape=shape,
                                 need_answer=shape.kind != "prompt_only").examples
        answered = all(e.has_answer for e in examples)
        metric = metric or self.settings.metric
        custom = load_function(metric) if metric else None
        reward = Reward(self.settings.reward) if self.settings.reward else None
        n = min(len(examples), self.settings.generate if generate is None else generate)
        if not n and not answered:
            raise FinetuneError("Without answers in the data only written answers can be compared; use --generate 1 or more")
        shots = self.report.get("examples_in_prompt") or []  # runs from before 0.27
        recipe = Recipe.open(self.folder / PROMPT, self.report["prompt"]) if self.report.get("prompt") else None
        results: dict[str, dict[str, Any]] = {}

        def score(name: str, model, chat, precision, contexts: Optional[list[list[dict]]] = None) -> None:
            if show:
                show(f"Scoring the {label(name, self.report['method'])} on {len(examples)} examples")
            contexts = contexts or [e.context for e in examples]
            items = [chat.encode(c, e.answer) for c, e in zip(contexts, examples)] if answered else []
            answers = generate_answers(model, chat, contexts[:n], self.report["generation"]["max_new_tokens"],
                                       precision.autocast) if n else []
            results[name] = {"loss": answer_losses(model, items, chat.pad_id, precision.autocast) if items else None,
                             "answers": answers,
                             "scores": score_answers(answers, examples[:n], custom, reward) if n else {}}

        tuned, chat, precision = self._ready(device)
        score(TUNED, tuned, chat, precision)
        self._tuned = tuned = None  # one model in memory at a time
        free_memory()
        original = load_model(self.report["base_model"], precision).eval()
        score(ORIGINAL, original, chat, precision)
        if recipe:
            score(EXAMPLES, original, chat, precision, recipe.prompts(examples, self._fits(chat, original)))
        elif shots:
            score(EXAMPLES, original, chat, precision, [with_shots(e.context, shots) for e in examples])
        rival, adapter = (DIRECT, self.folder / "direct" / "adapter") if self.report["method"] == "distill" else (
            START, Path(self.settings.start or "") / "adapter" if self.settings.start else None)
        if adapter and adapter.exists():  # last: the adapter changes the original in memory
            from peft import PeftModel

            score(rival, PeftModel.from_pretrained(original, str(adapter)).eval(), chat, precision)
        ordered = {k: results[k] for k in (ORIGINAL, EXAMPLES, START, DIRECT, TUNED) if k in results}
        return {**summarize(ordered, examples, self.settings.seed), "method": self.report["method"]}

    def _fits(self, chat, model) -> Callable[[list[dict]], bool]:
        """Does a prompt leave room for the answer?"""
        from .hardware import model_limit

        longest = 2 * MAX_LENGTH_CAP
        room = min(longest, model_limit(model.config) or longest) - self.report["generation"]["max_new_tokens"]
        return lambda context: len(chat.prompt_ids(context)) <= room

    def _shape_for(self, data: Any) -> Shape:
        """The training columns when present, otherwise whatever the file's names say."""
        cols = [str(c) for c in read_table(data).columns]
        shape = self.shape
        if all(v in cols for k, v in shape.columns.items() if k not in ("system", "input")):
            return shape
        return detect_shape(cols)


class PromptedModel(FineTunedModel):
    """The original model, asked with an instruction and the most similar examples (FT-42).
    It lives in the folder `prompt` of a run and answers like a tuned model."""
    _recipe = None

    def info(self) -> dict[str, Any]:
        r = self.report
        return {"kind": "finetune", "path": str(self.folder), "base_model": r["base_model"], "method": "prompt",
                "data": {k: v for k, v in r["data"].items() if k != "fingerprint"}, "prompt": r["prompt"]}

    def _ready(self, device: Optional[str] = None):
        if self._tuned is None:
            require_finetune()
            from ..devices import device_policy, gpu_available_here
            from .chat import Chat
            from .hardware import load_model, load_tokenizer, pick_precision
            from .recipe import Recipe

            use_gpu = device_policy(device) != "cpu" and gpu_available_here()
            self._precision = pick_precision("cuda" if use_gpu else "cpu")
            self._chat = Chat(load_tokenizer(self.report["base_model"]))
            self._recipe = Recipe.open(self.folder, self.report["prompt"])
            self._tuned = load_model(self.report["base_model"], self._precision).eval()
        return self._tuned, self._chat, self._precision

    def answer(self, conversations: list[list[dict[str, str]]], *args: Any, **kwargs: Any) -> list[str]:
        model, chat, _ = self._ready(kwargs.get("device") or (args[2] if len(args) > 2 else None))
        asked = self._recipe.prompts([Example(c) for c in conversations], self._fits(chat, model))
        return super().answer(asked, *args, **kwargs)

    def evaluate(self, data: Any, **kwargs: Any) -> dict[str, Any]:
        raise FinetuneError("There is no tuned model here to compare with. Give the folder of the run, or answer the "
                            f"questions with: mw finetune predict {self.folder}")


def load(folder: str | Path) -> FineTunedModel:
    path = Path(folder)
    if path.name in ("merged", "adapter") and (path.parent / REPORT).exists():
        path = path.parent
    try:
        report = json.loads((path / REPORT).read_text(encoding="utf-8"))
    except FileNotFoundError:
        unfinished = (path / "run.json").exists()
        raise FinetuneError(f"{folder} is an unfinished run; continue it with: mw finetune train --resume {folder}"
                            if unfinished else f"No fine-tuned model at {folder}") from None
    if report.get("kind") != "finetune":
        raise FinetuneError(f"{folder} is not a fine-tuned language model (use mw info for other models)")
    return (PromptedModel if report["method"] == "prompt" else FineTunedModel)(path, report)
