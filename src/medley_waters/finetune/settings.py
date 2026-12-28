"""Settings of a fine-tuning run (SPEC FT-3, FT-4, FT-12, FT-19, FT-24, FT-32, FT-37).

`Settings` is the one place options are declared: the command line, the saved
`settings.json` and `describe_options()` (for an agent or a UI) all come from it.
"""
from __future__ import annotations

import importlib.util
import inspect
import math
import sys
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Optional

DEFAULT_MODEL_GPU = "Qwen/Qwen3.5-2B"
DEFAULT_MODEL_CPU = "Qwen/Qwen3.5-0.8B"
METHODS = ("sft", "dpo", "grpo", "distill")
BUILT = ("sft", "grpo", "distill")
# Where the methods differ. GRPO changes a model in small steps, so its learning rate is lower.
DEFAULTS: dict[str, dict[str, Any]] = {"sft": {"epochs": 3.0, "lr": 5e-4, "rank": 16},
                                       "grpo": {"lr": 5e-5, "rank": 16, "samples": 8},
                                       "distill": {"epochs": 3.0, "lr": 5e-4, "rank": 16}}
MAX_LENGTH_CAP = 2048
INSTALL = 'pip install "medley-waters[finetune]"'


class FinetuneError(ValueError):
    """A problem the user can fix; shown as one line."""


def require_finetune() -> None:
    """FT-19: a clear message instead of an import error."""
    if sys.version_info < (3, 11):
        raise FinetuneError("mw finetune needs Python 3.11 or newer (TRL and PEFT do); this is "
                            f"Python {sys.version_info[0]}.{sys.version_info[1]}")
    missing = [m for m in ("torch", "transformers", "trl", "peft", "datasets")
               if importlib.util.find_spec(m) is None]
    if missing:
        raise ImportError(f'mw finetune needs the "finetune" extra (missing: {", ".join(missing)}): {INSTALL}')


def _opt(default: Any, help: str, **meta: Any) -> Any:
    return field(default=default, metadata={"help": help, **meta})


@dataclass
class Settings:
    model: Optional[str] = _opt(None, f"Hugging Face text-generation model with a chat template (default "
                                      f"{DEFAULT_MODEL_GPU}; {DEFAULT_MODEL_CPU} without a GPU, and as the small model "
                                      "of distill)")
    method: str = _opt("sft", "sft learns from example answers; grpo tries several answers and learns from their "
                              "scores (experimental, needs --reward); distill lets a stronger model answer the "
                              "rows without an answer, and a small model learns from both (needs --teacher); "
                              "dpo is planned", choices=METHODS)
    teacher: Optional[str] = _opt(None, "distill: who answers the rows without an answer. The folder of a finished run "
                                        "(best), a Hugging Face model, or the teacher_answers.jsonl of an earlier run",
                                  only="distill")
    start: Optional[str] = _opt(None, "folder of a finished run to continue from, instead of the original model")
    reward: Optional[str] = _opt(None, "grpo: what makes an answer good. exact_match, word_overlap, json or your own "
                                       "FILE.py:FUNCTION, called as function(answer, row); several with commas, "
                                       "NAME=2 counts double", only="grpo")
    samples: Optional[int] = _opt(None, "grpo: answers written to each question (default 8)", minimum=2, only="grpo")
    prompt_col: Optional[str] = _opt(None, "question column (default: detected by name)")
    answer_col: Optional[str] = _opt(None, "answer column (default: detected by name)")
    system: Optional[str] = _opt(None, "system prompt used in training, evaluation and prediction "
                                       "(rows with their own system message keep it)")
    eval_data: Optional[str] = _opt(None, "file with your own held-out examples for the final test "
                                          "(default: 10%% of the data)")
    metric: Optional[str] = _opt(None, "your own score, FILE.py:FUNCTION. Called as function(answer, row) for "
                                       "each test answer; returns a number, higher is better")
    epochs: Optional[float] = _opt(None, "most passes over the data (default 3; with grpo also at most 300 updates); "
                                         "sft stops earlier when validation stops improving", minimum=0.01)
    lr: Optional[float] = _opt(None, "learning rate (default 5e-4; grpo 5e-5)", minimum=0.0)
    rank: Optional[int] = _opt(None, "LoRA rank: the size of the trained adapter (default 16; with --start that "
                                     "run's rank)", minimum=1)
    max_length: Optional[int] = _opt(None, "longest example in tokens; longer ones are left out, never cut "
                                           f"(default: fits 99%% of the data, up to {MAX_LENGTH_CAP:,})", minimum=16)
    max_new_tokens: Optional[int] = _opt(None, "longest answer to write, in tokens (default: from the answers in the "
                                               "data, at most 512; 256 without answers)", minimum=1)
    batch_size: Optional[int] = _opt(None, "examples per weight update (default 16; 8 or 4 on small data); with grpo "
                                           "questions per update (default 4)", minimum=1)
    quantize: str = _opt("auto", "auto: 4-bit only when the model does not fit otherwise",
                         choices=("auto", "none", "4bit"))
    gpus: str = _opt("auto", "GPUs to train on: auto uses all of this machine's GPUs (one on Windows), 0 the CPU. "
                             "Several GPUs split each batch; the batch size stays the same")
    device: Optional[str] = _opt(None, "default auto (env MW_DEVICE)", choices=("auto", "gpu", "cpu"))
    max_hours: Optional[float] = _opt(None, "time budget: training stops early enough to still evaluate "
                                            "and save", minimum=0.0)
    generate: int = _opt(200, "test examples for which each model writes an answer (0 = compare the loss "
                              "only)", minimum=0)
    adapter_only: bool = _opt(False, "save only the small LoRA adapter, not the merged model")
    seed: int = _opt(0, "random seed for the split, the examples in the prompt and training")

    def validate(self) -> "Settings":
        for f in fields(self):
            v = getattr(self, f.name)
            if v is None:
                continue
            choices, low = f.metadata.get("choices"), f.metadata.get("minimum")
            if choices and v not in choices:
                raise FinetuneError(f"{flag(f.name)} must be one of {', '.join(choices)}, got {v!r}")
            if low is not None and (v < low or (low == 0.0 and isinstance(low, float) and v <= 0)):
                raise FinetuneError(f"{flag(f.name)} must be {'above 0' if low == 0.0 else f'at least {low}'}, got {v}")
        self.gpus = str(self.gpus).strip().lower()
        if self.gpus != "auto" and not (self.gpus.isascii() and self.gpus.isdigit()):
            raise FinetuneError(f"--gpus must be auto or a number, got {self.gpus!r}")
        if self.method not in BUILT:
            raise FinetuneError(f"--method {self.method} is planned but not built yet; use one of {', '.join(BUILT)}")
        for f in fields(self):
            only = f.metadata.get("only")
            if only and only != self.method and getattr(self, f.name) is not None:
                raise FinetuneError(f"{flag(f.name)} works only with --method {only}")
        if self.method == "grpo":
            if not self.reward:
                raise FinetuneError("--method grpo needs --reward: exact_match, word_overlap, json, or your own "
                                    "FILE.py:FUNCTION")
            if self.generate == 0:
                raise FinetuneError("--method grpo compares written answers, so --generate must be at least 1")
            from .rewards import parse

            parse(self.reward)
        if self.method == "distill":
            if not self.teacher:
                raise FinetuneError("--method distill needs --teacher: the folder of a finished run, or a Hugging Face "
                                    "model")
            if self.start:
                raise FinetuneError("--start does not work with --method distill: the small model begins from the "
                                    "original model, once with your answers alone and once with the teacher's too")
            if self.generate == 0:
                raise FinetuneError("--method distill compares written answers, so --generate must be at least 1")
        for name, value in DEFAULTS[self.method].items():
            if getattr(self, name) is None and not (name == "rank" and self.start):
                setattr(self, name, value)
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Settings":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def _type(f) -> type:
    t = str(f.type)
    return bool if "bool" in t else int if "int" in t else float if "float" in t else str


def describe_options() -> list[dict[str, Any]]:
    """Every training option as JSON-ready data (FT-4)."""
    out = []
    for f in fields(Settings):
        m = dict(f.metadata)
        row = {"name": f.name, "flag": flag(f.name), "type": _type(f).__name__,
               "default": None if f.default is MISSING else f.default,
               "help": m.pop("help").replace("%%", "%")}
        if m.get("choices"):
            row["choices"] = list(m["choices"])
        if m.get("minimum") is not None:
            row["minimum"] = m["minimum"]
        by_method = {k: d[f.name] for k, d in DEFAULTS.items() if f.name in d}
        if by_method:
            row["default_by_method"] = by_method
        if m.get("only"):
            row["only_with_method"] = m["only"]
        out.append(row)
    return out


def add_arguments(parser, skip: tuple[str, ...] = ()) -> None:
    """The same options as command-line flags."""
    for f in fields(Settings):
        if f.name in skip:
            continue
        kw: dict[str, Any] = {"help": f.metadata["help"], "default": None, "dest": f.name}
        if _type(f) is bool:
            kw["action"] = "store_true"
        else:
            kw["type"] = _type(f)
            if f.metadata.get("choices"):
                kw["choices"] = f.metadata["choices"]
            else:
                kw["metavar"] = {"eval_data": "FILE", "metric": "FILE.py:FUNCTION", "model": "NAME",
                                 "start": "RUN", "teacher": "RUN|MODEL", "reward": "SCORE", "max_hours": "H", "gpus": "auto|N", "prompt_col": "COL", "answer_col": "COL",
                                 "system": "TEXT"}.get(f.name, "N")
        parser.add_argument(flag(f.name), **kw)


def load_function(spec: str, option: str = "--metric") -> Callable[[str, dict], float]:
    """Load FILE.py:FUNCTION. It runs the user's own code (FT-12, FT-24)."""
    path, sep, name = spec.rpartition(":")
    if not sep or not path.endswith(".py") or not name:
        raise FinetuneError(f"{option} takes FILE.py:FUNCTION, got {spec!r}")
    if not Path(path).is_file():
        raise FinetuneError(f"{option}: no file at {path}")
    module_spec = importlib.util.spec_from_file_location("mw_user_score", path)
    module = importlib.util.module_from_spec(module_spec)
    try:
        module_spec.loader.exec_module(module)
    except Exception as exc:
        raise FinetuneError(f"{option}: {path} failed to load: {type(exc).__name__}: {exc}") from exc
    fn = getattr(module, name, None)
    if not callable(fn):
        raise FinetuneError(f"{option}: {path} has no function {name!r}")
    if len(inspect.signature(fn).parameters) < 2:
        raise FinetuneError(f"{option}: {name} must take two arguments, (answer, row)")
    return fn


def call_score(fn: Callable, answer: str, row: dict, option: str = "--metric") -> float:
    try:
        value = float(fn(answer, dict(row)))
    except Exception as exc:
        raise FinetuneError(f"{option}: your function failed on an answer: {type(exc).__name__}: {exc}") from exc
    if not math.isfinite(value):
        raise FinetuneError(f"{option}: your function returned {'NaN' if value != value else value}")
    return value
