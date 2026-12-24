"""Scores that GRPO learns from (SPEC FT-32, FT-33).

`--reward` names one or more of them, separated by commas: `json`, `exact_match`,
`word_overlap`, or your own `FILE.py:FUNCTION`. `NAME=2` counts double. The reward of an
answer is their weighted average.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

from .data import Example
from .evaluate import exact_match, word_f1
from .settings import FinetuneError, call_score, load_function

OPTION = "--reward"


# ---- valid JSON with the right content ----------------------------------------------
def _parse(text: str) -> Any:
    """The object or list in `text`, or None. Text around the JSON makes it invalid."""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, (dict, list)) else None


def _leaves(value: Any, path: str = "") -> list[tuple[str, str]]:
    """[(field, value)]; the order of a list does not matter."""
    if isinstance(value, dict) and value:
        return [x for k, v in value.items() for x in _leaves(v, f"{path}.{k}")]
    if isinstance(value, list) and value:
        return [x for v in value for x in _leaves(v, f"{path}[]")]
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = value if isinstance(value, str) else json.dumps(value)
    return [(path, " ".join(text.split()).casefold())]


def _overlap(a: list, b: list) -> float:
    return 2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))


def json_score(answer: str, reference: str) -> float:
    """0 when the answer is not JSON. Otherwise the average of three parts: 1 for being JSON,
    the share of right fields, and the share of right values. Without a JSON reference,
    any object or list scores 1."""
    got, want = _parse(answer.strip()), _parse(reference.strip())
    if got is None:
        return 0.0
    if want is None:
        return 1.0
    a, b = _leaves(got), _leaves(want)
    return (1 + _overlap([f for f, _ in a], [f for f, _ in b]) + _overlap(a, b)) / 3


# ---- names, weights and the user's own functions ---------------------------------------
BUILT_IN: dict[str, Callable[[str, str], float]] = {"exact_match": exact_match, "word_overlap": word_f1,
                                                    "json": json_score}
NEED_ANSWERS = ("exact_match", "word_overlap")


def parse(spec: str) -> list[tuple[str, float]]:
    """`json=2,my.py:score` -> [("json", 2.0), ("my.py:score", 1.0)]."""
    out: list[tuple[str, float]] = []
    for part in (p.strip() for p in spec.split(",")):
        name, sep, weight = part.rpartition("=")
        if not sep or is_code(part):  # a folder name may hold "=" too
            name, weight = part, "1"
        try:
            value = float(weight)
        except ValueError:
            value = 0.0
        if not 0 < value < float("inf"):
            raise FinetuneError(f"{OPTION}: the weight in {part!r} must be a number above 0")
        if name not in BUILT_IN and not is_code(name):
            raise FinetuneError(f"{OPTION} takes {', '.join(BUILT_IN)} or FILE.py:FUNCTION, got {name!r}")
        if name in [n for n, _ in out]:
            raise FinetuneError(f"{OPTION} names {name} twice")
        out.append((name, value))
    return out


def is_code(name: str) -> bool:
    path, sep, function = name.rpartition(":")
    return bool(sep) and path.endswith(".py") and function.isidentifier()


def needs_answers(spec: str) -> bool:
    return any(name in NEED_ANSWERS for name, _ in parse(spec))


def only_built_in(spec: str) -> bool:
    return not any(is_code(name) for name, _ in parse(spec))


def map_files(spec: str, change: Callable[[str], str]) -> str:
    """The same rewards with `change` applied to the path of every Python file."""
    parts = []
    for name, weight in parse(spec):
        if is_code(name):
            path, _, function = name.rpartition(":")
            name = f"{change(path)}:{function}"
        parts.append(name if weight == 1 else f"{name}={weight:g}")
    return ",".join(parts)


class Reward:
    def __init__(self, spec: str) -> None:
        self.parts = [(load_function(name, OPTION) if is_code(name) else None, name, weight)
                      for name, weight in parse(spec)]
        self.total = sum(w for *_, w in self.parts)

    def __call__(self, answer: str, example: Example) -> float:
        return sum(w * self._one(fn, name, answer, example) for fn, name, w in self.parts) / self.total

    def _one(self, fn: Optional[Callable], name: str, answer: str, example: Example) -> float:
        if fn is not None:
            return call_score(fn, answer, example.row, OPTION)
        return BUILT_IN[name](answer, example.answer)


def absolute(spec: str) -> str:
    """Checks every function and fixes its path: the job runs in another folder."""
    Reward(spec)
    return map_files(spec, lambda path: str(Path(path).absolute()))
