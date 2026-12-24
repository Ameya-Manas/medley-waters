"""Read, recognise, clean and split fine-tuning data (SPEC FT-6 .. FT-11, FT-36, FT-37).

Every supported shape becomes one `Example`: a list of chat messages ending with the
assistant's answer (GRPO can do without one), plus the row's other columns for a custom score.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from .settings import FinetuneError

MIN_EXAMPLES = 20
FEW_EXAMPLES = 200
MAX_VALID = 500
MAX_TEST = 1000

PROMPT_NAMES = ("prompt", "question", "query", "instruction", "input", "user", "request")
ANSWER_NAMES = ("completion", "answer", "response", "output", "reply", "assistant")
CHAT_NAMES = ("messages", "conversations", "conversation")
ROLES = {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant"}


@dataclass
class Example:
    messages: list[dict[str, str]]  # the last one is the assistant's answer, if the data has answers
    row: dict[str, Any] = field(default_factory=dict)
    index: int = -1  # position in the file
    taught: bool = False  # the answer was written by a teacher model (FT-37)

    @property
    def has_answer(self) -> bool:
        return self.messages[-1]["role"] == "assistant"

    @property
    def answer(self) -> str:
        return self.messages[-1]["content"] if self.has_answer else ""

    @property
    def context(self) -> list[dict[str, str]]:
        return self.messages[:-1] if self.has_answer else self.messages

    def group(self) -> str:
        """Rows asking the same thing share this key (FT-10): the first user message."""
        first = next(m["content"] for m in self.messages if m["role"] == "user")
        return re.sub(r"\s+", " ", first).strip().casefold()

    def key(self) -> str:
        """A short fingerprint of the question, to remember what a model was trained on (FT-36)."""
        return hashlib.sha256(self.group().encode()).hexdigest()[:12]

    def context_key(self) -> str:
        """Like `key`, but of the whole conversation before the answer. A system prompt does
        not count, so written answers can be reused with another one (FT-38)."""
        turns = [[m["role"], m["content"]] for m in self.context if m["role"] != "system"]
        return hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode()).hexdigest()[:16]

    def answered(self, text: str) -> "Example":
        """The same question with a teacher's answer."""
        return Example(self.context + [{"role": "assistant", "content": text}], self.row, self.index, taught=True)


@dataclass
class Shape:
    """What the columns mean."""
    kind: str  # prompt_completion | conversation | preference | prompt_only
    columns: dict[str, str]
    answer_col: str  # name of the prediction column (FT-2)

    def describe(self) -> str:
        c = self.columns
        if self.kind == "conversation":
            return f"conversations in column '{c['messages']}'"
        extra = f" + '{c['input']}'" if c.get("input") else ""
        if self.kind == "prompt_only":
            return f"question = '{c['prompt']}'{extra}, no answers"
        return f"question = '{c['prompt']}'{extra}, answer = '{c['answer']}'"


@dataclass
class Examples:
    examples: list[Example]
    shape: Shape
    rows: int
    dropped: dict[str, int]
    source: Optional[str] = None

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for e in self.examples:
            h.update(json.dumps(e.messages, sort_keys=True, ensure_ascii=False).encode())
        return h.hexdigest()[:16]


# ---- recognising the shape ---------------------------------------------------------
def _find(columns: list[str], names: tuple[str, ...]) -> Optional[str]:
    lower = {str(c).strip().lower(): c for c in columns}
    return next((lower[n] for n in names if n in lower), None)


def detect_shape(columns: list[str], prompt_col: Optional[str] = None,
                 answer_col: Optional[str] = None, need_answer: bool = True) -> Shape:
    """FT-6, FT-7. Explicit columns win; otherwise well-known names."""
    columns = [str(c) for c in columns]
    for option, col in (("--prompt-col", prompt_col), ("--answer-col", answer_col)):
        if col is not None and col not in columns:
            raise FinetuneError(f"{option}: no column {col!r}. Columns: {', '.join(columns)}")
    listing = f"Columns: {', '.join(columns)}"
    if prompt_col is None and answer_col is None:
        chat = _find(columns, CHAT_NAMES)
        if chat:
            return Shape("conversation", {"messages": chat}, "answer")
        chosen, rejected = _find(columns, ("chosen",)), _find(columns, ("rejected",))
        if chosen and rejected:
            return Shape("preference", {"prompt": _find(columns, PROMPT_NAMES) or "", "answer": chosen,
                                        "rejected": rejected}, chosen)
    prompt = prompt_col
    if prompt is None:
        prompt = _find([c for c in columns if c != answer_col], PROMPT_NAMES)
    if prompt is None:
        raise FinetuneError("Could not tell which column holds the question. "
                            f"Name it with --prompt-col (and --answer-col for the answer). {listing}")
    cols = {"prompt": prompt}
    # Alpaca style: instruction + optional input -> output
    if prompt_col is None and prompt.lower() == "instruction":
        extra = _find([c for c in columns if c not in (prompt, answer_col)], ("input",))
        if extra:
            cols["input"] = extra
    answer = answer_col or _find([c for c in columns if c not in cols.values()], ANSWER_NAMES)
    if answer is None:
        if need_answer:
            if prompt_col is None and answer_col is None and prompt.lower() == "prompt":
                return Shape("prompt_only", cols, "completion")
            raise FinetuneError("Could not tell which column holds the answer. "
                                f"Name it with --answer-col. {listing}")
    else:
        cols["answer"] = answer
    system = _find([c for c in columns if c not in cols.values()], ("system", "system_prompt"))
    if system:
        cols["system"] = system
    return Shape("prompt_completion" if answer else "prompt_only", cols, answer or "completion")


def require_method(shape: Shape, need_answer: bool = True) -> None:
    """FT-7: data for another method is named, not reported as a column problem."""
    if shape.kind == "preference":
        c = shape.columns
        hint = f"--prompt-col {c['prompt']} --answer-col {c['answer']}" if c["prompt"] else None
        raise FinetuneError(
            f"This is preference data (columns '{c['answer']}' and '{c['rejected']}'). It is meant for "
            "--method dpo, which is planned but not built yet."
            + (f" To train on the better answers only, add: {hint}" if hint else ""))
    if shape.kind == "prompt_only" and need_answer:
        raise FinetuneError(
            f"This data has questions ('{shape.columns['prompt']}') but no answer column. Learning "
            "from questions alone needs a score (--method grpo with --reward json or your own function) or a stronger "
            "model that writes the answers (--method distill with --teacher). If the answers are in another column, name it with --answer-col")


# ---- rows to messages --------------------------------------------------------------
def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and v != v) or v is pd.NA or v is pd.NaT


def _text(v: Any) -> str:
    if _missing(v):
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (dict, list)):  # a nested value in a JSON file
        return json.dumps(v, ensure_ascii=False, default=str)
    return str(v).strip()


def _messages(v: Any) -> Optional[list[dict[str, str]]]:
    """A list of turns, from a list, an array (Parquet) or a JSON string (CSV)."""
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return None
    if hasattr(v, "tolist"):
        v = v.tolist()
    if not isinstance(v, (list, tuple)):
        return None
    out = []
    for m in v:
        if not isinstance(m, dict):
            return None
        role = str(m.get("role") or m.get("from") or "").lower()
        role = ROLES.get(role, role)
        content = m.get("content") if m.get("content") is not None else m.get("value")
        if role not in ("system", "user", "assistant") or not isinstance(content, str) or m.get("tool_calls"):
            return None  # tool calls and images are out of scope for now
        out.append({"role": role, "content": content.strip()})
    return out


def _turns_ok(msgs: list[dict[str, str]]) -> bool:
    """system? then user, assistant, user, ... (what chat templates accept)."""
    body = msgs[1:] if msgs and msgs[0]["role"] == "system" else msgs
    return bool(body) and all(m["role"] == ("user", "assistant")[i % 2] and m["content"]
                              for i, m in enumerate(body))


def row_messages(row: dict[str, Any], shape: Shape, system: Optional[str],
                 with_answer: bool = True) -> tuple[Optional[list[dict[str, str]]], str]:
    """(messages, "") or (None, why the row is unusable). Without an answer the messages
    end with the user's turn."""
    c = shape.columns
    if shape.kind == "conversation":
        msgs = _messages(row.get(c["messages"]))
        if msgs is None:
            return None, "not a readable conversation"
        while msgs and msgs[-1]["role"] == ("user" if with_answer else "assistant"):
            msgs = msgs[:-1]  # trailing question without an answer / answer to be predicted
    else:
        head = _messages(row.get(c["prompt"])) if not isinstance(row.get(c["prompt"]), str) else None
        if head is None:
            text = _text(row.get(c["prompt"]))
            extra = _text(row.get(c["input"])) if c.get("input") else ""
            head = [{"role": "user", "content": "\n\n".join(t for t in (text, extra) if t)}]
            own = _text(row.get(c["system"])) if c.get("system") else ""
            if own:
                head = [{"role": "system", "content": own}] + head
        if not head[-1]["content"]:
            return None, "empty question"
        msgs = head
        if with_answer:
            raw = row.get(c["answer"])
            tail = _messages(raw) if not isinstance(raw, (str, int, float)) else None
            answer = tail[-1]["content"] if tail else _text(raw)
            if not answer:
                return None, "empty answer"
            msgs = head + [{"role": "assistant", "content": answer}]
    if system and msgs and msgs[0]["role"] != "system":
        msgs = [{"role": "system", "content": system}] + msgs
    if not _turns_ok(msgs) or msgs[-1]["role"] != ("assistant" if with_answer else "user"):
        return None, "not a readable conversation"
    return msgs, ""


# ---- loading -----------------------------------------------------------------------
def read_table(data: Any, text_columns: Optional[list[str]] = None) -> pd.DataFrame:
    """A DataFrame, or any local file `mw train` reads (L-2)."""
    if isinstance(data, pd.DataFrame):
        return data.reset_index(drop=True)
    from ..data.io import is_remote, load_dataset, read_raw_text_columns
    from ..ray_backend.train import DEFAULT_MEMORY_LIMIT

    if is_remote(str(data)):
        raise FinetuneError("mw finetune reads local files; download the data first")
    df = load_dataset(str(data), memory_limit_bytes=DEFAULT_MEMORY_LIMIT)
    if not isinstance(df, pd.DataFrame):
        raise FinetuneError("This data is larger than memory allows, which mw finetune does not support yet")
    if text_columns:  # "007", "TRUE" and "1" exactly as written in a CSV (D-4)
        raw = read_raw_text_columns(str(data), text_columns)
        if raw is not None and len(raw) == len(df):
            for c in raw.columns:
                df[c] = raw[c]
    return df.reset_index(drop=True)


def load_examples(data: Any, prompt_col: Optional[str] = None, answer_col: Optional[str] = None,
                  system: Optional[str] = None, shape: Optional[Shape] = None, need_answer: bool = True,
                  unanswered: Optional[list[Example]] = None) -> Examples:
    """Read a table, work out its shape, drop unusable rows and exact duplicates (FT-6, FT-10).

    Give a list as `unanswered` to collect the rows with a question but no answer there,
    instead of dropping them (FT-37)."""
    df = read_table(data)
    if shape is None:
        shape = detect_shape(list(df.columns), prompt_col, answer_col, need_answer)
    else:
        need = [v for k, v in shape.columns.items() if k not in ("system", "input")]
        absent = [v for v in need if v not in df.columns]
        if absent:
            raise FinetuneError(f"Column(s) {', '.join(absent)} not found. Columns: {', '.join(map(str, df.columns))}")
    require_method(shape, need_answer)
    if not isinstance(data, pd.DataFrame):
        df = read_table(data, [v for k, v in shape.columns.items() if v and k != "messages"])
    dropped: dict[str, int] = {}
    seen: set[str] = set()
    out: list[Example] = []
    for i, row in enumerate(df.to_dict(orient="records")):
        asks = unanswered is not None and _asks_only(row, shape)
        msgs, why = row_messages(row, shape, system, with_answer=shape.kind != "prompt_only" and not asks)
        if msgs is not None:
            key = json.dumps(msgs, ensure_ascii=False)
            if key in seen:
                msgs, why = None, "exact duplicate"
            seen.add(key)
        if msgs is None:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        (unanswered if asks else out).append(Example(msgs, row, i))
    if unanswered:  # where you answered a question yourself, your answer counts
        known = {e.context_key() for e in out}
        fresh = [e for e in unanswered if e.context_key() not in known]
        if len(fresh) < len(unanswered):
            dropped["question answered in another row"] = len(unanswered) - len(fresh)
        unanswered[:] = fresh
    if not out and not unanswered:
        raise FinetuneError(f"No usable examples ({_reasons(dropped) or 'the file is empty'})")
    return Examples(out, shape, len(df), dropped, None if isinstance(data, pd.DataFrame) else str(data))


def _asks_only(row: dict[str, Any], shape: Shape) -> bool:
    """A question that waits for an answer: an empty answer cell, or a chat ending with the user."""
    if shape.kind == "prompt_only":
        return True
    if shape.kind == "conversation":
        msgs = _messages(row.get(shape.columns["messages"]))
        return bool(msgs) and msgs[-1]["role"] == "user"
    raw = row.get(shape.columns["answer"])
    return not hasattr(raw, "tolist") and not _text(raw)


def _reasons(dropped: dict[str, int]) -> str:
    return ", ".join(f"{n:,} {why}" for why, n in dropped.items())


# ---- splitting ---------------------------------------------------------------------
def _take(groups: list[list[Example]], want: int, not_from: frozenset = frozenset()
          ) -> tuple[list[Example], list[list[Example]]]:
    """Whole groups until `want` examples; a group too big for the space left is skipped,
    and so is one whose question is in `not_from`."""
    got: list[Example] = []
    rest = []
    for g in groups:
        if len(got) < want and len(got) + len(g) <= max(want, 1) * 1.5 and g[0].key() not in not_from:
            got += g
        else:
            rest.append(g)
    return got, rest


def split_examples(examples: list[Example], seed: int = 0,
                   test: Optional[list[Example]] = None,
                   seen: Optional[dict[str, list[str]]] = None) -> dict[str, list[Example]]:
    """80% train, 10% validation, 10% test, with each question on one side only (FT-10, FT-20).

    With your own `test` examples: 90% train, 10% validation, and training questions that
    also appear in the test are removed.

    `seen` holds the questions of the run this one starts from or learns from (FT-36). Its training
    questions can only train again here, and its validation questions are never the test.
    """
    if test is not None:
        held = {e.group() for e in test}
        examples = [e for e in examples if e.group() not in held]
    if len(examples) < MIN_EXAMPLES:
        raise FinetuneError(f"Only {len(examples)} usable examples; at least {MIN_EXAMPLES} are needed, and a few "
                            "hundred work much better")
    by_group: dict[str, list[Example]] = {}
    for e in examples:
        by_group.setdefault(e.group(), []).append(e)
    groups = list(by_group.values())
    random.Random(seed).shuffle(groups)
    share = max(1, round(len(examples) * 0.1))
    trained = frozenset((seen or {}).get("train", ()))
    if test is None:
        test, groups = _take(groups, min(share, MAX_TEST), trained | frozenset((seen or {}).get("valid", ())))
    valid, groups = _take(groups, min(share, MAX_VALID), trained)
    train = [e for g in groups for e in g]
    if trained and not (test and valid):
        raise FinetuneError("The model given with --start or --teacher was trained on almost all of these questions, so too few are "
                            "left for a fair test. Use the file it was trained on, or give new ones with --eval-data")
    if not test or not valid or len(train) < len(examples) / 2:
        raise FinetuneError(f"Cannot hold out examples for a fair test: the data has only {len(by_group)} different "
                            "question(s). Check --prompt-col, or give --eval-data")
    random.Random(seed + 1).shuffle(train)
    return {"train": train, "valid": valid, "test": list(test)}
