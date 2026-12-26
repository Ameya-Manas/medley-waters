"""What is this data good for? (SPEC AG-15)

``look(path)`` reads the first rows of a file, or the files of a folder, and says which of
the four things medley-waters can do fits: predict a column (``mw train``), recommend items
(``mw recommend``), answer questions from documents (``mw rag``) or teach a language model
(``mw finetune``). Plain code only: names of columns, repeated ids, length of texts. It is
sure only of what is plain to see (an ordinary table, named users and items, conversations,
documents). Anything else gets a best guess and a question to the user: names of columns
differ too much to be trusted, and the same table can serve two purposes.
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..data.io import READERS, _local_files, _suffix, is_remote

KINDS = {
    "train": "predict a column",
    "recommend": "recommend items to people",
    "rag": "answer questions from your documents",
    "finetune": "teach a small language model to answer like your examples",
}
PEEK = 50_000                 # rows read to recognise a table
DOCUMENTS = (".pdf", ".docx", ".html", ".htm", ".md", ".markdown", ".rst", ".txt")
IGNORED = re.compile(r"^(readme|license|licence|changelog|contributing|\.|_)", re.IGNORECASE)
MAX_FILES = 2_000             # looked at in a folder
LABELS = 50                   # at most this many different short answers are classes, not texts
LONG_TEXT = 60                # words in a typical value: a passage to search, not a field
FEW_OTHERS, MANY_OTHERS = 1, 8  # columns beside user, item, value and time
SOME_TEXT = 6                 # words in a typical value: more than a name
QUESTIONS = ("problem", "question_stem", "task", "goal")      # beyond the names that mw finetune knows
ANSWERS = ("solution", "answers", "answerkey", "answer_key", "target", "summary")
TARGETS = ("label", "labels", "target", "class", "sentiment", "category", "rating", "score", "stars", "toxicity")
LINKED = 0.5                  # share of items that a describing file must know


@dataclass
class Guess:
    kind: str
    why: str                              # one sentence, for people
    settings: dict[str, Any] = field(default_factory=dict)  # what the look found for this kind


@dataclass
class Look:
    path: str
    what: str                             # what was found, one sentence
    guesses: list[Guess]                  # best first
    sure: bool                            # False: ask before building the first one
    data: Any = None                      # the file, folder or pattern to use for a table
    notes: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return self.guesses[0].kind

    def guess(self, kind: str) -> Guess:
        """What is known for this kind, also if it was not among the guesses."""
        return next((g for g in self.guesses if g.kind == kind), Guess(kind, "you chose it"))

    def options(self) -> list[Guess]:
        """All four, best guess first: the user may know better."""
        return self.guesses + [Guess(k, "") for k in KINDS if k not in {g.kind for g in self.guesses}]

    def describe(self) -> dict[str, Any]:
        return {"data": self.path, "found": self.what, "sure": self.sure, "notes": self.notes,
                "options": [{"kind": g.kind, "does": KINDS[g.kind], "why": g.why, "settings": g.settings}
                            for g in self.options()]}


# ---- reading a little ------------------------------------------------------------------------
def peek(path: str, rows: int = PEEK) -> pd.DataFrame:
    """The first rows of a table file, without reading a large one to the end."""
    kind = _suffix(path)
    if kind in (".csv", ".tsv", ".txt"):
        sep = {".csv": ",", ".tsv": "\t"}.get(kind)
        return pd.read_csv(path, sep=sep, engine="python" if sep is None else "c", nrows=rows)
    if kind in (".parquet", ".pq"):
        import pyarrow.parquet as pq

        file = pq.ParquetFile(path)
        parts, n = [], 0
        for batch in file.iter_batches(batch_size=min(rows, 10_000)):
            parts.append(batch.to_pandas())
            n += len(parts[-1])
            if n >= rows:
                break
        return pd.concat(parts, ignore_index=True).head(rows) if parts else file.schema_arrow.empty_table().to_pandas()
    if kind in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True, nrows=rows)
    if kind in (".xlsx", ".xls"):
        return pd.read_excel(path, nrows=rows)
    return READERS[kind](path).head(rows)


def _is_table(path: str) -> bool:
    """Text and JSON files can be either; look inside."""
    kind = _suffix(path)
    if kind == ".txt":
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                lines = [line.rstrip("\n") for line in islice(f, 30) if line.strip()]
        except OSError:
            return False
        for sep in ("\t", ",", ";", "|"):
            counts = {line.count(sep) for line in lines}
            if len(lines) >= 5 and len(counts) == 1 and counts != {0}:
                return True
        return False
    if kind == ".json":
        try:
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f)
        except ValueError:
            try:
                return len(pd.read_json(path, lines=True, nrows=5)) > 0
            except ValueError:
                return False
        return isinstance(data, list) and len(data) > 0 and all(isinstance(x, dict) for x in data[:50])
    return kind in READERS


LOOK_UP = Guess("rag", "the rows can also serve as a collection in which answers are looked up")


# ---- one table ----------------------------------------------------------------------------------
def _words(s: pd.Series) -> float:
    """Words in a typical value; 0 for a column that is not text."""
    v = s.dropna()
    if pd.api.types.is_numeric_dtype(v) or pd.api.types.is_bool_dtype(v) or v.empty:
        return 0.0
    v = v.head(2_000)
    v = v[[isinstance(x, str) and bool(x.strip()) for x in v]]
    return float(v.str.split().str.len().median()) if len(v) else 0.0


def _dates(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    v = s.dropna().head(200)
    if v.empty or not all(isinstance(x, str) and re.match(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", x) for x in v):
        return False
    return bool(pd.to_datetime(v, errors="coerce", format="mixed").notna().mean() >= .95)


def _distinct(s: pd.Series) -> int:
    v = s.dropna()
    try:
        return int(v.nunique())
    except TypeError:  # lists and dicts
        return int(v.astype(str).nunique())


def _looks_like_ids(s: pd.Series) -> bool:
    v = s.dropna()
    if v.empty or pd.api.types.is_bool_dtype(v) or pd.api.types.is_datetime64_any_dtype(v):
        return False
    if pd.api.types.is_numeric_dtype(v):
        x = v.to_numpy("float64")
        return bool(np.isfinite(x).all() and (x == np.round(x)).all()) and _distinct(v) >= 5
    return _words(v) <= 12 and _distinct(v) >= 5


def _predictable(df: pd.DataFrame, but: tuple = ()) -> list[str]:
    """Columns that one could predict: a few classes, or numbers that are not ids."""
    out = []
    for c in df.columns:
        if c in but or str(c).lower().startswith("unnamed"):
            continue
        v = df[c].dropna()
        if v.empty or isinstance(v.iloc[0], (list, dict, np.ndarray)):
            continue
        k = _distinct(v)
        if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
            ids = _norm(c).endswith("id") or _norm(c) in ("index", "idx", "key") or _looks_like_ids(v) and k >= .95 * len(v)
            if k > 1 and not ids:
                out.append(c)
        elif 1 < k <= min(LABELS, len(v) / 2) and _words(v) <= 5:
            out.append(c)
    return out


def _examples(df: pd.DataFrame) -> Optional[list[Guess]]:
    """Questions with answers, conversations, or better and worse answers."""
    from ..finetune.data import ANSWER_NAMES, CHAT_NAMES, PROMPT_NAMES, _messages

    names = {str(c).strip().lower(): c for c in reversed(df.columns)}
    chat = next((names[n] for n in CHAT_NAMES if n in names), None)
    if chat is not None:
        values = df[chat].dropna().head(50)
        if len(values) and np.mean([_messages(v) is not None for v in values]) >= .8:
            return [Guess("finetune", f"column {chat} holds conversations", {"shape": "conversation"})]
    if {"chosen", "rejected"} <= set(names):
        return [Guess("finetune", "each row has a better answer (chosen) and a worse one (rejected)",
                      {"shape": "preference"})]
    question = next((names[n] for n in PROMPT_NAMES + QUESTIONS if n in names), None)
    if question is None:
        return None
    left = {n: c for n, c in names.items() if c != question}
    extra = left.get("input") if question == names.get("instruction") else None  # one instruction, many inputs
    asked = df[question].astype(str) + (" " + df[extra].astype(str) if extra else "")
    if _words(df[question]) < 2 or _distinct(asked) < .2 * df[question].notna().sum():
        return None
    answer = next((left[n] for n in ANSWER_NAMES + ANSWERS if n in left and left[n] != extra), None)
    if answer is None:
        ends = [c for n, c in left.items() if _norm(n).endswith(("answer", "answers"))]
        answer = ends[0] if len(ends) == 1 else None
    if answer is None:
        if _predictable(df, (question,)):  # a text with numbers or classes beside it
            return None
        return [Guess("finetune", f"column {question} holds questions, and nothing holds answers",
                      {"shape": "prompt_only", "prompt_col": question})]
    settings = {"shape": "prompt_completion", "prompt_col": question, "answer_col": answer}
    why = f"{question} holds questions and {answer} the answers to learn from"
    values = df[answer].dropna()
    if len(values) and isinstance(values.iloc[0], (list, dict, np.ndarray)):
        return [Guess("finetune", why + ", as lists: write them as text first", {**settings, "shape": "lists"}), LOOK_UP]
    n = _distinct(values)
    choices = {"choices", "options", "endings"} & set(names)
    if n <= LABELS and n < .1 * max(len(values), 1) and _words(values) <= 5:
        train = Guess("train", f"{answer} has only {n} different values: these are classes to predict, and "
                      "mw train is faster at that than a language model", {"target": answer})
        tune = Guess("finetune", why, settings)
        return [tune, train] if choices else [train, tune]
    classes = [c for c in _predictable(df, (question, answer, extra)) if not pd.api.types.is_float_dtype(df[c])]
    more = [Guess("train", f"{', '.join(classes[:3])} could be predicted")] if classes else []
    return [Guess("finetune", why, settings), LOOK_UP, *more]


def _interactions(df: pd.DataFrame) -> Optional[tuple[list[Guess], bool]]:
    """Who had what: a column of people and a column of things, both repeated."""
    from ..recommend.data import (IMPLICIT_NAMES, ITEM_NAMES, RATING_NAMES, TIME_NAMES, USER_NAMES, _find,
                                  detect_feedback)

    cols = list(df.columns)
    ids = [c for c in cols if _looks_like_ids(df[c])]
    user = _find(ids, USER_NAMES, set())
    item = _find(ids, ITEM_NAMES, {user} if user else set())
    named = user is not None and item is not None
    taken = {c for c in (user, item) if c}
    value = _find([c for c in cols if pd.api.types.is_numeric_dtype(df[c])], RATING_NAMES, taken) or \
        _find([c for c in cols if pd.api.types.is_numeric_dtype(df[c])], IMPLICIT_NAMES, taken)
    if not named:  # two unnamed columns of ids beside a rating
        rest = [c for c in ids if c != value and c not in taken and _find([c], TIME_NAMES, set()) is None]
        if value is None or len(cols) > 4 or len(taken) + len(rest) != 2:
            return None
        user, item = user or rest.pop(0), item or rest.pop(0)
        if detect_feedback(df[value], value)["feedback"] != "explicit":
            return None
    n = len(df)
    repeated = _distinct(df[user]) <= n / 1.5 and _distinct(df[item]) <= n / 1.2
    time = _find(cols, TIME_NAMES, {user, item, value} - {None}) or \
        next((c for c in cols if c not in (user, item, value) and _dates(df[c])), None)
    known = {c for c in (user, item, value, time) if c}
    others = [c for c in cols if c not in known and _distinct(df[c]) > 1 and not str(c).lower().startswith("unnamed")]
    settings = {"user_col": user, "item_col": item, "rating_col": value, "time_col": time}
    why = f"each row says who ({user}) had what ({item})" + (f", with {value}" if value else "")
    rec = Guess("recommend", why, settings)
    if named and repeated and len(others) <= FEW_OTHERS:
        return [rec], True
    if not repeated and (not named or len(others) > FEW_OTHERS):
        return None
    table = Guess("train", f"there are {len(others)} more columns, from which one could be predicted" if others else
                  "one of the columns could be predicted")
    return ([rec, table] if len(others) <= MANY_OTHERS else [table, rec]), False


def _texts(df: pd.DataFrame) -> Optional[tuple[list[Guess], bool]]:
    """Long texts, with or without something beside them that one would predict."""
    words = {c: _words(df[c]) for c in df.columns}
    longest = max(words, key=words.get)
    beside = _predictable(df)
    read = Guess("rag", f"column {longest} holds texts" + ("" if beside else ", with nothing beside them to predict"))
    if not beside:
        if words[longest] < SOME_TEXT:
            return None
        pairs = [c for c, w in words.items() if w >= SOME_TEXT]
        if len(pairs) < 2:
            return [read], df.shape[1] == 1
        read.why = f"columns {' and '.join(pairs[:3])} hold texts, with nothing beside them to predict"
        return [read, Guess("finetune", "if one of these texts is the answer to the other")], False
    predict = Guess("train", f"{', '.join(beside[:3])}{' and others' if len(beside) > 3 else ''} could be predicted")
    if words[longest] < LONG_TEXT or any(_norm(c).endswith(TARGETS) for c in beside):
        return None
    return [predict, read], False


_ID_NAME = re.compile(r"(^|[^a-z])(id|idx|uid|uuid|index|key|code)s?([^a-z]|$)|(Id|ID|Idx|Code|Key)$|id$|_no$")


def _id_columns(df: pd.DataFrame) -> list[str]:
    """Columns that name something which comes back in other rows: a person, a product, a place.
    One of them may hold few values, since files are often sorted by it."""
    out, many = [], False
    for c in df.columns:
        n, k = int(df[c].notna().sum()), _distinct(df[c])
        if _ID_NAME.search(c) and n and k <= n / 1.2 and (k < 5 or _looks_like_ids(df[c])):
            out.append(c)
            many = many or k >= 20
    return out if many else []


def _ordinary(df: pd.DataFrame) -> tuple[list[Guess], bool]:
    """A table to predict from, unless something in it speaks for another use."""
    from ..finetune.data import PROMPT_NAMES

    table = Guess("train", "each row is one case with its properties")
    ids = _id_columns(df)
    if len(ids) >= 2:
        rec = Guess("recommend", f"{' and '.join(ids[:3])} come back in many rows: is that who had what?", {"ids": ids})
        return ([rec, table] if df.shape[1] - len(ids) <= MANY_OTHERS else [table, rec]), False
    words = {c: _words(df[c]) for c in df.columns}
    texts = [c for c, w in words.items() if w >= SOME_TEXT and _distinct(df[c]) >= .5 * df[c].notna().sum()]
    read = [Guess("rag", f"{' and '.join(texts[:3])} hold{'s' if len(texts) == 1 else ''} texts")] if texts else []
    labelled = any(_norm(c).endswith(TARGETS) for c in _predictable(df))
    asks = [c for c in texts if _norm(c) in {_norm(q) for q in (*PROMPT_NAMES, *QUESTIONS)}]
    if asks and not labelled:
        return [Guess("finetune", f"{asks[0]} holds questions, but no column is plainly the answer",
                      {"shape": "prompt_only", "prompt_col": asks[0]}), table, *read], False
    nested = [c for c in df.columns if df[c].map(lambda x: isinstance(x, (list, dict, np.ndarray))).any()]
    if nested:
        table.why = f"but {', '.join(nested[:3])} hold{'s' if len(nested) == 1 else ''} lists, which mw train cannot read"
        return [table, *read], False
    if len(texts) > 1 or texts and words[texts[0]] >= LONG_TEXT:
        return [table, *read], labelled and len(texts) == 1 and df.shape[1] <= 4
    return [table], True


def look_at_table(df: pd.DataFrame) -> tuple[list[Guess], bool]:
    """The guesses for one table, best first, and whether the first needs no question."""
    df = df.copy(deep=False)
    df.columns = [str(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    if (found := _examples(df)) is not None:
        return found, found[0].settings["shape"] in ("conversation", "preference") if len(found) == 1 else False
    if (rows := _interactions(df)) is not None:
        return rows
    if (texts := _texts(df)) is not None:
        return texts
    return _ordinary(df)


# ---- files and folders ------------------------------------------------------------------------------
def _norm(name: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _role(path: str) -> str:
    """train, test or neither, from the file's name."""
    words = set(re.split(r"[^a-z0-9]+", Path(path).name.lower()))
    if words & {"train", "training"}:
        return "train"
    return "test" if words & {"test", "testing", "val", "valid", "validation", "dev", "eval"} else ""


def _files(location: str) -> list[str]:
    if Path(location).is_dir():
        found = (p for p in sorted(Path(location).rglob("*")) if p.is_file()
                 and not any(IGNORED.match(part) for part in p.relative_to(location).parts))
        return [str(p) for p in islice(found, MAX_FILES)]
    return _local_files(location)


def _describe_table(df: pd.DataFrame, rows: str) -> str:
    names = ", ".join(str(c) for c in df.columns[:12]) + (f" and {df.shape[1] - 12} more" if df.shape[1] > 12 else "")
    return f"a table with {rows} rows and {df.shape[1]} columns: {names}"


def _count(df: pd.DataFrame) -> str:
    return f"{len(df):,}" if len(df) < PEEK else f"at least {PEEK:,}"


def _glob(files: list[str]) -> Optional[str]:
    """One pattern for exactly these files, or None."""
    names = [Path(f).name for f in files]
    if len({Path(f).parent for f in files}) > 1:
        return None
    start = os.path.commonprefix(names)
    end = os.path.commonprefix([n[len(start):][::-1] for n in names])[::-1]
    pattern = str(Path(files[0]).parent / f"{start}*{end}")
    return pattern if sorted(glob.glob(pattern)) == sorted(files) else None


def _linked(files: dict[str, pd.DataFrame], ids: pd.Series, name: str) -> Optional[str]:
    """The file that has one row for each of these ids, with something about it."""
    wanted = set(ids.dropna().astype(str).unique()[:5_000])
    for path, df in files.items():
        for c in df.columns:
            if _norm(c) not in (_norm(name), "id") or df.shape[1] < 2 or df[c].duplicated().mean() > .01:
                continue
            if len(wanted & set(df[c].dropna().astype(str))) >= LINKED * len(wanted):
                return path
    return None


def look(location: Any) -> Look:
    """Recognise a file, folder or glob. Reads at most ``PEEK`` rows per table."""
    where = str(location)
    if is_remote(where):
        raise ValueError("Only files on this machine can be recognised. Download the data, or use the command for it "
                         "directly (mw train reads remote files)")
    files = _files(where)
    tables = [f for f in files if _is_table(f)]
    docs = [f for f in files if f not in set(tables) and _suffix(f) in DOCUMENTS]
    if not tables and not docs:
        seen = sorted({_suffix(f) or "no extension" for f in files})
        raise ValueError(f"Nothing to work with at {where}" + (f" (found only {', '.join(seen[:8])})" if seen else "")
                         + f". Tables: {', '.join(sorted(READERS))}; documents: {', '.join(DOCUMENTS)}")
    if not tables:
        kinds = pd.Series([_suffix(f) for f in docs]).value_counts()
        what = f"{len(docs):,} document{'s' if len(docs) > 1 else ''} ({', '.join(f'{k} {n:,}' for k, n in kinds.items())})"
        return Look(where, what, [Guess("rag", "these are texts to read, not rows to count")], True, data=where)
    found = _look_at_tables(where, tables)
    if docs:
        rag = Guess("rag", f"there are {len(docs):,} documents")
        found.guesses = [rag] + found.guesses if len(docs) > len(tables) else found.guesses + [rag]
        found.guesses = list({g.kind: g for g in reversed(found.guesses)}.values())[::-1]
        found.sure = False
        found.what += f"; and {len(docs):,} document{'s' if len(docs) > 1 else ''}"
    return found


def _look_at_tables(where: str, tables: list[str]) -> Look:
    notes: list[str] = []
    roles = {f: _role(f) for f in tables}
    if len(tables) > 1 and "train" in roles.values() and "test" in roles.values():
        rest = [f for f in tables if roles[f] == "test"]
        tables = [f for f in tables if roles[f] != "test"]
        notes.append(f"{', '.join(Path(f).name for f in rest[:3])}: kept apart, since the name says test or validation")
    else:
        rest = []
    groups: dict[tuple, list[str]] = {}
    frames: dict[str, pd.DataFrame] = {}
    broken: dict[str, str] = {}
    if len(tables) == 1:
        frames[tables[0]] = peek(tables[0])
        groups[tuple(map(str, frames[tables[0]].columns))] = tables
    else:
        for f in tables:
            try:
                groups.setdefault(tuple(map(str, peek(f, 200).columns)), []).append(f)
            except Exception as exc:  # any reader's error: the others may still serve
                broken[f] = str(exc).strip().splitlines()[0][:100]
        if not groups:
            raise ValueError(f"None of the {len(tables)} tables could be read. {Path(tables[0]).name}: {broken[tables[0]]}")
        frames = {members[0]: peek(members[0]) for members in groups.values()}
    notes += [f"{Path(f).name} could not be read: {why}" for f, why in list(broken.items())[:3]]
    looks = {f: look_at_table(df) for f, df in frames.items()}

    def rank(f: str) -> tuple:
        return (looks[f][0][0].kind == "recommend", roles[f] == "train", sum(Path(x).stat().st_size for x in _group(f)))

    def _group(f: str) -> list[str]:
        return next(m for m in groups.values() if m[0] == f)

    main = max(frames, key=rank)
    guesses, sure = looks[main]
    df, members = frames[main], _group(main)
    others = {f: frames[f] for f in frames if f != main}
    if guesses[0].kind == "recommend":
        for side, col in (("items", "item_col"), ("users", "user_col")):
            if col not in guesses[0].settings:
                continue
            path = _linked(others, df[guesses[0].settings[col]], guesses[0].settings[col])
            if path:
                guesses[0].settings[side] = path
                others.pop(path)
    if guesses[0].kind == "train" and rest and "target" not in guesses[0].settings:
        gone = [c for c in df.columns if c not in set(peek(rest[0], 5).columns)]
        if len(gone) == 1:  # as on Kaggle: the test file lacks the answer
            guesses[0].settings["target"] = str(gone[0])
            notes.append(f"{Path(rest[0]).name} lacks the column {gone[0]}, so that is probably what to predict")
    data = members[0] if len(members) == 1 else (_glob(members) if len(groups) > 1 or rest or broken else where)
    if data is None:
        data = members[0]
        notes.append(f"only {Path(data).name} is used: to use all {len(members)} files with these columns, put them "
                     "in a folder of their own")
    keys = {c: f for f, d in others.items() for c in map(str, d.columns) if c in set(map(str, df.columns))
            and _norm(c).endswith("id") and not (guesses[0].kind == "recommend" and sure)}
    for column, f in list(keys.items())[:2]:  # parts of one table, as in a database
        notes.append(f"{Path(f).name} has the column {column} too. Only one table is used: if you need both, join "
                     "them into one file first")
        sure = False
    several = [f for f in others if roles[f] != "train" or roles[main] != "train"]
    what = _describe_table(df, _count(df) if len(members) == 1 else f"{_count(df)} (first of {len(members)} files)")
    if len(tables) + len(rest) > 1:
        what = f"{Path(main).name}, " + what
    if several:
        notes.append("not used: " + ", ".join(Path(f).name for f in several[:5])
                     + (f" and {len(several) - 5} more" if len(several) > 5 else ""))
    return Look(where, what, guesses, sure, data=data, notes=notes)
