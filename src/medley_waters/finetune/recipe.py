"""A good prompt instead of training (SPEC FT-42): one instruction about the form of the
answer, and before each question the most similar examples with their answers.

A ``Recipe`` is the honest rival of a tuned model, and it can be used by itself: ``save``
writes a folder that ``finetune.load`` opens like a tuned model.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .data import Example

NEAREST = 8                   # examples before each question
MAX_POOL = 3_000              # examples to choose them from; more hardly come closer and take minutes to embed
MAX_LABELS, LABEL_SHARE = 100, .3    # so few different answers mean classes
LABEL_WORDS = 8
MAX_FIELDS = 30
EXAMPLES, VECTORS = "examples.jsonl", "vectors.npy"


# ---- what the answers look like ----------------------------------------------------------
def labels_of(answers: list[str]) -> Optional[list[str]]:
    """The classes, if the answers name classes: few different ones, all short, most of them repeated."""
    counts = Counter(answers)
    if not 2 <= len(counts) <= min(MAX_LABELS, LABEL_SHARE * len(answers)):
        return None
    if max(len(a.split()) for a in counts) > LABEL_WORDS:
        return None
    return sorted(counts)


def json_of(answers: list[str]) -> Optional[list[str]]:
    """The fields in use, the usual ones first, if the answers are JSON objects."""
    objects = []
    for a in answers:
        try:
            value = json.loads(a)
        except ValueError:
            continue
        if isinstance(value, dict):
            objects.append(value)
    if len(objects) < .95 * len(answers):
        return None
    counts = Counter(k for o in objects for k in o)
    return [k for k, n in counts.most_common(MAX_FIELDS) if n > 1 or len(objects) < 50]


def form(answers: list[str]) -> str:
    """One sentence that says what an answer has to look like."""
    if not answers:
        return ""
    if labels := labels_of(answers):
        return f"Answer with exactly one of these, and nothing else: {', '.join(labels)}."
    if (keys := json_of(answers)) is not None:
        return "Answer with one JSON object and nothing else" + (f". Its fields can be: {', '.join(keys)}." if keys else ".")
    if all(re.fullmatch(r"[-+]?[\d.,]+%?", a) for a in answers):
        return "Answer with a number and nothing else."
    return "Give only the answer, in the form and length of the examples."


# ---- similar examples ----------------------------------------------------------------------
def question_of(e: Example) -> str:
    return next(m["content"] for m in reversed(e.context) if m["role"] == "user")


def _encoder(name: Optional[str] = None):
    """The usual embedding model of mw, on the CPU, so it takes nothing from a model on the
    GPU; None when it is not installed or cannot be downloaded."""
    from ..text.embed import default_model, embeddings_installed

    if not embeddings_installed():
        return None
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(name or default_model(), device="cpu").float()
    except (OSError, ValueError):
        return None
    model.max_seq_length = min(model.max_seq_length or 256, 256)

    def encode(texts: list[str]) -> np.ndarray:
        return np.asarray(model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
                          dtype="float32")

    encode.model = name or default_model()
    return encode


class Similar:
    """Finds similar questions by meaning and by words, half and half: meaning finds other
    words for the same thing, words find names, numbers and other languages."""

    def __init__(self, texts: list[str], vectors: Optional[np.ndarray] = None,
                 meaning: bool | str = True) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.texts = texts
        self.by_words = []
        for how in ({}, {"analyzer": "char_wb", "ngram_range": (2, 4)}):
            try:
                tfidf = TfidfVectorizer(sublinear_tf=True, max_features=200_000, **how)
                self.by_words.append((tfidf, tfidf.fit_transform(texts)))
            except ValueError:                             # no words at all, such as rows of symbols
                continue
        self.encode = _encoder(meaning if isinstance(meaning, str) else None) if meaning else None
        self.vectors = None
        if self.encode is not None:
            fits = vectors is not None and len(vectors) == len(texts)
            self.vectors = vectors.astype("float32") if fits else self.encode(texts)

    def order(self, questions: list[str], k: int) -> list[list[int]]:
        """Positions of the k most similar texts for each question, the most similar first."""
        lists = []
        if self.vectors is not None:
            asked = self.encode(questions)
            lists.append(asked @ self.vectors.T)
        if self.by_words:
            lists.append(sum((t.transform(questions) @ m.T).toarray() for t, m in self.by_words))
        if not lists:
            return [list(range(min(k, len(self.texts)))) for _ in questions]
        tops = [np.argsort(-s, axis=1, kind="stable")[:, :k] for s in lists]
        return [list(dict.fromkeys(int(i) for pair in zip(*(t[row] for t in tops)) for i in pair))[:k]
                for row in range(len(questions))]


# ---- the prompt ------------------------------------------------------------------------------
class Recipe:
    def __init__(self, pool: list[Example], instruction: Optional[str] = None, k: int = NEAREST,
                 vectors: Optional[np.ndarray] = None, meaning: bool | str = True) -> None:
        self.pool = [e for e in pool if e.has_answer and len(_turns(e.messages)) == 2][:MAX_POOL]
        self.instruction = instruction if instruction is not None else form([e.answer for e in pool if e.has_answer])
        self.k = min(k, len(self.pool))
        self.similar = Similar([question_of(e) for e in self.pool], vectors, meaning) if self.k else None

    def nearest(self, questions: list[Example]) -> list[list[Example]]:
        """Each question's most similar examples, the most similar first."""
        if not self.similar:
            return [[] for _ in questions]
        return [[self.pool[i] for i in row] for row in self.similar.order([question_of(e) for e in questions], self.k)]

    def plan(self, questions: list[Example]) -> Optional[dict[str, Any]]:
        """What a training job needs to build the prompts itself, without an embedding model."""
        if not self.instruction and not self.k:
            return None                                    # no answers to learn from
        return {"instruction": self.instruction, "near": {e.index: n for e, n in zip(questions, self.nearest(questions))}}

    def prompts(self, questions: list[Example], fits: Callable[[list[dict]], bool]) -> list[list[dict[str, str]]]:
        """The conversation to send for each question."""
        return [prompt(e.context, self.instruction, near, fits) for e, near in zip(questions, self.nearest(questions))]

    # ---- to a folder and back -------------------------------------------------------------------
    def save(self, folder: Path) -> dict[str, Any]:
        """The examples, and what `open` needs besides them."""
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / EXAMPLES, "w", encoding="utf-8") as fh:
            for e in self.pool:
                fh.write(json.dumps({"row": e.index, "messages": _turns(e.messages)}, ensure_ascii=False) + "\n")
        embedder = None
        if self.similar and self.similar.vectors is not None:
            np.save(folder / VECTORS, self.similar.vectors.astype("float16"))
            embedder = self.similar.encode.model
        return {"instruction": self.instruction, "examples_per_question": self.k, "embedder": embedder}

    @classmethod
    def open(cls, folder: Path, info: dict[str, Any]) -> "Recipe":
        with open(folder / EXAMPLES, encoding="utf-8") as fh:
            pool = [Example(r["messages"], {}, r["row"]) for r in map(json.loads, fh)]
        path = folder / VECTORS
        vectors = np.load(path, allow_pickle=False) if path.exists() else None
        return cls(pool, info["instruction"], info["examples_per_question"], vectors, info.get("embedder") or False)


def prompt(context: list[dict], instruction: str, near: list[Example], fits: Callable[[list[dict]], bool]
           ) -> list[dict[str, str]]:
    """The instruction, the similar examples as earlier turns, the question. What does not fit
    loses its least similar examples first. The most similar one stands last, next to the question."""
    own = context[0]["content"] if context and context[0]["role"] == "system" else ""
    text = " ".join(t for t in (own.strip(), instruction) if t)
    head = [{"role": "system", "content": text}] if text else []
    for n in range(len(near), 0, -1):
        longer = head + [m for e in near[:n][::-1] for m in _turns(e.messages)] + _turns(context)
        if fits(longer):
            return longer
    return head + _turns(context)


def _turns(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m["role"] != "system"]
