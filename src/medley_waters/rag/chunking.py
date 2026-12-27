"""Splitting sections into chunks (SPEC Q-5).

Sizes are counted in *tokens*, estimated as words plus punctuation marks. That needs no
tokenizer download and behaves the same for every embedding model. A model's own tokens
(pieces of words) are more: about 1.1 to 1.3 per token here in English texts. The usual
250-token chunks fit in a model that reads 512 of them; of 500-token chunks up to half do not.

Strategies:
- ``recursive`` (default): split on paragraphs, then lines, sentences, clauses and words,
  only as far down as needed, then pack neighbouring pieces up to ``chunk_size`` with
  ``chunk_overlap`` tokens repeated between consecutive chunks;
- ``fixed``: windows of exactly ``chunk_size`` tokens (whitespace-joined words);
- ``page``: one chunk per section (PDF page, CSV row), split only if over the size;
- ``none``: one chunk per section, never split (long sections are cut by the embedder).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .config import ChunkingConfig
from .loaders import Document

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_HEADING = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (BM25 and lexical checks)."""
    return [t.lower() for t in re.findall(r"\w+", text, re.UNICODE)]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


def search_text(chunk: "Chunk") -> str:
    """What BM25, the embedder and the reranker see: the chunk, after its titles (Q-46) and its
    contextual retrieval context (Q-21) when it has them. The answering LLM reads the bare chunk."""
    meta = chunk.meta or {}
    return "\n\n".join([*(meta[k] for k in ("lead", "context") if meta.get(k)), chunk.text])


def _split(text: str, separators: list[str], size: int) -> list[str]:
    """Pieces of at most ``size`` tokens, cut at the coarsest separator that works."""
    if count_tokens(text) <= size:
        return [text]
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        parts = text.split(sep)
        if sep.startswith("\n#"):  # keep the heading with the text below it
            pieces = [parts[0]] + [sep.lstrip("\n") + p for p in parts[1:]]
            pieces = [p + "\n" if i < len(pieces) - 1 else p for i, p in enumerate(pieces)]
        else:
            pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
        out: list[str] = []
        for piece in pieces:
            if not piece.strip():
                continue
            if count_tokens(piece) > size:
                out.extend(_split(piece, separators[i + 1:], size))
            else:
                out.append(piece)
        return out
    return _fixed(text, size, 0)  # no separator left: hard cut on words


def _fixed(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    # A word may hold several tokens ("U.S."), so step by words but size by tokens.
    out, start = [], 0
    while start < len(words):
        end, n = start, 0
        while end < len(words) and (n + count_tokens(words[end]) <= size or end == start):
            n += count_tokens(words[end])
            end += 1
        out.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        back, m = end, 0
        while back > start + 1 and m + count_tokens(words[back - 1]) <= overlap:
            m += count_tokens(words[back - 1])
            back -= 1
        start = back if overlap else end
    return out


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    window: list[str] = []
    n = 0
    for piece in pieces:
        t = count_tokens(piece)
        if window and n + t > size:
            chunks.append("".join(window).strip())
            # keep a tail of the window as overlap
            while window and (n > overlap or n + t > size):
                n -= count_tokens(window[0])
                window.pop(0)
        window.append(piece)
        n += t
    if window:
        tail = "".join(window).strip()
        if tail and (not chunks or tail not in chunks[-1]):
            chunks.append(tail)
    return [c for c in chunks if c]


def split_text(text: str, cfg: ChunkingConfig) -> list[str]:
    if cfg.strategy == "none":
        return [text]
    if cfg.strategy == "fixed":
        return _fixed(text, cfg.chunk_size, cfg.chunk_overlap)
    if cfg.strategy == "page" and count_tokens(text) <= cfg.chunk_size:
        return [text]
    pieces = _split(text, list(cfg.separators), cfg.chunk_size)
    return _merge(pieces, cfg.chunk_size, cfg.chunk_overlap)


def _heading_at(text: str, pos: int) -> str:
    last = ""
    for m in _HEADING.finditer(text):
        if m.start() > pos:
            break
        last = m.group(2).strip()
    return last


def _lead(title: str, heading: str, text: str) -> str:
    """Title and heading, without those that the chunk begins with anyway."""
    begin = text[:300].lower()
    return "\n".join(dict.fromkeys(t for t in (title.strip(), heading) if t and t.lower() not in begin))


def chunk_document(doc: Document, cfg: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s_idx, section in enumerate(doc.sections):
        cursor = 0
        for piece in split_text(section.text, cfg):
            found = section.text.find(piece[:80], cursor)
            pos = found if found >= 0 else cursor
            cursor = max(cursor, pos)
            meta = {"source": doc.path, "title": doc.title, **section.meta}
            heading = _heading_at(section.text, pos)
            if heading:
                meta["heading"] = heading
            if cfg.titles and (lead := _lead(doc.title, heading, piece)):
                meta["lead"] = lead
            chunk_id = f"{doc.doc_id}#{s_idx}:{len(chunks)}"
            chunks.append(Chunk(chunk_id=chunk_id, doc_id=doc.doc_id, text=piece, meta=meta))
    return chunks
