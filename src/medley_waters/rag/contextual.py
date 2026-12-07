"""Contextual retrieval (SPEC Q-21), after Anthropic's "Introducing Contextual Retrieval" (2024).

A chunk cut out of a document often loses what it is about: "Revenue grew 3% over the
previous quarter" does not say which company or which quarter. Before indexing, an LLM
reads the document and the chunk and writes one or two sentences that situate the
chunk ("This chunk is from ACME's Q2 2023 report, on revenue."). That context is put in
front of the chunk for BM25, the embedder and the reranker, so a question that names
the company now matches. The answering LLM still reads the bare chunk.

Cost: one LLM call per chunk, at indexing time only. Contexts are cached in
``contexts.json`` in the index folder (keyed by LLM, document content and chunk text),
so re-indexing only writes contexts for new or changed chunks. With Claude the document
is sent as a cached prompt prefix, so every chunk after the first reads it at a tenth of
the price. Long documents are shown as a window of ``max_doc_tokens`` around the chunk,
always starting with the document's opening.
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
import time
from pathlib import Path
from typing import Callable, Optional

from .chunking import Chunk, count_tokens
from .storage import atomic_write_json, read_json, text_sha

log = logging.getLogger("medley_waters")

CONTEXT_SYSTEM = "You write short search context for passages of a document."
# The wording of the prompt published with the technique.
CONTEXT_PROMPT = """Here is the chunk we want to situate within the whole document
<chunk>
{chunk}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk. Answer only with the succinct context and nothing else."""


def _doc_window(doc_chunks: list[Chunk], pos: int, budget: int) -> str:
    """The document's text (its chunks joined), or a window of ``budget`` tokens around
    chunk ``pos`` that always keeps the opening chunk (title, introduction)."""
    sizes = [count_tokens(c.text) for c in doc_chunks]
    if sum(sizes) <= budget:
        return "\n\n".join(c.text for c in doc_chunks)
    keep = {0, pos}
    used = sizes[0] + (sizes[pos] if pos else 0)
    left, right = pos - 1, pos + 1
    while left > 0 or right < len(doc_chunks):
        grew = False
        for j in (right, left):
            if 0 < j < len(doc_chunks) and j not in keep and used + sizes[j] <= budget:
                keep.add(j)
                used += sizes[j]
                grew = True
        left, right = left - 1, right + 1
        if not grew and used >= budget * 0.9:
            break
    parts, prev = [], None
    for j in sorted(keep):
        if prev is not None and j != prev + 1:
            parts.append("[...]")
        parts.append(doc_chunks[j].text)
        prev = j
    return "\n\n".join(parts)


def _clean(text: str, max_tokens: int) -> str:
    text = " ".join(text.strip().strip('"').split())
    for lead in ("Context:", "context:", "Here is the context:", "Succinct context:"):
        if text.startswith(lead):
            text = text[len(lead):].strip()
    words = text.split()
    if count_tokens(text) > max_tokens:  # keep whole words up to the budget
        out, n = [], 0
        for w in words:
            n += count_tokens(w)
            if n > max_tokens:
                break
            out.append(w)
        text = " ".join(out)
    return text


def contextualize(chunks: list[Chunk], doc_shas: dict[str, str], config, folder: Path,
                  progress: Optional[Callable[[str], None]] = None, llm=None) -> dict:
    """Give every chunk that needs one a ``meta["context"]``, in place. Returns a report."""
    from .llm import make_llm, traced

    say = progress or (lambda m: None)
    cc = config.contextual
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    todo = [c for c in chunks if "context" not in (c.meta or {})
            and not (cc.skip_rows and ("row" in c.meta or "rows" in c.meta))]
    report = {"chunks": len(todo), "generated": 0, "cached": 0, "failed": 0}
    if not todo:
        return report
    llm = traced(llm or make_llm(config.contextual_llm_config(), config.embedding.device))
    if not llm.generative:
        raise ValueError("Contextual retrieval needs a generative LLM; set contextual.provider or "
                         "--contextual-llm (e.g. ollama, anthropic, hf)")
    path = Path(folder) / "contexts.json"
    cache: dict[str, str] = read_json(path, {}) or {}
    pos = {c.chunk_id: i for doc in by_doc.values() for i, c in enumerate(doc)}

    def key(c: Chunk) -> str:
        return text_sha(f"{llm.name}|{doc_shas.get(c.doc_id, c.doc_id)}|{c.chunk_id}|{c.text}")

    need = []
    for c in todo:
        k = key(c)
        if k in cache:
            c.meta["context"] = cache[k]
            report["cached"] += 1
        else:
            need.append((c, k))
    if not need:
        return report
    say(f"Contextual retrieval: writing context for {len(need)} chunks with {llm.name} "
        f"({report['cached']} reused)")
    t0 = time.time()

    def one(item):
        c, k = item
        doc = by_doc[c.doc_id]
        window = _doc_window(doc, pos[c.chunk_id], cc.max_doc_tokens)
        gen = llm.generate(CONTEXT_SYSTEM, [{"role": "user", "content": CONTEXT_PROMPT.format(chunk=c.text)}],
                           max_tokens=cc.max_context_tokens * 2, purpose="contextualize",
                           cached_prefix=f"<document>\n{window}\n</document>")
        return c, k, _clean(gen.text, cc.max_context_tokens)

    workers = 1 if llm.provider == "hf" else max(1, cc.workers)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, item) for item in need]
        for fut in cf.as_completed(futures):
            try:
                c, k, ctx = fut.result()
            except Exception as exc:  # one failed call should not lose the whole index
                report["failed"] += 1
                log.warning("Could not write a chunk context: %s", exc)
                continue
            if ctx:
                c.meta["context"] = ctx
                cache[k] = ctx
                report["generated"] += 1
            done += 1
            if done % 25 == 0:
                say(f"  {done}/{len(need)} contexts written")
                atomic_write_json(path, cache)
    atomic_write_json(path, cache)
    report.update({"llm": llm.name, "seconds": round(time.time() - t0, 2), **{
        k: v for k, v in llm.usage().items() if k in ("input_tokens", "output_tokens")}})
    return report
