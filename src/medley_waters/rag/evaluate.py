"""Built-in evaluation (SPEC Q-15).

1. Test questions are generated from the corpus: a sample of chunks, one question each,
   written by the LLM (or, with the extractive provider, a sentence of the chunk used as
   the query). They are saved in ``eval_questions.jsonl`` and reused until the documents
   change, so scores stay comparable across settings.
2. Retrieval: for each question, is its source chunk among the top k? ``recall@1``,
   ``recall@k``, mean reciprocal rank (MRR), and ``doc_recall@k`` (any chunk of the
   source document).
3. Answers (with a generative LLM): each question is answered in fast mode and an LLM
   judge counts the answer's claims that its sources support. ``faithfulness`` is the
   share of supported claims; ``answered`` the share of questions not refused.

``mw rag eval --min-recall 0.8 --min-faithfulness 0.9`` exits with code 2 when a score
is below its bar, so the evaluation works as a check in scripts and CI.
"""
from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Callable, Optional

from .chunking import count_tokens
from .prompts import JUDGE_SYSTEM, QUESTION_SYSTEM, format_sources
from .storage import atomic_write_text

log = logging.getLogger("medley_waters")


def _first_line(text: str) -> str:
    for line in text.strip().splitlines():
        line = line.strip().strip('"').strip()
        if line:
            return re.sub(r"^(question|q)\s*[:.-]\s*", "", line, flags=re.I)
    return ""


def generate_questions(rag, n: int = 30, seed: int = 0, progress: Optional[Callable] = None) -> list[dict]:
    # prefer chunks with enough text to ask about; fill up with shorter ones if needed
    long = [c for c in rag.index.chunks if count_tokens(c.text) >= 25]
    long_ids = {c.chunk_id for c in long}
    chunks = long if len(long) >= n else long + [c for c in rag.index.chunks if c.chunk_id not in long_ids]
    rng = random.Random(seed)
    # spread over documents first, then fill
    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    picked = []
    pools = [rng.sample(v, len(v)) for v in by_doc.values()]
    rng.shuffle(pools)
    while len(picked) < min(n, len(chunks)):
        for pool in pools:
            if pool and len(picked) < n:
                picked.append(pool.pop())
    out = []
    llm = rag.llm
    for i, c in enumerate(picked, start=1):
        if llm.generative:
            gen = llm.generate(QUESTION_SYSTEM, [{"role": "user", "content": f"Passage:\n{c.text}"}],
                               max_tokens=128)
            q = _first_line(gen.text)
        else:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", c.text) if len(s.split()) >= 5]
            q = rng.choice(sents) if sents else c.text[:200]
        if q:
            out.append({"question": q, "chunk_id": c.chunk_id, "doc_id": c.doc_id})
        if progress and i % 10 == 0:
            progress(f"{i}/{len(picked)} questions written")
    return out


def load_or_generate(rag, n: int, regenerate: bool = False, seed: int = 0, progress=None) -> list[dict]:
    path = Path(rag.index.folder) / "eval_questions.jsonl"
    fp = rag.index.fingerprint
    if path.exists() and not regenerate:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if rows and rows[0].get("fingerprint") == fp and len(rows) >= n:
            return rows[:n]
    rows = generate_questions(rag, n, seed, progress)
    for r in rows:
        r["fingerprint"] = fp
        r["generated_by"] = rag.llm.name
    atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows


def _judge(rag, answer: str, hits) -> Optional[float]:
    gen = rag.llm.generate(JUDGE_SYSTEM, [{"role": "user", "content":
                           f"Sources:\n\n{format_sources(hits)}\n\nAnswer:\n{answer}"}], max_tokens=256)
    m = re.search(r"\{[^{}]*\}", gen.text)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        claims, supported = int(d.get("claims", 0)), int(d.get("supported", 0))
    except (ValueError, TypeError):
        return None
    if claims <= 0:
        return None
    return max(0.0, min(1.0, supported / claims))


def evaluate(rag, n_questions: int = 30, answers: bool = True, regenerate: bool = False,
             seed: int = 0, progress: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
    say = progress or (lambda m: None)
    k = rag.config.retrieval.top_k
    questions = load_or_generate(rag, n_questions, regenerate, seed, say)
    if not questions:
        raise ValueError("The index has no chunks to evaluate")
    r1 = rk = drk = 0
    mrr = 0.0
    rows = []
    judged: list[float] = []
    answered = 0
    from .pipeline import _is_insufficient, NOT_FOUND

    do_answers = answers and rag.llm.generative
    for i, q in enumerate(questions, start=1):
        res = rag.retriever.search(q["question"], k)
        ids = [h.chunk_id for h in res.hits]
        rank = ids.index(q["chunk_id"]) + 1 if q["chunk_id"] in ids else None
        r1 += rank == 1
        rk += rank is not None
        drk += any(h.doc_id == q["doc_id"] for h in res.hits)
        mrr += 1.0 / rank if rank else 0.0
        row = {"question": q["question"], "source_chunk": q["chunk_id"], "rank": rank,
               "confidence": res.confidence}
        if do_answers and res.hits:
            answer, _ = rag._fast_answer(q["question"], res.hits, [], [])
            ok = not _is_insufficient(answer) and not answer.startswith(NOT_FOUND)
            answered += ok
            f = _judge(rag, answer, res.hits) if ok else None
            if f is not None:
                judged.append(f)
            row.update({"answer": answer, "faithfulness": f})
        rows.append(row)
        if i % 10 == 0:
            say(f"{i}/{len(questions)} questions scored")
    n = len(questions)
    report = {"questions": n, "k": k, "recall@1": round(r1 / n, 4), f"recall@{k}": round(rk / n, 4),
              "recall@k": round(rk / n, 4), "mrr": round(mrr / n, 4), f"doc_recall@{k}": round(drk / n, 4),
              "faithfulness": round(sum(judged) / len(judged), 4) if judged else None,
              "answered": round(answered / n, 4) if do_answers else None,
              "llm": rag.llm.name, "fingerprint": rag.index.fingerprint, "details": rows}
    atomic_write_text(Path(rag.index.folder) / "eval_report.json",
                      json.dumps(report, ensure_ascii=False, indent=1, default=str))
    return report
