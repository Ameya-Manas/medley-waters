"""Built-in evaluation and side-by-side comparison (SPEC Q-15, Q-19, Q-20).

1. **Test questions** are generated from the corpus: a sample of chunks spread across
   documents, and for each one a question *and its reference answer*, written by the LLM
   (with the extractive provider, a sentence of the chunk is both). They are saved in
   ``eval_questions.jsonl`` and reused until the documents change, so scores stay
   comparable across settings. ``question_file`` reuses another index's questions, so
   two indexes (e.g. with and without contextual retrieval) answer the same questions.
2. **Retrieval** (no LLM needed): is the question's source chunk among the top k?
   ``recall@1``, ``recall@k``, mean reciprocal rank (MRR) and ``doc_recall@k``.
3. **Answers** (with a generative LLM). Each question goes through the full ``ask``
   pipeline as configured (mode, reranker, corrective, ...), then an LLM judges it, in the
   spirit of RAGAS:

   - ``context_precision``: are the passages the LLM was given relevant, with the
     relevant ones ranked first? Average precision of the judge's relevant/not labels.
   - ``context_recall``: share of the reference answer's sentences that the passages
     support (could the right answer be written from what was retrieved?).
   - ``faithfulness``: share of the answer's sentences that the passages support
     (is the answer grounded, whatever its citations say?).
   - ``answer_relevance``: the judge writes three questions the answer would reply to;
     the score is their mean cosine similarity to the real question (an evasive or
     off-topic answer scores low).
   - ``correctness``: LLM-as-judge, 1-5 against the reference answer, scaled to 0..1.
   - ``answered``: share of questions not refused.

   Cost and speed of the pipeline are reported too: seconds, LLM calls and tokens per
   answer (judge calls are counted apart).

Every run is saved as ``<index>/evals/<name>.json`` with its settings, so
``mw rag compare A B`` can show two runs side by side: each metric, the difference,
per-question wins and losses, and which settings differ.

``mw rag eval --min-recall 0.8 --min-faithfulness 0.9`` exits with code 2 when a score
is below its bar, so the evaluation works as a check in scripts and CI.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

from . import trace
from .chunking import count_tokens
from .prompts import CORRECTNESS_SYSTEM, GRADE_SYSTEM, QA_SYSTEM, RELEVANCE_SYSTEM
from .storage import atomic_write_text
from .verify import is_claim, llm_verify, split_sentences, strip_citations

log = logging.getLogger("medley_waters")

ANSWER_METRICS = ("context_precision", "context_recall", "faithfulness", "answer_relevance", "correctness")
METRICS = ("retrieval",) + ANSWER_METRICS
QUESTIONS_FORMAT = 2  # 2: questions carry a reference answer


def _first_line(text: str) -> str:
    for line in text.strip().splitlines():
        line = line.strip().strip('"').strip()
        if line:
            return re.sub(r"^(question|q)\s*[:.-]\s*", "", line, flags=re.I)
    return ""


def _json_obj(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def _parse_qa(text: str) -> tuple[str, Optional[str]]:
    d = _json_obj(text)
    if d and d.get("question"):
        ans = d.get("answer")
        return str(d["question"]).strip(), (str(ans).strip() if ans else None)
    return _first_line(text), None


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
            gen = llm.generate(QA_SYSTEM, [{"role": "user", "content": f"Passage:\n{c.text}"}],
                               max_tokens=200, purpose="eval-question")
            q, ref = _parse_qa(gen.text)
        else:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", c.text) if len(s.split()) >= 5]
            q = rng.choice(sents) if sents else c.text[:200]
            ref = q
        if q:
            out.append({"question": q, "reference": ref, "chunk_id": c.chunk_id, "doc_id": c.doc_id})
        if progress and i % 10 == 0:
            progress(f"{i}/{len(picked)} questions written")
    return out


def read_questions(path: str | Path) -> list[dict]:
    path = Path(path)
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_or_generate(rag, n: int, regenerate: bool = False, seed: int = 0, progress=None) -> list[dict]:
    path = Path(rag.index.folder) / "eval_questions.jsonl"
    fp = rag.index.fingerprint
    if path.exists() and not regenerate:
        rows = read_questions(path)
        if (rows and rows[0].get("fingerprint") == fp and len(rows) >= n
                and (rows[0].get("format") == QUESTIONS_FORMAT or not rag.llm.generative)):
            return rows[:n]
    rows = generate_questions(rag, n, seed, progress)
    for r in rows:
        r["fingerprint"] = fp
        r["generated_by"] = rag.llm.name
        r["format"] = QUESTIONS_FORMAT
    atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows


# ---- judges ------------------------------------------------------------------------------------
def _average_precision(relevant: list[bool]) -> float:
    hits, total = 0, 0.0
    for k, rel in enumerate(relevant, start=1):
        if rel:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def context_precision(rag, question: str, reference: Optional[str], passages: list[str]) -> Optional[float]:
    if not passages:
        return 0.0
    ref = f"\nA correct answer: {reference}" if reference else ""
    numbered = "\n\n".join(f"[{n}] {p.strip()}" for n, p in enumerate(passages, start=1))
    gen = rag.llm.generate(GRADE_SYSTEM, [{"role": "user", "content":
                           f"Question: {question}{ref}\n\nPassages:\n\n{numbered}"}],
                           max_tokens=64, purpose="judge-context-precision")
    from .pipeline import _parse_relevant

    rel = _parse_relevant(gen.text, len(passages))
    if rel is None:
        return None
    return _average_precision([n in rel for n in range(1, len(passages) + 1)])


def _support_share(rag, text: str, passages: list[str], purpose: str) -> Optional[float]:
    sents = [s for s in split_sentences(text) if is_claim(s)] or ([text] if text.strip() else [])
    if not sents or not passages:
        return None if not sents else 0.0
    numbered = {n: p for n, p in enumerate(passages, start=1)}
    verdicts = llm_verify(rag.llm, [strip_citations(s) for s in sents], [sorted(numbered)] * len(sents),
                          numbered, purpose=purpose)
    known = [v for v in verdicts if v is not None]
    return sum(known) / len(known) if known else None


def answer_relevance(rag, question: str, answer: str) -> Optional[float]:
    gen = rag.llm.generate(RELEVANCE_SYSTEM, [{"role": "user", "content": f"Answer:\n{answer}"}],
                           max_tokens=160, purpose="judge-answer-relevance")
    qs = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", l).strip() for l in gen.text.splitlines()]
    qs = [q for q in qs if len(q.split()) >= 3][:3]
    if not qs:
        return None
    emb = rag.index.embedder
    qv = np.asarray(emb.encode_queries([question]), dtype=np.float32)
    gv = np.asarray(emb.encode_queries(qs), dtype=np.float32)
    qv /= np.linalg.norm(qv, axis=1, keepdims=True) + 1e-12
    gv /= np.linalg.norm(gv, axis=1, keepdims=True) + 1e-12
    return float(np.clip((gv @ qv[0]).mean(), 0.0, 1.0))


def correctness(rag, question: str, reference: Optional[str], answer: str) -> Optional[tuple[float, str]]:
    if not reference:
        return None
    gen = rag.llm.generate(CORRECTNESS_SYSTEM, [{"role": "user", "content":
                           f"Question: {question}\nReference answer: {reference}\nAnswer to grade: {answer}"}],
                           max_tokens=120, purpose="judge-correctness")
    d = _json_obj(gen.text)
    score = None
    if d is not None:
        try:
            score = float(d.get("score"))
        except (TypeError, ValueError):
            score = None
    if score is None:
        m = re.search(r"\b([1-5])\b", gen.text)
        score = float(m.group(1)) if m else None
    if score is None:
        return None
    score = min(5.0, max(1.0, score))
    return (score - 1.0) / 4.0, str((d or {}).get("reason", ""))


# ---- the run ----------------------------------------------------------------------------------
def _settings(rag) -> dict[str, Any]:
    c = rag.config
    out = {name: dataclasses.asdict(getattr(c, name))
           for name in ("retrieval", "llm", "agent", "citations")}
    out["index"] = c.index_signature()
    out["llm"]["resolved"] = rag.llm.name
    return out


def _mean(xs: Iterable[Optional[float]]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def evaluate(rag, n_questions: int = 30, answers: bool = True, regenerate: bool = False,
             seed: int = 0, progress: Optional[Callable[[str], None]] = None,
             metrics: Optional[Iterable[str]] = None, name: Optional[str] = None,
             question_file: Optional[str] = None) -> dict[str, Any]:
    from .pipeline import NOT_FOUND, _is_insufficient

    say = progress or (lambda m: None)
    wanted = set(metrics or METRICS)
    unknown = wanted - set(METRICS)
    if unknown:
        raise ValueError(f"Unknown metrics {sorted(unknown)}; choose from {', '.join(METRICS)}")
    k = rag.config.retrieval.top_k
    with trace.suspended():
        if question_file:
            questions = read_questions(question_file)[:n_questions]
        else:
            questions = load_or_generate(rag, n_questions, regenerate, seed, say)
    if not questions:
        raise ValueError("The index has no chunks to evaluate")
    llm = rag.llm
    do_answers = answers and llm.generative and bool(wanted & set(ANSWER_METRICS))
    missing = sum(1 for q in questions if rag.index.chunk(q["chunk_id"]) is None)
    if missing:
        log.warning("%d of %d questions point at chunks this index does not have (different "
                    "chunking?): their retrieval rank counts as a miss", missing, len(questions))
    rows = []
    r1 = rk = drk = 0
    mrr = 0.0
    answer_cost = {"seconds": 0.0, "calls": 0, "input_tokens": 0, "output_tokens": 0}
    start_usage = llm.usage()
    with trace.suspended():
        for i, q in enumerate(questions, start=1):
            row: dict[str, Any] = {"question": q["question"], "reference": q.get("reference"),
                                   "source_chunk": q["chunk_id"]}
            if "retrieval" in wanted or not do_answers:
                res = rag.retriever.search(q["question"], k)
                src = rag.index.chunk(q["chunk_id"])
                src_page = src.meta.get("page") if src is not None else None
                # a page result (Q-31) counts when it is the page the question came from
                ids = [q["chunk_id"] if (h.is_page and h.doc_id == q["doc_id"] and src_page is not None
                                         and h.meta.get("page") == src_page) else h.chunk_id
                       for h in res.hits]
                rank = ids.index(q["chunk_id"]) + 1 if q["chunk_id"] in ids else None
                r1 += rank == 1
                rk += rank is not None
                drk += any(h.doc_id == q["doc_id"] for h in res.hits)
                mrr += 1.0 / rank if rank else 0.0
                row.update({"rank": rank, "confidence": res.confidence})
            if do_answers:
                before = llm.usage()
                t0 = time.time()
                out = rag.ask(q["question"], use_cache=False, remember=False, session="__eval__")
                dt = time.time() - t0
                after = llm.usage()
                for key in ("calls", "input_tokens", "output_tokens"):
                    answer_cost[key] += after[key] - before[key]
                answer_cost["seconds"] += dt
                answer = out["answer"]
                ok = not _is_insufficient(answer) and not answer.startswith(NOT_FOUND)
                passages = []
                for s in out.get("sources", []):
                    ch = rag.index.chunk(s["chunk_id"])
                    passages.append(ch.text if ch is not None else s["text"])
                row.update({"answer": answer, "answered": ok, "mode_used": out.get("mode_used"),
                            "seconds": round(dt, 3), "llm_calls": after["calls"] - before["calls"],
                            "passages": [s["chunk_id"] for s in out.get("sources", [])],
                            "source_given": q["chunk_id"] in [s["chunk_id"] for s in out.get("sources", [])]})
                if out.get("verification"):
                    row["citation_support"] = out["verification"].get("supported_share")
                ref = q.get("reference")
                if "context_precision" in wanted:
                    row["context_precision"] = context_precision(rag, q["question"], ref, passages)
                if "context_recall" in wanted and ref:
                    row["context_recall"] = _support_share(rag, ref, passages, "judge-context-recall")
                if "faithfulness" in wanted:
                    row["faithfulness"] = _support_share(rag, answer, passages, "judge-faithfulness") if ok else None
                if "answer_relevance" in wanted:
                    row["answer_relevance"] = answer_relevance(rag, q["question"], answer) if ok else 0.0
                if "correctness" in wanted:
                    c = correctness(rag, q["question"], ref, answer)
                    if c is not None:
                        row["correctness"], row["correctness_reason"] = c
            rows.append(row)
            if i % 5 == 0 or i == len(questions):
                say(f"{i}/{len(questions)} questions scored")
    n = len(questions)
    report: dict[str, Any] = {
        "name": name or time.strftime("run-%Y%m%d-%H%M%S"), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "questions": n, "k": k, "llm": llm.name, "fingerprint": rag.index.fingerprint,
        "metrics": sorted(wanted), "settings": _settings(rag),
        "question_file": str(question_file) if question_file else None}
    if "retrieval" in wanted or not do_answers:
        report.update({"recall@1": round(r1 / n, 4), f"recall@{k}": round(rk / n, 4),
                       "recall@k": round(rk / n, 4), "mrr": round(mrr / n, 4),
                       f"doc_recall@{k}": round(drk / n, 4), "doc_recall@k": round(drk / n, 4)})
    for m in ANSWER_METRICS:
        report[m] = _mean(r.get(m) for r in rows) if do_answers and m in wanted else None
    report["answered"] = round(sum(bool(r.get("answered")) for r in rows) / n, 4) if do_answers else None
    if do_answers:
        report["citation_support"] = _mean(r.get("citation_support") for r in rows)
        total = llm.usage()
        report["cost"] = {
            "answer_seconds_mean": round(answer_cost["seconds"] / n, 3),
            "answer_llm_calls_mean": round(answer_cost["calls"] / n, 2),
            "answer_input_tokens_mean": round(answer_cost["input_tokens"] / n, 1),
            "answer_output_tokens_mean": round(answer_cost["output_tokens"] / n, 1)}
        report["cost"]["judge_llm_calls"] = total["calls"] - start_usage["calls"] - answer_cost["calls"]
    report["details"] = rows
    folder = Path(rag.index.folder)
    text = json.dumps(report, ensure_ascii=False, indent=1, default=str)
    atomic_write_text(folder / "eval_report.json", text)
    safe = re.sub(r"[^\w.-]+", "_", report["name"])
    atomic_write_text(folder / "evals" / f"{safe}.json", text)
    report["path"] = str(folder / "evals" / f"{safe}.json")
    return report


# ---- comparing two runs (Q-20) ------------------------------------------------------------------
COMPARE_KEYS = ("recall@1", "recall@k", "mrr", "doc_recall@k", "context_precision", "context_recall",
                "faithfulness", "answer_relevance", "correctness", "answered", "citation_support")
COST_KEYS = ("answer_seconds_mean", "answer_llm_calls_mean", "answer_input_tokens_mean",
             "answer_output_tokens_mean")


def load_run(ref: str, index_folder: Optional[str] = None) -> dict[str, Any]:
    """A saved run: a path to its JSON, or a run name in ``<index>/evals``."""
    p = Path(ref)
    if p.suffix == ".json" and p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    if index_folder:
        q = Path(index_folder) / "evals" / f"{re.sub(r'[^\w.-]+', '_', ref)}.json"
        if q.exists():
            return json.loads(q.read_text(encoding="utf-8"))
        runs = sorted((Path(index_folder) / "evals").glob("*.json"))
        names = ", ".join(r.stem for r in runs) or "none yet"
        raise FileNotFoundError(f"No eval run {ref!r} in {Path(index_folder) / 'evals'} (runs: {names})")
    raise FileNotFoundError(f"No eval run {ref!r}")


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def compare(a: dict, b: dict) -> dict[str, Any]:
    """Two runs side by side: metrics, cost, per-question wins, and the settings that differ."""
    rows = []
    for key in COMPARE_KEYS:
        va, vb = a.get(key), b.get(key)
        if va is None and vb is None:
            continue
        rows.append({"metric": key, "a": va, "b": vb,
                     "delta": None if va is None or vb is None else round(vb - va, 4)})
    cost = []
    for key in COST_KEYS:
        va, vb = (a.get("cost") or {}).get(key), (b.get("cost") or {}).get(key)
        if va is not None or vb is not None:
            cost.append({"metric": key, "a": va, "b": vb,
                         "delta": None if va is None or vb is None else round(vb - va, 3)})
    def key(d):  # the same question can come from two chunks
        return f"{d['question']}|{d.get('source_chunk')}"

    da = {key(d): d for d in a.get("details", [])}
    db = {key(d): d for d in b.get("details", [])}
    common = [q for q in da if q in db]
    per_q: dict[str, dict[str, int]] = {}
    for key in ("faithfulness", "correctness", "context_precision", "context_recall", "answer_relevance"):
        w = {"a_better": 0, "b_better": 0, "same": 0}
        for q in common:
            x, y = da[q].get(key), db[q].get(key)
            if x is None or y is None:
                continue
            w["a_better" if x > y + 1e-9 else "b_better" if y > x + 1e-9 else "same"] += 1
        if sum(w.values()):
            per_q[key] = w
    w = {"a_better": 0, "b_better": 0, "same": 0}  # retrieval rank: lower is better, miss = worst
    for q in common:
        x, y = da[q].get("rank", -1), db[q].get("rank", -1)
        if x == -1 or y == -1:
            continue
        x, y = x or 10 ** 6, y or 10 ** 6
        w["a_better" if x < y else "b_better" if y < x else "same"] += 1
    if sum(w.values()):
        per_q["retrieval_rank"] = w
    fa, fb = _flatten(a.get("settings", {})), _flatten(b.get("settings", {}))
    diff = {k: {"a": fa.get(k), "b": fb.get(k)} for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}
    return {"a": a.get("name"), "b": b.get("name"), "questions_in_common": len(common),
            "questions": [len(da), len(db)], "metrics": rows, "cost": cost, "per_question": per_q,
            "settings_diff": diff}


def render_comparison(c: dict[str, Any]) -> str:
    def fmt(v, digits=3):
        return "-" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))

    a, b = str(c["a"]), str(c["b"])
    w = max(12, len(a), len(b))
    lines = [f"A = {a}   B = {b}   ({c['questions_in_common']} questions in common)", "",
             f"{'metric':<22}{'A':>{w}}{'B':>{w}}{'B - A':>10}"]
    for r in c["metrics"]:
        d = r["delta"]
        lines.append(f"{r['metric']:<22}{fmt(r['a']):>{w}}{fmt(r['b']):>{w}}"
                     f"{('-' if d is None else f'{d:+.3f}'):>10}")
    if c["cost"]:
        lines.append("")
        for r in c["cost"]:
            d = r["delta"]
            lines.append(f"{r['metric']:<26}{fmt(r['a'], 2):>{w}}{fmt(r['b'], 2):>{w}}"
                         f"{('-' if d is None else f'{d:+.2f}'):>10}")
    if c["per_question"]:
        lines.append("")
        lines.append("per question:  A better / B better / same")
        for k, v in c["per_question"].items():
            lines.append(f"  {k:<20}{v['a_better']:>4} / {v['b_better']:>3} / {v['same']:>3}")
    if c["settings_diff"]:
        lines.append("")
        lines.append("settings that differ:")
        for k, v in list(c["settings_diff"].items())[:20]:
            lines.append(f"  {k}: {v['a']!r} -> {v['b']!r}")
    return "\n".join(lines)
