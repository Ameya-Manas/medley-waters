"""The RAG pipeline: search, then answer in fast, agent or auto mode (SPEC Q-11 .. Q-13, Q-18, Q-22, Q-23).

    rag = Rag.build(["./docs"])                  # or Rag.load("mw-rag-index")
    out = rag.ask("How long do refunds take?")   # mode auto: fast, escalating to agent
    out["answer"], out["sources"], out["mode_used"]

Modes:
- ``fast``: one hybrid search, one LLM call.
- ``agent``: the LLM runs a loop (search, read, judge, search again with new words or a
  narrower sub-question, then answer with citations), capped by ``agent.max_steps``
  searches and ``agent.max_total_tokens`` generated tokens.
- ``auto`` (default): fast first; switch to agent when the best passage's reranker score
  is below ``agent.escalate_below`` or the LLM says the passages are insufficient. The
  agent starts from what the first search found.
- ``full`` (Q-39): no search; the whole collection is given to the LLM as numbered
  sources (a cached prompt prefix with Claude). ``agent.long_context: auto`` makes auto
  mode use it whenever the collection fits in ``agent.long_context_tokens``.

The agent calls ``search`` and ``find_text`` (exact text, Q-38) as native tools when the
model supports them (Q-36), and with JSON replies otherwise. With ``agent.abstain``
(Q-40) a sufficient-context check follows the answer: if the sources are not enough,
auto mode searches more with the agent, and the final answer says what is missing
instead of guessing.

Optional steps (each measured by ``mw rag eval``):
- ``agent.corrective`` (Corrective RAG / Self-RAG, Q-22): the LLM grades every search
  result and drops irrelevant passages; when none is relevant it writes a new query and
  searches again; after answering, each sentence is checked against its sources and
  unsupported sentences are repaired.
- ``citations.verify`` (Q-23): each sentence is checked against the sources it cites and
  unsupported ones are flagged in ``result["claims"]``.

Page images (ColPali, Q-30..Q-32): when a search returns pages, the answer is written by
a model that can see them (``vision_llm``), with each page given as an image; a model that
cannot see images gets the page's text layer instead, and the result says so.

Every answer is traced (Q-18): ``result["trace_id"]`` names the file in
``<index>/traces`` that ``mw rag trace`` shows.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from . import trace
from .chunking import tokenize
from .config import DEFAULT_INDEX_DIR, RagConfig, load_yaml
from .index import RagIndex
from .llm import LLM, TracedLLM, choose_provider, make_llm, tool_schema, traced, vision_llm
from .memory import Memory
from .prompts import (AGENT_SYSTEM, AGENT_TOOLS_SYSTEM, ANSWER_REMINDER, ANSWER_SYSTEM, FIND_JSON_LINE,
                      FIND_TOOL_LINE, FORCE_ANSWER, FORCE_ANSWER_TOOLS, GRADE_SYSTEM, INSUFFICIENT,
                      REPAIR_SYSTEM, REQUERY_SYSTEM, REWRITE_SYSTEM, SUFFICIENT_SYSTEM, format_sources)
from .retrieval import Hit, Retriever, SearchResult
from .verify import NLIVerifier, cited_numbers, flagged, verify_answer

log = logging.getLogger("medley_waters")
MODES = ("auto", "fast", "agent", "full")
# Estimated LLM tokens per index token (words + punctuation, Q-5): subword tokenizers
# split rarer words, so the estimate leans high.
LLM_TOKENS_PER_TOKEN = 1.3
# Default long-context limits (Q-39), in estimated LLM tokens: the API models' windows
# are far larger, but every question pays for the whole prompt; local models read long
# prompts slowly, and on a CPU not at all.
LONG_CONTEXT_LIMITS = {"anthropic": 150_000, "openai": 100_000, "ollama": 8_000, "hf_gpu": 8_000, "hf_cpu": 0}
NOT_FOUND = "I couldn't find this in the documents."


_STOPWORDS = set("""a an and are as at be by can do does for from how i in is it its me my of on or
our that the their this to was we what when where which who why will with you your about after
before mean means tell""".split())


def _parse_action(text: str) -> Optional[dict]:
    """First JSON object in ``text`` that has an "action" (models wrap JSON in prose or fences)."""
    for m in re.finditer(r"\{", text):
        depth, in_str, esc = 0, False, False
        for j in range(m.start(), len(text)):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[m.start():j + 1])
                    except ValueError:
                        break
                    if isinstance(obj, dict) and "action" in obj:
                        return obj
                    break
    return None


_FOLLOW_UP = re.compile(
    r"\b(it|its|it's|that|this|these|those|they|them|their|he|him|his|she|her|there|then|"
    r"same|above|previous|former|latter|else|more|also|another|other|one)\b|^(and|but|so|what about|"
    r"how about|why|why not)\b", re.I)


def _looks_like_follow_up(question: str) -> bool:
    """Cheap check before asking the LLM to rewrite: references or a very short question."""
    return len(question.split()) <= 4 or bool(_FOLLOW_UP.search(question))


def _is_insufficient(text: str) -> bool:
    return text.strip().upper().startswith(INSUFFICIENT)


def _parse_sufficient(text: str) -> Optional[dict]:
    """{"sufficient": bool, "missing": str} from a judge reply; None if unreadable."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict) and "sufficient" in data:
                val = data["sufficient"]
                ok = val if isinstance(val, bool) else str(val).strip().lower() in ("true", "yes", "1")
                return {"sufficient": ok, "missing": str(data.get("missing") or "").strip()}
        except ValueError:
            pass
    low = (text or "").strip().lower()
    if re.search(r"\b(not sufficient|insufficient|false)\b", low):
        return {"sufficient": False, "missing": ""}
    if re.search(r"\b(sufficient|true)\b", low):
        return {"sufficient": True, "missing": ""}
    return None


def _cited(text: str) -> set[int]:
    return set(cited_numbers(text))


def _parse_relevant(text: str, n: int) -> Optional[list[int]]:
    """Passage numbers from a grader reply ({"relevant": [1, 3]}); None if unreadable."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            vals = data.get("relevant") if isinstance(data, dict) else None
            if isinstance(vals, list):
                return sorted({int(v) for v in vals if str(v).strip().isdigit() and 1 <= int(v) <= n})
        except (ValueError, TypeError):
            pass
    nums = [int(x) for x in re.findall(r"\d+", text)]
    if "none" in text.lower() and not nums:
        return []
    return sorted({v for v in nums if 1 <= v <= n}) if nums else None


class Rag:
    def __init__(self, index: RagIndex, llm: Optional[LLM] = None) -> None:
        self.index = index
        self.config: RagConfig = index.config
        self._llm = llm
        self._traced: Optional[TracedLLM] = None
        self._nli: Optional[NLIVerifier] = None
        self._vision: Any = False  # False: not chosen yet; None: no model can see images
        self.retriever = Retriever(index, self.config, llm_getter=lambda: self.llm)
        self.memory = Memory(index.folder / "cache.sqlite")
        self.last_report: Optional[dict] = None
        if self.config.cache.answers:  # drop answers cached for older document versions
            self.memory.purge_answers(keep_fingerprint=index.fingerprint)

    # ---- construction --------------------------------------------------------------------
    @classmethod
    def build(cls, documents: Optional[list[str] | str] = None, index_dir: str | os.PathLike = DEFAULT_INDEX_DIR,
              config: Optional[RagConfig | dict | str] = None, *, add: bool = False,
              progress: Optional[Callable[[str], None]] = None, llm: Optional[LLM] = None,
              **overrides) -> "Rag":
        """Index ``documents`` (files, folders, globs) into ``index_dir``, incrementally.

        ``config`` is a RagConfig, a nested dict, or a path to a rag.yaml. Keyword overrides
        use dotted names, e.g. ``**{"chunking.chunk_size": 300}``. Without ``documents``
        the paths stored in the index are re-synced. ``add=True`` keeps the stored paths
        and adds the new ones. ``llm`` is used for answering and, with contextual
        retrieval on, for writing chunk contexts (default: from the config).
        """
        cfg = cls._resolve_config(index_dir, config, overrides)
        if isinstance(documents, (str, os.PathLike)):
            documents = [str(documents)]
        if documents:
            given = [str(d) for d in documents]
            cfg.documents.paths = (list(dict.fromkeys(cfg.documents.paths + given)) if add else given)
        # stored as absolute paths, so later runs work from any folder (Q-3)
        cfg.documents.paths = [os.path.abspath(os.path.expanduser(p)) for p in cfg.documents.paths]
        index, report = RagIndex.build(index_dir, cfg, progress, llm=llm)
        rag = cls(index, llm)
        rag.last_report = report
        return rag

    @staticmethod
    def _resolve_config(index_dir, config, overrides) -> RagConfig:
        folder = Path(index_dir)
        if isinstance(config, RagConfig):
            cfg = config.copy()
        elif isinstance(config, dict):
            cfg = RagConfig.from_dict(config)
        elif config is not None:
            cfg = RagConfig.from_dict(load_yaml(config))
        elif (folder / "config.yaml").exists():
            cfg = RagConfig.from_dict(load_yaml(folder / "config.yaml"))
        else:
            cfg = RagConfig()
        if overrides:
            cfg.update(overrides)
        return cfg

    @classmethod
    def load(cls, index_dir: str | os.PathLike = DEFAULT_INDEX_DIR, llm: Optional[LLM] = None,
             **overrides) -> "Rag":
        """Open an index for asking. Overrides may change retrieval, LLM, agent, citation,
        tracing and cache settings (not chunking, the embedding model or contextual
        retrieval, which need re-indexing)."""
        return cls(RagIndex.load(index_dir, overrides or None), llm)

    def update(self, progress=None) -> dict:
        """Re-sync with the stored document paths (only changed files are processed)."""
        index, report = RagIndex.build(self.index.folder, self.config, progress, llm=self._llm)
        self.__init__(index, self._llm)
        self.last_report = report
        return report

    # ---- parts --------------------------------------------------------------------------
    @property
    def llm(self) -> TracedLLM:
        """The answering LLM, wrapped so every call is traced and counted."""
        if self._llm is None:
            self._llm = make_llm(self.config.llm, self.config.embedding.device)
        if self._traced is None or self._traced.inner is not self._llm:
            self._traced = traced(self._llm)
        return self._traced

    @property
    def vision(self) -> Optional[TracedLLM]:
        """The model that reads page images (Q-32), or None when none can."""
        if self._vision is False:
            v = vision_llm(self.config.llm, self.llm.inner, self.config.visual.device)
            self._vision = None if v is None else (self.llm if v is self.llm.inner else traced(v))
        return self._vision

    def _reader(self, hits: list[Hit]) -> tuple[TracedLLM, bool]:
        """(LLM that writes the answer, whether it is shown page images)."""
        if any(h.is_page for h in hits) and self.llm.generative and self.vision is not None:
            return self.vision, True
        return self.llm, False

    @staticmethod
    def _source_content(prefix: str, hits: list[Hit], suffix: str, images: bool, start: int = 1):
        """Message content with the numbered sources; page hits become images when ``images``."""
        if not images or not any(h.is_page for h in hits):
            return prefix + format_sources(hits, start=start) + suffix
        blocks: list[dict] = []

        def text(t: str) -> None:
            if blocks and blocks[-1]["type"] == "text":
                blocks[-1]["text"] += t
            else:
                blocks.append({"type": "text", "text": t})

        text(prefix)
        for n, h in enumerate(hits, start=start):
            if n > start:
                text("\n\n")
            if h.is_page:
                text(f"[{n}] ({h.meta.get('title') or h.doc_id}, page {h.meta.get('page')}): page image:")
                blocks.append({"type": "image", "path": h.meta["image"]})
            else:
                text(format_sources([h], start=n))
        text(suffix)
        return blocks

    def info(self) -> dict[str, Any]:
        out = self.index.info()
        out.update({"retrieval": {k: v for k, v in vars(self.config.retrieval).items()},
                    "mode": self.config.agent.mode, "llm": self.config.llm.provider,
                    "corrective": self.config.agent.corrective,
                    "verify_citations": self.config.citations.verify,
                    "long_context": self.long_context_check()})
        return out

    # ---- do you need RAG? (Q-39) -----------------------------------------------------------
    def corpus_tokens(self) -> int:
        """Estimated LLM tokens of every text chunk (what mode full sends)."""
        key = self.index.fingerprint
        if getattr(self, "_corpus_tokens", (None, 0))[0] != key:
            n = sum(len(tokenize(c.text)) + 12 for c in self.index.chunks)  # + the source label
            self._corpus_tokens = (key, int(n * LLM_TOKENS_PER_TOKEN))
        return self._corpus_tokens[1]

    def long_context_limit(self) -> tuple[str, int]:
        """(provider, limit in estimated tokens) for mode full under ``long_context: auto``."""
        a = self.config.agent
        provider = (getattr(self._llm, "provider", None) if self._llm is not None
                    else choose_provider(self.config.llm))
        if a.long_context_tokens is not None:
            return provider, int(a.long_context_tokens)
        if provider == "hf":
            from .embedders import resolve_device

            gpu = resolve_device(self.config.embedding.device) == "cuda"
            return provider, LONG_CONTEXT_LIMITS["hf_gpu" if gpu else "hf_cpu"]
        return provider, LONG_CONTEXT_LIMITS.get(provider, 0)

    def long_context_check(self) -> dict[str, Any]:
        """Whether the whole collection fits the answering LLM's long-context limit."""
        provider, limit = self.long_context_limit()
        tokens = self.corpus_tokens()
        return {"corpus_tokens": tokens, "llm": provider, "limit": limit,
                "fits": bool(limit) and 0 < tokens <= limit, "setting": self.config.agent.long_context}

    def search(self, query: str, top_k: Optional[int] = None) -> list[dict]:
        res = self.retriever.search(query, top_k)
        return [h.to_dict() for h in res.hits]

    def find_text(self, text: str, top_k: Optional[int] = None) -> list[dict]:
        """Passages that contain ``text`` exactly (case and spacing ignored, Q-38)."""
        return [h.to_dict() for h in self.retriever.find_text(text, top_k).hits]

    def forget(self, session: Optional[str] = "default") -> int:
        """Clear a session's conversation memory (all sessions when None)."""
        return self.memory.clear_session(session)

    def evaluate(self, n_questions: int = 30, answers: bool = True, regenerate: bool = False,
                 seed: int = 0, progress=None, metrics=None, name: Optional[str] = None,
                 question_file: Optional[str] = None) -> dict[str, Any]:
        """Retrieval and answer metrics on questions generated from the corpus (Q-15, Q-19)."""
        from .evaluate import evaluate

        return evaluate(self, n_questions, answers, regenerate, seed, progress, metrics=metrics,
                        name=name, question_file=question_file)

    def clear_cache(self) -> int:
        return self.memory.purge_answers(None)

    def _settings_key(self, mode: str, top_k: int) -> str:
        c = self.config
        return json.dumps({"mode": mode, "llm": self.llm.name, "top_k": top_k,
                           "vision_model": c.llm.vision_model,
                           "retrieval": vars(c.retrieval), "agent": vars(c.agent),
                           "citations": vars(c.citations)},
                          sort_keys=True, default=str)

    # ---- asking -------------------------------------------------------------------------
    def ask(self, question: str, mode: Optional[str] = None, session: str = "default",
            use_cache: bool = True, top_k: Optional[int] = None, remember: bool = True) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ValueError("Ask a question")
        mode = mode or self.config.agent.mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        tc = self.config.tracing
        with trace.start_trace("ask", tc.enabled, tc.max_text_chars, question=question, mode=mode,
                               session=session) as tr:
            try:
                out = self._ask(question, mode, session, use_cache, top_k, remember)
            except Exception as exc:
                if tr is not None:
                    tr.root.set(error=f"{type(exc).__name__}: {exc}")
                    tr.root.end = time.time()
                    self._save_trace(tr)
                raise
            if tr is not None:
                tr.root.set(answer=out.get("answer", ""), output=out.get("answer", ""),
                            mode_used=out.get("mode_used"), llm=out.get("llm"), cached=out.get("cached"))
                tr.root.end = time.time()
                out["trace_id"] = tr.id
                self._save_trace(tr)
        return out

    def _save_trace(self, tr) -> None:
        tc = self.config.tracing
        try:
            trace.save(tr, self.index.folder, tc.keep)
        except OSError as exc:  # a read-only index folder must not break answering
            log.warning("Could not save the trace: %s", exc)
            return
        if tc.export != "none":
            try:
                trace.export(tr.to_dict(), tc.export)
            except Exception as exc:  # exporting is best effort
                log.warning("Could not export the trace to %s: %s", tc.export, exc)

    def _ask(self, question, mode, session, use_cache, top_k, remember) -> dict[str, Any]:
        cfg = self.config
        top_k = top_k or cfg.retrieval.top_k
        t0 = time.time()
        llm = self.llm
        # Short-term memory needs a language model to interpret follow-ups.
        history = (self.memory.history(session, cfg.cache.memory_turns)
                   if cfg.cache.memory and llm.generative else [])
        settings = self._settings_key(mode, top_k)
        fp = self.index.fingerprint

        # 1. a follow-up becomes a standalone question, which is also the cache key
        query = self._standalone(question, history) if history else question

        # 2. caches
        qvec = None
        if use_cache and cfg.cache.answers:
            with trace.span("cache-lookup", "span", kind_of_cache="exact") as sp:
                hit = self.memory.get_answer(fp, settings, query)
                sp.set(hit=hit is not None)
            if hit is not None:
                return self._finish(hit, question, session, remember, cached="exact", t0=t0)
            if cfg.cache.semantic and self.index.vectors is not None:
                with trace.span("cache-lookup", "span", kind_of_cache="semantic") as sp:
                    qvec = self.index.embedder.encode_queries([query])[0]
                    sim = self.memory.get_similar_answer(fp, settings, qvec, cfg.cache.semantic_threshold)
                    sp.set(hit=sim is not None)
                if sim is not None:
                    result, score, original = sim
                    result = {**result, "cached_question": original, "cache_similarity": round(score, 4)}
                    return self._finish(result, question, session, remember, cached="semantic", t0=t0)

        notes = []
        if cfg.cache.long_term_memory and self.index.vectors is not None:
            qvec = qvec if qvec is not None else self.index.embedder.encode_queries([query])[0]
            notes = self.memory.recall(qvec, exclude_session=session)
            trace.event("long-term-memory", recalled=len(notes))

        # 3. answer
        if mode == "auto" and cfg.agent.long_context == "auto" and llm.generative:
            check = self.long_context_check()
            trace.event("long-context-route", **check)
            if check["fits"]:
                mode = "full"
        if not llm.generative:
            result = self._extractive(query, top_k)
            if mode in ("agent", "full"):
                result["note"] = f"{mode} mode needs a language model; answered from the best passages"
        elif mode == "full":
            result = self._full(question, history, notes)
        elif mode == "agent":  # the agent starts from a search on the question itself
            result = self._agent(question, history, notes, top_k,
                                 seed=self.retriever.search(query, top_k))
        else:
            result = self._fast_then_maybe_agent(question, query, history, notes, top_k, mode)

        # 4. checks: is the context sufficient (Q-40), sentence-level citation verification,
        # and repair when corrective
        hits = result.pop("_hits", [])
        if cfg.agent.abstain and llm.generative and hits and result.get("mode_used") in ("fast", "agent"):
            self._abstain_if_insufficient(result, question, hits)
        if any(h.is_page for h in hits) and llm.generative:  # Q-32: say how pages were read
            v = self.vision
            result["pages_read_as"] = "images" if v is not None else "text"
            if v is not None:
                result["vision_llm"] = v.name
            else:
                result["note"] = (f"{llm.name} cannot see images, so it read the pages' text layer. "
                                  "Use Claude, OpenAI, an Ollama vision model or set llm.vision_model.")
        if hits and (cfg.citations.verify or cfg.agent.corrective):
            self._check_answer(result, question, hits)
        result.update({"question": question, "query": query, "mode": mode, "llm": llm.name,
                       "fingerprint": fp})
        if use_cache and cfg.cache.answers and not result.get("error"):
            vec = None
            if cfg.cache.semantic and self.index.vectors is not None:
                vec = qvec if qvec is not None else self.index.embedder.encode_queries([query])[0]
            self.memory.put_answer(fp, settings, query, result, vec)
        return self._finish(result, question, session, remember, cached=None, t0=t0, qvec=qvec)

    def _finish(self, result: dict, question: str, session: str, remember: bool, cached, t0,
                qvec=None) -> dict:
        out = {**result, "question": question, "cached": cached,
               "seconds": round(time.time() - t0, 3), "session": session}
        cfg = self.config.cache
        if remember and (cfg.memory or cfg.long_term_memory):
            vec = None
            if cfg.long_term_memory and self.index.vectors is not None:
                vec = qvec if qvec is not None else self.index.embedder.encode_queries([out.get("query") or question])[0]
            self.memory.add_turn(session, question, out.get("answer", ""), vec)
        return out

    def _standalone(self, question: str, history: list[dict]) -> str:
        if not _looks_like_follow_up(question):
            trace.event("rewrite-skipped", reason="does not look like a follow-up")
            return question
        convo = "\n".join(f"User: {t['question']}\nAssistant: {t['answer'][:600]}" for t in history)
        with trace.span("rewrite-follow-up", "span", input=question) as sp:
            gen = self.llm.generate(REWRITE_SYSTEM, [{"role": "user", "content":
                                    f"Conversation:\n{convo}\n\nLast question: {question}"}], max_tokens=128,
                                    purpose="rewrite")
            text = gen.text.strip().strip('"').splitlines()[0] if gen.text.strip() else ""
            sp.set(output=text or question)
        return text or question

    @staticmethod
    def _history_messages(history: list[dict]) -> list[dict[str, str]]:
        msgs = []
        for t in history:
            msgs.append({"role": "user", "content": t["question"]})
            msgs.append({"role": "assistant", "content": t["answer"]})
        return msgs

    @staticmethod
    def _notes_text(notes: list[dict]) -> str:
        if not notes:
            return ""
        lines = [f"- Q: {n['question']}\n  A: {n['answer'][:500]}" for n in notes]
        return ("\n\nNotes from earlier conversations (background only, not sources; do not cite):\n"
                + "\n".join(lines))

    def _sources(self, hits: list[Hit], answer: str) -> list[dict]:
        cited = _cited(answer)
        out = []
        for n, h in enumerate(hits, start=1):
            d = h.to_dict(max_chars=600)
            d["n"] = n
            d["cited"] = n in cited
            out.append(d)
        return out

    # corrective steps (Q-22) ------------------------------------------------------------------
    def _grade(self, question: str, hits: list[Hit]) -> list[Hit]:
        """Keep the passages the LLM judges relevant (all of them if its reply is unreadable)."""
        if not hits:
            return []
        with trace.span("grade-passages", "evaluator", passages=len(hits)) as sp:
            gen = self.llm.generate(GRADE_SYSTEM, [{"role": "user", "content":
                                    f"Question: {question}\n\nPassages:\n\n{format_sources(hits)}"}],
                                    max_tokens=64, purpose="grade")
            rel = _parse_relevant(gen.text, len(hits))
            if rel is None:
                sp.set(note="unreadable grade; kept every passage")
                return hits
            kept = [hits[n - 1] for n in rel]
            sp.set(relevant=rel, dropped=[h.chunk_id for i, h in enumerate(hits, 1) if i not in rel])
        return kept

    def _corrective_search(self, question: str, res: SearchResult, top_k: int,
                           exclude: Optional[set[str]] = None) -> tuple[SearchResult, dict]:
        """Grade a search; when nothing is relevant, write a new query and search again."""
        a = self.config.agent
        info = {"graded": len(res.hits), "dropped": 0, "requeries": []}
        seen = set(exclude or ()) | {h.chunk_id for h in res.hits}
        kept = self._grade(question, res.hits)
        info["dropped"] = len(res.hits) - len(kept)
        tried = [res.query]
        while not kept and len(info["requeries"]) < a.max_corrections:
            with trace.span("re-query", "agent") as sp:
                gen = self.llm.generate(REQUERY_SYSTEM, [{"role": "user", "content":
                                        f"Question: {question}\nQueries tried: {'; '.join(tried)}"}],
                                        max_tokens=64, purpose="requery")
                new_q = (gen.text.strip().strip('"').splitlines() or [""])[0].strip() or question
                sp.set(output=new_q)
            tried.append(new_q)
            r2 = self.retriever.search(new_q, top_k, exclude=seen)
            seen |= {h.chunk_id for h in r2.hits}
            kept = self._grade(question, r2.hits)
            info["requeries"].append(new_q)
            info["graded"] += len(r2.hits)
            info["dropped"] += len(r2.hits) - len(kept)
            res = r2
        conf = max((h.rerank for h in kept if h.rerank is not None), default=None)
        return SearchResult(res.query, kept, conf if kept else res.confidence), info

    # sufficient context (Q-40) ---------------------------------------------------------------
    def _sufficient(self, question: str, hits: list[Hit]) -> dict:
        """The LLM's judgement: do these sources contain enough to answer the question?"""
        with trace.span("sufficient-context", "evaluator", passages=len(hits)) as sp:
            texts = [h for h in hits if not h.is_page or h.text]
            gen = self.llm.generate(SUFFICIENT_SYSTEM, [{"role": "user", "content":
                                    f"Question: {question}\n\nSources:\n\n{format_sources(texts)}"}],
                                    max_tokens=96, purpose="sufficient-context")
            verdict = _parse_sufficient(gen.text)
            if verdict is None:  # unreadable: do not abstain on a parsing failure
                verdict = {"sufficient": True, "missing": "", "unreadable": True}
            sp.set(output=verdict)
        return verdict

    def _abstain_if_insufficient(self, result: dict, question: str, hits: list[Hit]) -> None:
        if result.get("answer", "").startswith(NOT_FOUND):
            result["sufficiency"] = {"sufficient": False, "missing": ""}
            return
        verdict = result.pop("_sufficiency", None) or self._sufficient(question, hits)
        result["sufficiency"] = verdict
        if not verdict["sufficient"]:
            result["abstained"] = True
            result["draft_answer"] = result["answer"]
            missing = verdict.get("missing")
            result["answer"] = f"{NOT_FOUND} " + (f"Missing: {missing}" if missing else
                                                  "The sources found do not contain enough to answer it.")
            result["sources"] = self._sources(hits, "")
            trace.event("abstained", missing=missing)

    # full context (Q-39) ----------------------------------------------------------------------
    def _all_hits(self) -> list[Hit]:
        return [Hit(c.chunk_id, c.doc_id, c.text, c.meta, score=1.0) for c in self.index.chunks]

    def _full(self, question, history, notes) -> dict:
        hits = self._all_hits()
        if not hits:
            return {"answer": NOT_FOUND, "sources": [], "mode_used": "full", "escalated": False,
                    "confidence": None, "steps": [], "tokens": 0}
        prefix = "Sources (the whole collection):\n\n" + format_sources(hits)
        content = f"Question: {question}" + self._notes_text(notes) + f"\n\n{ANSWER_REMINDER}"
        msgs = self._history_messages(history) + [{"role": "user", "content": content}]
        with trace.span("full-context", "chain", sources=len(hits), corpus_tokens=self.corpus_tokens()):
            gen = self.llm.generate(ANSWER_SYSTEM, msgs, self.config.llm.max_tokens, purpose="answer-full",
                                    cached_prefix=prefix)
        answer = gen.text.strip()
        if _is_insufficient(answer):
            answer = f"{NOT_FOUND} {answer.strip()[len(INSUFFICIENT):].strip()}".strip()
        cited = _cited(answer)
        return {"answer": answer, "sources": [s for s in self._sources(hits, answer) if s["cited"]],
                "mode_used": "full", "escalated": False, "confidence": None, "steps": [],
                "tokens": gen.output_tokens, "sources_given": len(hits),
                "_hits": hits if cited else []}

    def _check_answer(self, result: dict, question: str, hits: list[Hit]) -> None:
        """Citation verification (Q-23); with corrective on, repair flagged sentences (Q-22)."""
        cfg = self.config
        if result.get("answer", "").startswith(NOT_FOUND):
            return
        passages = {n: h.text for n, h in enumerate(hits, start=1)}
        check = self._verify(result["answer"], passages)
        repairs = []
        tokens = 0
        while (cfg.agent.corrective and self.llm.generative and flagged(check)
               and len(repairs) < cfg.agent.max_corrections):
            bad = flagged(check)
            with trace.span("repair-answer", "agent", flagged=[c["sentence"] for c in bad]) as sp:
                listing = "\n".join(f"- {c['sentence']}" for c in bad)
                gen = self.llm.generate(REPAIR_SYSTEM, [{"role": "user", "content":
                                        f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}\n\n"
                                        f"Answer:\n{result['answer']}\n\nUnsupported sentences:\n{listing}"}],
                                        self.config.llm.max_tokens, purpose="repair")
                tokens += gen.output_tokens
                fixed = gen.text.strip()
                sp.set(output=fixed)
            if not fixed:
                break
            repairs.append({"before": result["answer"], "flagged": [c["sentence"] for c in bad]})
            new_check = self._verify(fixed, passages)
            # keep the repair only if it is not worse than the original
            old_bad, new_bad = len(bad), len(flagged(new_check))
            if new_bad <= old_bad and new_check.get("checked", 0) > 0:
                result["answer"] = fixed
                check = new_check
            else:
                repairs[-1]["kept"] = False
                trace.event("repair-rejected", flagged_before=old_bad, flagged_after=new_bad)
                break
        result["claims"] = check.get("claims", [])
        result["verification"] = {k: v for k, v in check.items() if k != "claims"}
        if repairs:
            result["repairs"] = repairs
            result["tokens"] = result.get("tokens", 0) + tokens
        result["sources"] = self._sources(hits, result["answer"])
        if result.get("mode_used") == "full":  # the whole collection: list only what was cited
            result["sources"] = [s for s in result["sources"] if s["cited"]]

    def _verify(self, answer: str, passages: dict[int, str]) -> dict:
        c = self.config.citations
        if c.verifier == "nli" and self._nli is None:
            self._nli = NLIVerifier(c.nli_model, self.config.embedding.device)
        return verify_answer(answer, passages, self.llm, c.verifier, self._nli, c.nli_threshold)

    # fast ----------------------------------------------------------------------------------
    def _fast_answer(self, question, hits, history, notes) -> tuple[str, int]:
        reader, images = self._reader(hits)
        content = self._source_content("Sources:\n\n", hits, f"\n\nQuestion: {question}"
                                       + self._notes_text(notes) + f"\n\n{ANSWER_REMINDER}", images)
        msgs = self._history_messages(history) + [{"role": "user", "content": content}]
        gen = reader.generate(ANSWER_SYSTEM, msgs, self.config.llm.max_tokens,
                              purpose="answer-from-pages" if images else "answer")
        return gen.text.strip(), gen.output_tokens

    def _fast_then_maybe_agent(self, question, query, history, notes, top_k, mode) -> dict:
        res = self.retriever.search(query, top_k)
        a = self.config.agent
        trace_steps = [{"step": 1, "query": query, "confidence": res.confidence, "found": len(res.hits)}]
        correction = None
        if a.corrective and res.hits:
            graded, correction = self._corrective_search(question, res, top_k)
            for q in correction["requeries"]:
                trace_steps.append({"step": len(trace_steps) + 1, "query": q, "corrective": True})
            if not graded.hits:
                if mode == "auto":
                    trace.event("escalate", reason="no passage was judged relevant")
                    out = self._agent(question, history, notes, top_k, seed=graded,
                                      reason="no passage was judged relevant")
                    out["correction"] = correction
                    return out
                return {"answer": NOT_FOUND, "sources": [], "mode_used": "fast", "escalated": False,
                        "confidence": res.confidence, "steps": trace_steps, "tokens": 0,
                        "correction": correction}
            res = graded
        elif mode == "auto" and res.hits and res.confidence is not None and res.confidence < a.escalate_below:
            reason = (f"best passage relevance {res.confidence:.2f} is below {a.escalate_below}")
            trace.event("escalate", reason=reason)
            return self._agent(question, history, notes, top_k, seed=res, reason=reason)
        if not res.hits:
            if mode == "auto":
                trace.event("escalate", reason="the first search found nothing")
                return self._agent(question, history, notes, top_k, seed=res,
                                   reason="the first search found nothing")
            return {"answer": NOT_FOUND, "sources": [], "mode_used": "fast", "escalated": False,
                    "confidence": None, "steps": trace_steps, "tokens": 0}
        answer, tokens = self._fast_answer(question, res.hits, history, notes)
        if _is_insufficient(answer) and mode == "auto":
            missing = answer.strip()[len(INSUFFICIENT):].strip()
            reason = "the model said the passages were not enough" + (f" ({missing})" if missing else "")
            trace.event("escalate", reason=reason)
            out = self._agent(question, history, notes, top_k, seed=res, prior_tokens=tokens, reason=reason)
            if correction:
                out["correction"] = correction
            return out
        if _is_insufficient(answer):
            answer = f"{NOT_FOUND} {answer.strip()[len(INSUFFICIENT):].strip()}".strip()
        verdict = None
        if a.abstain and not answer.startswith(NOT_FOUND):
            verdict = self._sufficient(question, res.hits)
            if not verdict["sufficient"] and mode == "auto":  # search more before abstaining
                reason = "the sufficient-context check found the passages not enough" + (
                    f" ({verdict['missing']})" if verdict.get("missing") else "")
                trace.event("escalate", reason=reason)
                out = self._agent(question, history, notes, top_k, seed=res, prior_tokens=tokens, reason=reason)
                if correction:
                    out["correction"] = correction
                return out
        out = {"answer": answer, "sources": self._sources(res.hits, answer), "mode_used": "fast",
               "escalated": False, "confidence": res.confidence, "steps": trace_steps, "tokens": tokens,
               "_hits": list(res.hits)}
        if verdict is not None:
            out["_sufficiency"] = verdict
        if correction:
            out["correction"] = correction
        return out

    # agent ---------------------------------------------------------------------------------
    def _agent(self, question, history, notes, top_k, seed=None, reason: Optional[str] = None,
               prior_tokens: int = 0) -> dict:
        with trace.span("agent", "agent", reason=reason) as sp:
            out = self._agent_loop(question, history, notes, top_k, seed, reason, prior_tokens)
            sp.set(searches=len(out["steps"]), output=out["answer"])
        return out

    def _agent_tools(self) -> list[dict]:
        tools = [tool_schema("search", "Search the documents by keywords and meaning. Returns numbered "
                             "passages.", {"query": "keywords or a sub-question"})]
        if self.config.agent.exact_search:
            tools.append(tool_schema("find_text", "Find passages that contain this exact text, ignoring case: "
                                     "a name, number, code or short phrase.",
                                     {"text": "the exact text to look for"}))
        return tools

    @staticmethod
    def _action_of_call(call) -> dict:
        args = call.arguments or {}
        if call.name == "find_text":
            return {"action": "find", "text": str(args.get("text") or args.get("query") or "")}
        if call.name == "search":
            return {"action": "search", "query": str(args.get("query") or args.get("text") or "")}
        return {"action": "unknown", "name": call.name}

    def _agent_loop(self, question, history, notes, top_k, seed, reason, prior_tokens) -> dict:
        a = self.config.agent
        # with page images in play, the model that can see them runs the loop
        pages = self.retriever.source in ("pages", "both")
        llm, images = (self.vision, True) if pages and self.vision is not None else (self.llm, False)
        # native tool calls (Q-36) unless images ride in the results or the model has none
        use_tools = a.protocol != "json" and not images and llm.supports_tools
        if a.protocol == "tools" and not use_tools:
            trace.event("tools-unavailable", llm=llm.name, reason="images" if images else "model has no tools")
        sources: list[Hit] = []
        seen: set[str] = set()
        steps: list[dict] = []
        tokens = prior_tokens
        intro = f"Question: {question}" + self._notes_text(notes)
        if seed is not None:
            seen.update(h.chunk_id for h in seed.hits)
            seed_hits = seed.hits
            if a.corrective and seed_hits and reason != "no passage was judged relevant":
                seed_hits = self._grade(question, seed_hits)
            sources.extend(seed_hits)
            steps.append({"step": 1, "tool": "search", "query": seed.query, "confidence": seed.confidence,
                          "found": len(seed_hits)})
            if seed_hits:
                intro = self._source_content(intro + f"\n\nA first search for {seed.query!r} found these "
                                             "sources; they may not be enough:\n\n", seed_hits, "", images)
            else:
                intro += f"\n\nA first search for {seed.query!r} found nothing relevant."
        msgs = self._history_messages(history) + [{"role": "user", "content": intro}]
        find_line = (FIND_TOOL_LINE if use_tools else FIND_JSON_LINE) if a.exact_search else ""
        system = (AGENT_TOOLS_SYSTEM if use_tools else AGENT_SYSTEM).format(max_steps=a.max_steps,
                                                                              find_line=find_line)
        tools = self._agent_tools() if use_tools else None
        searches = 0
        answer = None
        while answer is None:
            out_of_budget = searches >= a.max_steps or tokens >= a.max_total_tokens
            if out_of_budget:
                msgs.append({"role": "user", "content": FORCE_ANSWER_TOOLS if use_tools else FORCE_ANSWER})
                trace.event("budget-reached", searches=searches, tokens=tokens)
            gen = llm.generate(system, msgs, self.config.llm.max_tokens, purpose="agent-step",
                               tools=tools, tool_choice="none" if out_of_budget else "auto")
            tokens += gen.output_tokens
            calls = list(gen.tool_calls)
            msgs.append(gen.as_message() if calls else {"role": "assistant", "content": gen.text or "{}"})
            actions = [self._action_of_call(c) for c in calls]
            if not actions:
                parsed = _parse_action(gen.text)  # JSON protocol (or a tools model that wrote JSON)
                if parsed is not None:
                    actions = [parsed]
            trace.event("agent-decision", action=", ".join(x.get("action", "?") for x in actions) or "text answer",
                        query="; ".join(str(x.get("query") or x.get("text") or "") for x in actions) or None)
            if not actions:  # plain text: that is the answer
                answer = gen.text.strip()
                break
            if actions[0].get("action") == "answer":
                answer = str(actions[0].get("answer") or "").strip() or gen.text.strip()
                break
            if out_of_budget:  # still wants to search: answer from what was found
                answer, used = (self._fast_answer(question, sources, history, notes)
                                if sources else (NOT_FOUND, 0))
                tokens += used
                break
            for k, act in enumerate(actions):
                body = self._run_action(act, question, top_k, seen, sources, steps, images,
                                        allowed=searches < a.max_steps)
                if act.get("action") in ("search", "find"):
                    searches += 1
                if calls:
                    msgs.append({"role": "tool", "tool_call_id": calls[k].id, "name": calls[k].name,
                                 "content": body})
                else:
                    msgs.append({"role": "user", "content": body})
        if _is_insufficient(answer) or not answer:
            answer = f"{NOT_FOUND} {answer.strip()[len(INSUFFICIENT):].strip() if answer else ''}".strip()
        best = max((h.score for h in sources if h.rerank is not None), default=None)
        if images and any(h.is_page for h in sources):
            trace.event("pages-as-images", model=llm.name)
        return {"answer": answer, "sources": self._sources(sources, answer), "mode_used": "agent",
                "escalated": reason is not None, "escalation_reason": reason, "confidence": best,
                "steps": steps, "tokens": tokens, "protocol": "tools" if use_tools else "json",
                "_hits": list(sources)}

    def _run_action(self, act: dict, question: str, top_k: int, seen: set, sources: list, steps: list,
                    images: bool, allowed: bool = True):
        """Run one search or find_text for the agent; the message content it reads back."""
        a = self.config.agent
        kind = act.get("action")
        if kind not in ("search", "find") or (kind == "find" and not a.exact_search):
            return (f"Unknown action {act.get('name') or kind!r}. Use search"
                    + (" or find_text." if a.exact_search else "."))
        if not allowed:
            return "The search budget is used up. Answer from the sources so far."
        if kind == "find":
            query = str(act.get("text") or "").strip()
            res = self.retriever.find_text(query, top_k, exclude=seen)
            label = f"Passages containing {query!r}"
        else:
            query = str(act.get("query") or "").strip() or question
            res = self.retriever.search(query, top_k, exclude=seen)
            label = f"Results for {query!r}"
        new = [h for h in res.hits if h.chunk_id not in seen]
        seen.update(h.chunk_id for h in new)
        dropped = 0
        if a.corrective and new:
            kept = self._grade(question, new)
            dropped = len(new) - len(kept)
            new = kept
        steps.append({"step": len(steps) + 1, "tool": "find_text" if kind == "find" else "search",
                      "query": query, "confidence": res.confidence, "found": len(new),
                      **({"dropped": dropped} if a.corrective else {})})
        if new:
            start = len(sources) + 1
            sources.extend(new)
            return self._source_content(
                f"{label}:\n\n", new,
                f"\n\n({dropped} other passages were judged irrelevant and left out.)" if dropped else "",
                images, start=start)
        if kind == "find":
            return f"No new passages contain {query!r}."
        return (f"No new relevant passages found for {query!r}." if dropped
                else f"No new passages found for {query!r}.")

    # extractive (no LLM) --------------------------------------------------------------------
    def _extractive(self, query, top_k) -> dict:
        res = self.retriever.search(query, top_k)
        terms = set(tokenize(query)) - _STOPWORDS
        scored = []
        for n, h in enumerate(res.hits, start=1):
            for sent in re.split(r"(?<=[.!?])\s+|\n+", h.text):
                words = tokenize(sent)
                if len(words) < 3:
                    continue
                overlap = len(terms & set(words))
                if overlap:
                    scored.append((overlap / (1 + 0.15 * n), n, sent.strip().lstrip("#").strip()))
        scored.sort(key=lambda t: -t[0])
        picked, seen = [], set()
        for _, n, sent in scored:
            if sent not in seen:
                picked.append(f"{sent} [{n}]")
                seen.add(sent)
            if len(picked) == 3:
                break
        answer = " ".join(picked) if picked else NOT_FOUND
        return {"answer": answer, "sources": self._sources(res.hits, answer), "mode_used": "extractive",
                "escalated": False, "confidence": res.confidence,
                "steps": [{"step": 1, "query": query, "confidence": res.confidence,
                           "found": len(res.hits)}], "tokens": 0, "_hits": list(res.hits)}
