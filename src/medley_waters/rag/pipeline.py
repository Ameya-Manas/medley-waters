"""The RAG pipeline: search, then answer in fast, agent or auto mode (SPEC Q-11 .. Q-13).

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

from .chunking import tokenize
from .config import DEFAULT_INDEX_DIR, RagConfig, load_yaml
from .index import RagIndex
from .llm import LLM, make_llm
from .memory import Memory
from .prompts import (AGENT_SYSTEM, ANSWER_REMINDER, ANSWER_SYSTEM, FORCE_ANSWER, INSUFFICIENT,
                      REWRITE_SYSTEM, format_sources)
from .retrieval import Hit, Retriever

log = logging.getLogger("medley_waters")
MODES = ("auto", "fast", "agent")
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


def _cited(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}


class Rag:
    def __init__(self, index: RagIndex, llm: Optional[LLM] = None) -> None:
        self.index = index
        self.config: RagConfig = index.config
        self.retriever = Retriever(index, self.config)
        self._llm = llm
        self.memory = Memory(index.folder / "cache.sqlite")
        self.last_report: Optional[dict] = None
        if self.config.cache.answers:  # drop answers cached for older document versions
            self.memory.purge_answers(keep_fingerprint=index.fingerprint)

    # ---- construction --------------------------------------------------------------------
    @classmethod
    def build(cls, documents: Optional[list[str] | str] = None, index_dir: str | os.PathLike = DEFAULT_INDEX_DIR,
              config: Optional[RagConfig | dict | str] = None, *, add: bool = False,
              progress: Optional[Callable[[str], None]] = None, **overrides) -> "Rag":
        """Index ``documents`` (files, folders, globs) into ``index_dir``, incrementally.

        ``config`` is a RagConfig, a nested dict, or a path to a rag.yaml. Keyword overrides
        use dotted names, e.g. ``**{"chunking.chunk_size": 300}``. Without ``documents``
        the paths stored in the index are re-synced. ``add=True`` keeps the stored paths
        and adds the new ones.
        """
        cfg = cls._resolve_config(index_dir, config, overrides)
        if isinstance(documents, (str, os.PathLike)):
            documents = [str(documents)]
        if documents:
            given = [str(d) for d in documents]
            cfg.documents.paths = (list(dict.fromkeys(cfg.documents.paths + given)) if add else given)
        # stored as absolute paths, so later runs work from any folder (Q-3)
        cfg.documents.paths = [os.path.abspath(os.path.expanduser(p)) for p in cfg.documents.paths]
        index, report = RagIndex.build(index_dir, cfg, progress)
        rag = cls(index)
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
        """Open an index for asking. Overrides may change retrieval, LLM, agent and cache
        settings (not chunking or the embedding model, which need re-indexing)."""
        return cls(RagIndex.load(index_dir, overrides or None), llm)

    def update(self, progress=None) -> dict:
        """Re-sync with the stored document paths (only changed files are processed)."""
        index, report = RagIndex.build(self.index.folder, self.config, progress)
        self.__init__(index, self._llm)
        self.last_report = report
        return report

    # ---- parts --------------------------------------------------------------------------
    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = make_llm(self.config.llm, self.config.embedding.device)
        return self._llm

    def info(self) -> dict[str, Any]:
        out = self.index.info()
        out.update({"retrieval": {k: v for k, v in vars(self.config.retrieval).items()},
                    "mode": self.config.agent.mode, "llm": self.config.llm.provider})
        return out

    def search(self, query: str, top_k: Optional[int] = None) -> list[dict]:
        res = self.retriever.search(query, top_k)
        return [h.to_dict() for h in res.hits]

    def forget(self, session: Optional[str] = "default") -> int:
        """Clear a session's conversation memory (all sessions when None)."""
        return self.memory.clear_session(session)

    def evaluate(self, n_questions: int = 30, answers: bool = True, regenerate: bool = False,
                 seed: int = 0, progress=None) -> dict[str, Any]:
        """Retrieval recall and answer faithfulness on questions generated from the corpus (Q-15)."""
        from .evaluate import evaluate

        return evaluate(self, n_questions, answers, regenerate, seed, progress)

    def clear_cache(self) -> int:
        return self.memory.purge_answers(None)

    def _settings_key(self, mode: str, top_k: int) -> str:
        c = self.config
        return json.dumps({"mode": mode, "llm": self.llm.name, "top_k": top_k,
                           "retrieval": vars(c.retrieval), "agent": vars(c.agent)},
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
            hit = self.memory.get_answer(fp, settings, query)
            if hit is not None:
                return self._finish(hit, question, session, remember, cached="exact", t0=t0)
            if cfg.cache.semantic and self.index.vectors is not None:
                qvec = self.index.embedder.encode_queries([query])[0]
                sim = self.memory.get_similar_answer(fp, settings, qvec, cfg.cache.semantic_threshold)
                if sim is not None:
                    result, score, original = sim
                    result = {**result, "cached_question": original, "cache_similarity": round(score, 4)}
                    return self._finish(result, question, session, remember, cached="semantic", t0=t0)

        notes = []
        if cfg.cache.long_term_memory and self.index.vectors is not None:
            qvec = qvec if qvec is not None else self.index.embedder.encode_queries([query])[0]
            notes = self.memory.recall(qvec, exclude_session=session)

        # 3. answer
        if not llm.generative:
            result = self._extractive(query, top_k)
            if mode == "agent":
                result["note"] = "agent mode needs a language model; answered from the best passages"
        elif mode == "agent":  # the agent starts from a search on the question itself
            result = self._agent(question, history, notes, top_k,
                                 seed=self.retriever.search(query, top_k))
        else:
            result = self._fast_then_maybe_agent(question, query, history, notes, top_k, mode)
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
            return question
        convo = "\n".join(f"User: {t['question']}\nAssistant: {t['answer'][:600]}" for t in history)
        gen = self.llm.generate(REWRITE_SYSTEM, [{"role": "user", "content":
                                f"Conversation:\n{convo}\n\nLast question: {question}"}], max_tokens=128)
        text = gen.text.strip().strip('"').splitlines()[0] if gen.text.strip() else ""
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

    # fast ----------------------------------------------------------------------------------
    def _fast_answer(self, question, hits, history, notes) -> tuple[str, int]:
        content = (f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"
                   + self._notes_text(notes) + f"\n\n{ANSWER_REMINDER}")
        msgs = self._history_messages(history) + [{"role": "user", "content": content}]
        gen = self.llm.generate(ANSWER_SYSTEM, msgs, self.config.llm.max_tokens)
        return gen.text.strip(), gen.output_tokens

    def _fast_then_maybe_agent(self, question, query, history, notes, top_k, mode) -> dict:
        res = self.retriever.search(query, top_k)
        a = self.config.agent
        trace = [{"step": 1, "query": query, "confidence": res.confidence, "found": len(res.hits)}]
        if mode == "auto" and res.hits and res.confidence is not None and res.confidence < a.escalate_below:
            reason = (f"best passage relevance {res.confidence:.2f} is below {a.escalate_below}")
            return self._agent(question, history, notes, top_k, seed=res, reason=reason)
        if not res.hits:
            if mode == "auto":
                return self._agent(question, history, notes, top_k, seed=res,
                                   reason="the first search found nothing")
            return {"answer": NOT_FOUND, "sources": [], "mode_used": "fast", "escalated": False,
                    "confidence": None, "steps": trace, "tokens": 0}
        answer, tokens = self._fast_answer(question, res.hits, history, notes)
        if _is_insufficient(answer) and mode == "auto":
            missing = answer.strip()[len(INSUFFICIENT):].strip()
            return self._agent(question, history, notes, top_k, seed=res, prior_tokens=tokens,
                               reason="the model said the passages were not enough"
                                      + (f" ({missing})" if missing else ""))
        if _is_insufficient(answer):
            answer = f"{NOT_FOUND} {answer.strip()[len(INSUFFICIENT):].strip()}".strip()
        return {"answer": answer, "sources": self._sources(res.hits, answer), "mode_used": "fast",
                "escalated": False, "confidence": res.confidence, "steps": trace, "tokens": tokens}

    # agent ---------------------------------------------------------------------------------
    def _agent(self, question, history, notes, top_k, seed=None, reason: Optional[str] = None,
               prior_tokens: int = 0) -> dict:
        a = self.config.agent
        llm = self.llm
        sources: list[Hit] = []
        seen: set[str] = set()
        steps: list[dict] = []
        tokens = prior_tokens
        intro = f"Question: {question}" + self._notes_text(notes)
        if seed is not None:
            sources.extend(seed.hits)
            seen.update(h.chunk_id for h in seed.hits)
            steps.append({"step": 1, "query": seed.query, "confidence": seed.confidence,
                          "found": len(seed.hits)})
            if seed.hits:
                intro += (f"\n\nA first search for {seed.query!r} found these sources; they may not "
                          f"be enough:\n\n{format_sources(seed.hits)}")
            else:
                intro += f"\n\nA first search for {seed.query!r} found nothing."
        msgs = self._history_messages(history) + [{"role": "user", "content": intro}]
        system = AGENT_SYSTEM.format(max_steps=a.max_steps)
        searches = 0
        answer = None
        while answer is None:
            out_of_budget = searches >= a.max_steps or tokens >= a.max_total_tokens
            if out_of_budget:
                msgs.append({"role": "user", "content": FORCE_ANSWER})
            gen = llm.generate(system, msgs, self.config.llm.max_tokens)
            tokens += gen.output_tokens
            msgs.append({"role": "assistant", "content": gen.text or "{}"})
            action = _parse_action(gen.text)
            if action is None:  # not JSON: treat the text as the answer
                answer = gen.text.strip()
                break
            if action.get("action") == "answer":
                answer = str(action.get("answer") or "").strip() or gen.text.strip()
                break
            if out_of_budget:  # still wants to search: answer from what was found
                answer, used = (self._fast_answer(question, sources, history, notes)
                                if sources else (NOT_FOUND, 0))
                tokens += used
                break
            query = str(action.get("query") or "").strip() or question
            searches += 1
            res = self.retriever.search(query, top_k, exclude=seen)
            new = [h for h in res.hits if h.chunk_id not in seen]
            steps.append({"step": len(steps) + 1, "query": query, "confidence": res.confidence,
                          "found": len(new)})
            if new:
                start = len(sources) + 1
                sources.extend(new)
                seen.update(h.chunk_id for h in new)
                body = f"Results for {query!r}:\n\n{format_sources(new, start=start)}"
            else:
                body = f"No new passages found for {query!r}."
            msgs.append({"role": "user", "content": body})
        if _is_insufficient(answer) or not answer:
            answer = f"{NOT_FOUND} {answer.strip()[len(INSUFFICIENT):].strip() if answer else ''}".strip()
        best = max((h.score for h in sources if h.rerank is not None), default=None)
        return {"answer": answer, "sources": self._sources(sources, answer), "mode_used": "agent",
                "escalated": reason is not None, "escalation_reason": reason, "confidence": best,
                "steps": steps, "tokens": tokens}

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
                           "found": len(res.hits)}], "tokens": 0}
