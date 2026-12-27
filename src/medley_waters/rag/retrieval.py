"""Hybrid retrieval: BM25 + dense vectors, fused, then reranked (SPEC Q-10).

1. Each retriever returns its best ``candidates`` chunks.
2. Fusion merges the two lists. ``rrf`` (default) scores a chunk by the sum of
   1 / (rrf_k + rank) over the lists it appears in; it needs no score calibration.
   ``weighted`` min-max scales each list and mixes them with ``dense_weight``.
3. A cross-encoder reranker (default ``cross-encoder/ettin-reranker-17m-v1``) reads the question and
   each of the best ``rerank_candidates`` fused chunks together and scores relevance in
   0..1. The best ``top_k`` are returned.

``confidence`` is the best reranker score: a calibrated "is this passage relevant?"
estimate that ``--mode auto`` uses to decide whether to escalate (Q-11). Without a
reranker it is None and auto mode relies on the LLM's own judgement.

The reranker can also be the answering LLM itself (``reranker: llm``, Q-24):
``llm:listwise`` (default for ``llm``) shows the LLM a window of passages and asks for
them in order of relevance, sliding the window from the bottom of the list to the top
so good passages bubble up (as in RankGPT); ``llm:pointwise`` asks for a 0-10 relevance
score per passage, one call each. Listwise orders are not calibrated, so they give no
confidence; pointwise scores / 10 do.

Late interaction (Q-25..Q-31): when the index has ColBERT token vectors, ColBERT is a
third retriever in the fusion (``retrieval.colbert``), and ``reranker: colbert`` rescores
the fused candidates by MaxSim. When the index has ColPali page vectors,
``retrieval.source`` decides whether a search returns text chunks, page images or both;
pages are scored by MaxSim against their patch vectors and are not fused or reranked
with text (they are different units: a page holds many chunks).

Question splitting (Q-37, ``retrieval.decompose``): the first-stage search uses the whole
question, but the reranker scores every candidate against each of 2-3 sub-questions the
LLM writes, and a candidate's score is the mean. Splitting before the first search lowers
recall (each part matches many partial hits); splitting only for reranking helps
multi-condition questions.

Exact text (Q-38): ``find_text`` returns the chunks that contain a literal string (case
and spacing ignored), most occurrences first. The agent uses it for names, numbers and
codes that keyword and meaning search can rank too low.

Every search is recorded in the current trace (Q-18): the BM25 and dense lists, the
fusion and the reranker's scores, each with its time.
"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from . import trace
from .embedders import resolve_device

log = logging.getLogger("medley_waters")

_RERANKERS: dict[tuple, Any] = {}
_LOCK = threading.Lock()


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    meta: dict[str, Any]
    score: float                 # final score (reranker if on, else fused)
    dense: Optional[float] = None
    bm25: Optional[float] = None
    fused: Optional[float] = None
    rerank: Optional[float] = None
    colbert: Optional[float] = None
    colpali: Optional[float] = None  # page hits (Q-30)

    @property
    def is_page(self) -> bool:
        return self.meta.get("kind") == "page"

    def to_dict(self, max_chars: Optional[int] = None) -> dict[str, Any]:
        text = self.text if max_chars is None or len(self.text) <= max_chars else self.text[:max_chars] + "..."
        return {"chunk_id": self.chunk_id, "source": self.meta.get("source", self.doc_id),
                **{k: self.meta[k] for k in ("page", "row", "rows", "item", "heading", "title", "context", "kind",
                                             "image")
                   if k in self.meta},
                "score": round(float(self.score), 4), "text": text,
                "scores": {k: (None if v is None else round(float(v), 4))
                           for k, v in (("dense", self.dense), ("bm25", self.bm25), ("colbert", self.colbert),
                                        ("colpali", self.colpali),
                                        ("fused", self.fused), ("rerank", self.rerank))
                           if v is not None or k in ("dense", "bm25", "fused", "rerank")}}


@dataclass
class SearchResult:
    query: str
    hits: list[Hit] = field(default_factory=list)
    confidence: Optional[float] = None


# The raw score of a reranker that becomes 0.5. These were trained to order passages, and even useless ones get
# scores above 0: without the shift, auto mode would never search again. Measured in
# docs/rag-study-how-it-works.md, section 5.
_EVEN = {"cross-encoder/ettin-reranker-17m-v1": 6.5, "cross-encoder/ettin-reranker-32m-v1": 6.5}
_LONGEST = 1024          # word pieces of question and passage that a reranker reads, if it can read as many


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class Reranker:
    calibrated = True

    def __init__(self, name: str, device: str = "auto") -> None:
        self.name = name
        self.device_policy = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            device = resolve_device(self.device_policy)
            key = (self.name, device)
            with _LOCK:
                if key not in _RERANKERS:
                    try:
                        from sentence_transformers import CrossEncoder
                    except ImportError as exc:
                        raise ImportError('The reranker needs the "rag" extra: pip install '
                                          '"medley-waters[rag]" (or turn it off with --reranker none)') from exc
                    model = CrossEncoder(self.name, device=device)
                    if device == "cpu":                  # bfloat16 is very slow on most processors
                        model.float()
                    own = getattr(model.tokenizer, "model_max_length", None) or 512
                    model.tokenizer.model_max_length = min(own, _LONGEST) if own < 100_000 else 512
                    _RERANKERS[key] = model
                self._model = _RERANKERS[key]
        return self._model

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0, dtype=np.float32)
        raw = np.asarray(self.model.predict([(query, t) for t in texts], show_progress_bar=False,
                                            batch_size=32), dtype=np.float32).reshape(len(texts), -1)
        raw = raw[:, -1]
        if self.name in _EVEN:
            return _sigmoid(raw - _EVEN[self.name])
        # Some versions return logits, others probabilities: map both to 0..1.
        if raw.min() < 0 or raw.max() > 1:
            raw = _sigmoid(raw)
        return raw


class Qwen3Reranker:
    """An LLM-based cross-encoder (Qwen3-Reranker family, Q-41): the model reads an
    instruction, the query and the passage and the score is P("yes") from its last-token
    logits, as in the model card. Calibrated in 0..1 like a cross-encoder."""

    calibrated = True
    INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
              "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
              "<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name: str, device: str = "auto", max_length: int = 1024, batch_size: int = 8) -> None:
        self.name = name
        self.device_policy = device
        self.max_length = max_length
        self.batch_size = batch_size
        self._loaded = None

    def _load(self):
        if self._loaded is None:
            device = resolve_device(self.device_policy)
            key = ("qwen3-reranker", self.name, device)
            with _LOCK:
                if key not in _RERANKERS:
                    try:
                        import torch
                        from transformers import AutoModelForCausalLM, AutoTokenizer
                    except ImportError as exc:
                        raise ImportError('The reranker needs the "rag" extra: pip install '
                                          '"medley-waters[rag]"') from exc
                    tok = AutoTokenizer.from_pretrained(self.name, padding_side="left")
                    dtype = torch.bfloat16 if device == "cuda" else torch.float32
                    mdl = AutoModelForCausalLM.from_pretrained(self.name, dtype=dtype).to(device).eval()
                    _RERANKERS[key] = (tok, mdl, device, tok.convert_tokens_to_ids("yes"),
                                       tok.convert_tokens_to_ids("no"))
                self._loaded = _RERANKERS[key]
        return self._loaded

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0, dtype=np.float32)
        import torch

        tok, mdl, device, yes, no = self._load()
        pre = tok(self.PREFIX, add_special_tokens=False)["input_ids"]
        suf = tok(self.SUFFIX, add_special_tokens=False)["input_ids"]
        room = self.max_length - len(pre) - len(suf)
        out = []
        for b in range(0, len(texts), self.batch_size):
            pairs = [f"<Instruct>: {self.INSTRUCTION}\n<Query>: {query}\n<Document>: {t}"
                     for t in texts[b:b + self.batch_size]]
            enc = tok(pairs, padding=False, truncation="longest_first", max_length=room,
                      add_special_tokens=False, return_attention_mask=False)
            ids = [pre + x + suf for x in enc["input_ids"]]
            batch = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():  # only the last position's logits (all of them: GBs)
                logits = mdl(**batch, logits_to_keep=1).logits[:, -1, :]
            two = torch.stack([logits[:, no], logits[:, yes]], dim=1).float()
            out.append(torch.softmax(two, dim=1)[:, 1].cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def is_qwen3_reranker(name: str) -> bool:
    return "qwen3-reranker" in str(name).lower()


RANK_SYSTEM = ("You rank search results. Given a question and numbered passages, list the passage "
               "numbers from most to least useful for answering the question, like: [2] > [1] > [3]. "
               "Include every number once. Reply with the ranking only.")
POINT_SYSTEM = ("You judge search results. Rate how useful the passage is for answering the question, "
                "from 0 (unrelated) to 10 (answers it fully). Reply with the number only.")


class LLMReranker:
    """The answering LLM ranks passages (Q-24): listwise windows or pointwise scores."""

    def __init__(self, llm_getter, style: str = "listwise", window: int = 10, max_chars: int = 1000) -> None:
        self._llm_getter = llm_getter
        self.style = style
        self.window = max(2, window)
        self.max_chars = max_chars
        self.calibrated = style == "pointwise"
        self.name = f"llm:{style}"

    @property
    def llm(self):
        return self._llm_getter()

    def _clip(self, t: str) -> str:
        t = " ".join(t.split())
        return t if len(t) <= self.max_chars else t[: self.max_chars] + " ..."

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        if not self.llm.generative:
            raise ValueError("An LLM reranker needs a generative LLM (not --llm extractive)")
        if self.style == "pointwise":
            out = np.zeros(n, dtype=np.float32)
            for i, t in enumerate(texts):
                gen = self.llm.generate(POINT_SYSTEM, [{"role": "user", "content":
                                        f"Question: {query}\n\nPassage:\n{self._clip(t)}\n\nScore (0-10):"}],
                                        max_tokens=8, purpose="rerank-pointwise")
                m = re.search(r"\d+(?:\.\d+)?", gen.text)
                out[i] = min(10.0, float(m.group(0))) / 10.0 if m else 0.0
            return out
        # listwise: sliding window from the end to the start, step = half a window
        order = list(range(n))
        step = max(1, self.window // 2)
        end = n
        while True:
            start = max(0, end - self.window)
            order[start:end] = self._rank_window(query, texts, order[start:end])
            if start == 0:
                break
            end -= step
        scores = np.zeros(n, dtype=np.float32)
        for rank, i in enumerate(order):
            scores[i] = 1.0 - rank / n  # a position score, not a probability
        return scores

    def _rank_window(self, query: str, texts: list[str], ids: list[int]) -> list[int]:
        if len(ids) < 2:
            return ids
        body = "\n\n".join(f"[{k}] {self._clip(texts[i])}" for k, i in enumerate(ids, start=1))
        gen = self.llm.generate(RANK_SYSTEM, [{"role": "user", "content":
                                f"Question: {query}\n\nPassages:\n\n{body}\n\nRanking:"}],
                                max_tokens=8 * len(ids) + 16, purpose="rerank-listwise")
        picked: list[int] = []
        for m in re.findall(r"\[?(\d+)\]?", gen.text):
            k = int(m)
            if 1 <= k <= len(ids) and ids[k - 1] not in picked:
                picked.append(ids[k - 1])
        return picked + [i for i in ids if i not in picked]  # missing ones keep their order


def make_reranker(cfg, llm_getter=None, index=None):
    r = cfg.retrieval
    if not r.reranker:
        return None
    if str(r.reranker).startswith("colbert"):
        from .late_interaction import ColBERTReranker

        model = r.reranker.split(":", 1)[1] if ":" in r.reranker else None
        return ColBERTReranker(cfg, index, model)
    if str(r.reranker).startswith("llm"):
        if llm_getter is None:
            raise ValueError("The llm reranker needs an LLM; open the index with Rag.load")
        style = r.reranker.split(":", 1)[1] if ":" in r.reranker else "listwise"
        return LLMReranker(llm_getter, style, r.llm_rerank_window, r.llm_rerank_chars)
    if is_qwen3_reranker(r.reranker):
        return Qwen3Reranker(r.reranker, cfg.embedding.device)
    return Reranker(r.reranker, cfg.embedding.device)


def _top(lst, chunks, n: int = 10) -> list[list]:
    return [[chunks[i].chunk_id, round(float(s), 4)] for i, s in lst[:n]]


def parse_parts(text: str, question: str, max_parts: int = 3) -> list[str]:
    """Sub-questions from an LLM reply, one per line (numbering and bullets removed)."""
    parts = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)]|sub-?question\s*\d*:)\s*", "", line, flags=re.I).strip().strip('"')
        if len(line.split()) >= 2 and line.lower() not in (p.lower() for p in parts):
            parts.append(line)
    parts = parts[:max_parts]
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()  # noqa: E731
    if len(parts) < 2 or (len(parts) == 1 and norm(parts[0]) == norm(question)):
        return [question]
    return parts


class Retriever:
    def __init__(self, index, config=None, llm_getter=None) -> None:
        self.index = index
        self.config = config or index.config
        self.reranker = make_reranker(self.config, llm_getter, index)
        self._llm_getter = llm_getter
        self._parts: dict[str, list[str]] = {}
        self._haystack: Optional[list[str]] = None

    # ---- exact text (Q-38) ------------------------------------------------------------------
    def find_text(self, text: str, top_k: Optional[int] = None, exclude: set[str] = frozenset()) -> SearchResult:
        """Chunks containing ``text`` literally (case and spacing ignored), most occurrences first."""
        top_k = top_k or self.config.retrieval.top_k
        needle = " ".join(str(text or "").lower().split())
        with trace.span("find-text", "retriever", text=text, input=text) as sp:
            if len(needle) < 2:
                sp.set(found=0, note="text too short")
                return SearchResult(str(text), [], None)
            if self._haystack is None or len(self._haystack) != len(self.index.chunks):
                self._haystack = [" ".join(c.text.lower().split()) for c in self.index.chunks]
            found = []
            for i, hay in enumerate(self._haystack):
                n = hay.count(needle)
                if n and self.index.chunks[i].chunk_id not in exclude:
                    found.append((n, i))
            found.sort(key=lambda t: (-t[0], t[1]))
            hits = []
            for n, i in found[:top_k]:
                c = self.index.chunks[i]
                hits.append(Hit(c.chunk_id, c.doc_id, c.text, c.meta, score=float(n)))
            sp.set(found=len(found), output=[[h.chunk_id, h.score] for h in hits])
        return SearchResult(str(text), hits, None)

    # ---- question splitting (Q-37) -------------------------------------------------------------
    def parts(self, query: str) -> list[str]:
        """Sub-questions of ``query`` for reranking (the query itself when it has one part)."""
        if query in self._parts:
            return self._parts[query]
        llm = self._llm_getter() if self._llm_getter else None
        if llm is None or not llm.generative:
            return [query]
        from .prompts import DECOMPOSE_SYSTEM

        with trace.span("decompose", "span", input=query) as sp:
            gen = llm.generate(DECOMPOSE_SYSTEM, [{"role": "user", "content": f"Question: {query}"}],
                               max_tokens=160, purpose="decompose")
            parts = parse_parts(gen.text, query, max(2, self.config.retrieval.decompose_max_parts))
            sp.set(output=parts)
        self._parts[query] = parts
        return parts

    @property
    def source(self) -> str:
        """text, pages or both (Q-31): auto means both when the index has page vectors."""
        s = self.config.retrieval.source
        has_pages = self.index.page_store is not None and len(self.index.pages) > 0
        if s == "auto":
            return "both" if has_pages else "text"
        if s in ("pages", "both") and not has_pages:
            raise ValueError("This index has no page images. Build it with --visual (ColPali) "
                             "or use --source text")
        return s

    def search(self, query: str, top_k: Optional[int] = None, exclude: set[str] = frozenset()) -> SearchResult:
        with trace.span("search", "retriever", query=query, input=query) as sp:
            source = self.source
            res = (self._search(query, top_k, exclude) if source != "pages"
                   else SearchResult(query, [], None))
            if source in ("pages", "both"):
                res.hits.extend(self.search_pages(query, self.config.retrieval.page_top_k, exclude))
            sp.set(confidence=res.confidence, found=len(res.hits),
                   output=[[h.chunk_id, round(h.score, 4)] for h in res.hits])
            return res

    def _search(self, query, top_k, exclude) -> SearchResult:
        r = self.config.retrieval
        top_k = top_k or r.top_k
        idx = self.index
        lists: dict[str, list[tuple[int, float]]] = {}
        if r.dense and idx.store is not None and len(idx.store):
            with trace.span("dense", "retriever", model=self.config.embedding.model) as sp:
                q = idx.embedder.encode_queries([query])[0]
                lists["dense"] = idx.store.search(q, r.candidates)
                sp.set(candidates={"dense": _top(lists["dense"], idx.chunks)})
        if r.bm25 and idx.bm25 is not None:
            with trace.span("bm25", "retriever") as sp:
                lists["bm25"] = idx.bm25.search(query, r.candidates)
                sp.set(candidates={"bm25": _top(lists["bm25"], idx.chunks)})
        if r.colbert and idx.colbert is not None and len(idx.colbert):
            from .late_interaction import encoder_from_config, search_mode

            c = self.config.colbert
            mode = search_mode(self.config, idx.colbert)
            with trace.span("colbert", "retriever", model=c.model, search=mode) as sp:
                q = encoder_from_config(self.config).encode_queries([query])[0]
                lists["colbert"] = idx.colbert.search(q, r.candidates, mode, c.nprobe, c.centroid_candidates)
                sp.set(candidates={"colbert": _top(lists["colbert"], idx.chunks)}, query_tokens=len(q))
        if not lists:
            return SearchResult(query, [], None)
        with trace.span("fuse", "span", method=r.fusion if len(lists) > 1 else "single list") as sp:
            fused = self._fuse(lists)
            fused = [(i, s) for i, s in fused if idx.chunks[i].chunk_id not in exclude]
            sp.set(candidates={"fused": _top(fused, idx.chunks)})
        raw = {name: dict(lst) for name, lst in lists.items()}
        hits = []
        llm_rr = isinstance(self.reranker, LLMReranker)
        pool = (r.llm_rerank_candidates if llm_rr else r.rerank_candidates) if self.reranker else top_k
        for i, s in fused[: max(pool, top_k)]:
            c = idx.chunks[i]
            hits.append(Hit(c.chunk_id, c.doc_id, c.text, c.meta, score=s, fused=s,
                            dense=raw.get("dense", {}).get(i), bm25=raw.get("bm25", {}).get(i),
                            colbert=raw.get("colbert", {}).get(i)))
        confidence = None
        if self.reranker and hits:
            name = getattr(self.reranker, "name", "reranker")
            parts = [query]
            if r.decompose and not llm_rr:
                parts = self.parts(query)
            with trace.span("rerank", "retriever", reranker=name, scored=len(hits),
                            **({"parts": parts} if len(parts) > 1 else {})) as sp:
                texts = [self._rerank_text(h) for h in hits]

                def score(q):
                    return np.asarray(self.reranker.score_hits(q, hits, texts) if hasattr(self.reranker, "score_hits")
                                      else self.reranker.score(q, texts), dtype=np.float64)

                scores = np.mean([score(q) for q in parts], axis=0)
                for h, s in zip(hits, scores):
                    h.rerank = float(s)
                    h.score = float(s)
                hits.sort(key=lambda h: -h.score)
                if getattr(self.reranker, "calibrated", True):
                    confidence = hits[0].score
                sp.set(candidates={"reranked": [[h.chunk_id, round(h.score, 4)] for h in hits[:10]]},
                       confidence=confidence)
        return SearchResult(query, hits[:top_k], confidence)

    def search_pages(self, query: str, top: int, exclude: set[str] = frozenset()) -> list[Hit]:
        """ColPali (Q-30): the pages whose patch vectors best match the query tokens."""
        idx = self.index
        if idx.page_store is None or not len(idx.pages):
            return []
        from .visual import get_encoder

        v = self.config.visual
        with trace.span("pages", "retriever", model=v.model) as sp:
            q = get_encoder(v.model, v.device, v.batch_size).encode_queries([query])[0]
            skip = {i for i, p in enumerate(idx.pages) if p["page_id"] in exclude} if exclude else None
            found = idx.page_store.search(q, top, "exact", exclude=skip)
            sp.set(candidates={"pages": [[idx.pages[i]["page_id"], round(s, 4)] for i, s in found]},
                   query_tokens=len(q))
        hits = []
        for i, s in found:
            p = idx.pages[i]
            meta = {"source": p["source"], "title": p["title"], "page": p["page"], "kind": "page",
                    "image": str((idx.folder / p["image"]).resolve())}
            hits.append(Hit(p["page_id"], p["doc_id"], p.get("text") or "", meta, score=s, colpali=s))
        return hits

    @staticmethod
    def _rerank_text(h: Hit) -> str:
        head = h.meta.get("heading") or ""
        title = h.meta.get("title") or ""
        prefix = " > ".join(p for p in (title, head) if p and p not in h.text[:200])
        if h.meta.get("context"):  # contextual retrieval (Q-21)
            prefix = f"{prefix}\n{h.meta['context']}" if prefix else h.meta["context"]
        return f"{prefix}\n{h.text}" if prefix else h.text

    def _fuse(self, lists: dict[str, list[tuple[int, float]]]) -> list[tuple[int, float]]:
        r = self.config.retrieval
        scores: dict[int, float] = {}
        if len(lists) == 1:
            return list(next(iter(lists.values())))
        if r.fusion == "rrf":
            for lst in lists.values():
                for rank, (i, _) in enumerate(lst):
                    scores[i] = scores.get(i, 0.0) + 1.0 / (r.rrf_k + rank + 1)
        else:
            weights = {"dense": r.dense_weight, "bm25": 1.0 - r.dense_weight, "colbert": r.colbert_weight}
            for name, lst in lists.items():
                if not lst:
                    continue
                vals = np.array([s for _, s in lst], dtype=np.float64)
                lo, hi = vals.min(), vals.max()
                for (i, s) in lst:
                    norm = (s - lo) / (hi - lo) if hi > lo else 1.0
                    scores[i] = scores.get(i, 0.0) + weights[name] * norm
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
