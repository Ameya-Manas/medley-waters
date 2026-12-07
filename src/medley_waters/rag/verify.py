"""Checking statements against sources: citation verification (SPEC Q-23) and the
faithfulness / context-recall metrics of evaluation (Q-15, Q-19).

An answer is split into sentences. Each sentence that makes a claim is checked against
the sources it cites, [n], with one of two verifiers:

- ``llm`` (default): the configured LLM gets the sources and a numbered list of the
  sentences and returns a supported / not supported verdict for each, in one call;
- ``nli``: a small local natural-language-inference model
  (``cross-encoder/nli-deberta-v3-xsmall``) scores whether each cited passage *entails*
  the sentence. No LLM call, runs on a CPU; it is stricter about paraphrase than an LLM.

A sentence gets one status:

- ``supported``: its cited sources support it;
- ``unsupported``: they do not (or it cites a source number that was never shown);
- ``uncited``: it cites nothing; ``supported_by_any`` says whether any source would
  have supported it.

Sentences without a claim (very short, or "I couldn't find this...") are not checked.
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Optional, Sequence

import numpy as np

from . import trace
from .prompts import VERIFY_SYSTEM

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_NLI: dict[tuple, Any] = {}
_NLI_LOCK = threading.Lock()


def cited_numbers(text: str) -> list[int]:
    out: list[int] = []
    for group in _CITE.findall(text):
        for n in re.findall(r"\d+", group):
            if int(n) not in out:
                out.append(int(n))
    return out


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:!?])", r"\1", _CITE.sub("", text)).strip()


def split_sentences(text: str) -> list[str]:
    """Sentences of an answer, each keeping the citations that follow it."""
    pieces: list[str] = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        # split after . ! ? (and any citations right after them) followed by space
        parts = re.split(r"(?<=[.!?])((?:\s*\[\d+(?:\s*,\s*\d+)*\])*)\s+(?=[\"'(\[A-Z0-9*-])", block)
        # re.split with a group returns [text, cites, text, cites, ...]
        buf = ""
        for i, p in enumerate(parts):
            if i % 2 == 0:
                buf = (buf + " " + p).strip() if buf else p
            else:
                buf = (buf + (p or "")).strip()
                pieces.append(buf)
                buf = ""
        if buf:
            pieces.append(buf)
    # a piece that is only citations belongs to the sentence before it
    out: list[str] = []
    for p in pieces:
        if out and not strip_citations(p):
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


def is_claim(sentence: str) -> bool:
    bare = strip_citations(sentence).strip(" -*#:")
    if len(re.findall(r"\w+", bare)) < 3:
        return False
    low = bare.lower()
    return not (low.startswith("i couldn't find") or low.startswith("i could not find")
                or low.startswith("insufficient") or low.startswith("sources:"))


# ---- verifiers -------------------------------------------------------------------------------
def _parse_verdicts(text: str, n: int) -> list[Optional[bool]]:
    out: list[Optional[bool]] = [None] * n
    m = re.search(r"\{.*\}", text, re.S)
    data = None
    if m:
        try:
            data = json.loads(m.group(0))
        except ValueError:
            data = None
    items = data.get("verdicts") if isinstance(data, dict) else None
    if isinstance(items, list):
        for k, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            idx = item.get("id", k + 1)
            try:
                idx = int(idx) - 1
            except (TypeError, ValueError):
                continue
            if 0 <= idx < n:
                v = item.get("supported")
                out[idx] = v if isinstance(v, bool) else (str(v).lower() in ("true", "yes", "1"))
        return out
    # fallback: lines like "1: yes" / "2. supported"
    for line in text.splitlines():
        mm = re.match(r"\s*(\d+)\s*[:.)-]\s*(\w+)", line)
        if mm and 0 < int(mm.group(1)) <= n:
            word = mm.group(2).lower()
            out[int(mm.group(1)) - 1] = word in ("yes", "true", "supported")
    return out


def llm_verify(llm, statements: Sequence[str], sources: Sequence[Sequence[int]],
               passages: dict[int, str], batch: int = 12, purpose: str = "verify") -> list[Optional[bool]]:
    """Verdicts for statements, each checked against the given source numbers."""
    out: list[Optional[bool]] = []
    for start in range(0, len(statements), batch):
        part = list(range(start, min(len(statements), start + batch)))
        used = sorted({n for i in part for n in sources[i] if n in passages})
        src = "\n\n".join(f"[{n}] {passages[n].strip()}" for n in used)
        lines = []
        for k, i in enumerate(part, start=1):
            refs = "".join(f"[{n}]" for n in sources[i] if n in passages) or "none"
            lines.append(f"{k}. (sources: {refs}) {strip_citations(statements[i])}")
        gen = llm.generate(VERIFY_SYSTEM, [{"role": "user", "content":
                           f"Sources:\n\n{src}\n\nStatements:\n" + "\n".join(lines)}],
                           max_tokens=24 * len(part) + 64, purpose=purpose)
        out.extend(_parse_verdicts(gen.text, len(part)))
    return out


class NLIVerifier:
    """Entailment probability from a cross-encoder NLI model (premise = passage)."""

    def __init__(self, name: str, device: str = "auto") -> None:
        self.name = name
        self.device_policy = device

    def _model(self):
        from .embedders import resolve_device

        device = resolve_device(self.device_policy)
        key = (self.name, device)
        with _NLI_LOCK:
            if key not in _NLI:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:
                    raise ImportError('The nli verifier needs the "rag" extra: pip install '
                                      '"medley-waters[rag]"') from exc
                model = CrossEncoder(self.name, device=device, max_length=512)
                labels = {str(v).lower(): int(k) for k, v in model.model.config.id2label.items()}
                ent = next((i for name, i in labels.items() if name.startswith("entail")), 1)
                _NLI[key] = (model, ent)
            return _NLI[key]

    @staticmethod
    def _windows(passage: str, size: int = 3) -> list[str]:
        sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", passage) if s.strip()]
        if len(sents) <= size:
            return [passage]
        return [" ".join(sents[i:i + size]) for i in range(0, len(sents) - size + 1, max(1, size - 1))]

    def entailment(self, premises: Sequence[str], hypothesis: str) -> float:
        model, ent = self._model()
        pairs = [(w, hypothesis) for p in premises for w in self._windows(p)]
        if not pairs:
            return 0.0
        logits = np.asarray(model.predict(pairs, show_progress_bar=False, apply_softmax=False),
                            dtype=np.float64).reshape(len(pairs), -1)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        return float(probs[:, ent].max())


def nli_verify(verifier: NLIVerifier, statements, sources, passages, threshold: float = 0.5):
    out, scores = [], []
    for st, refs in zip(statements, sources):
        prem = [passages[n] for n in refs if n in passages]
        with trace.span("nli", "evaluator", model=verifier.name, statement=strip_citations(st)) as sp:
            p = verifier.entailment(prem, strip_citations(st)) if prem else 0.0
            sp.set(entailment=p)
        scores.append(p)
        out.append(p >= threshold)
    return out, scores


# ---- answer check ----------------------------------------------------------------------------
def verify_answer(answer: str, passages: dict[int, str], llm=None, verifier: str = "llm",
                  nli: Optional[NLIVerifier] = None, threshold: float = 0.5) -> dict[str, Any]:
    """Statuses for every claim sentence of ``answer``; ``passages`` maps [n] to text."""
    claims = []
    for s in split_sentences(answer):
        if is_claim(s):
            claims.append({"sentence": strip_citations(s), "cites": cited_numbers(s), "raw": s})
    with trace.span("verify-citations", "evaluator", verifier=verifier, claims=len(claims)) as sp:
        if not claims:
            sp.set(note="no claims to check")
            return {"claims": [], "checked": 0, "supported": 0, "unsupported": 0, "uncited": 0,
                    "supported_share": None, "verifier": verifier}
        # cited claims against their sources; uncited ones against all sources
        statements = [c["raw"] for c in claims]
        refs = [[n for n in c["cites"] if n in passages] or ([] if c["cites"] else sorted(passages))
                for c in claims]
        if verifier == "nli":
            nli = nli or NLIVerifier("cross-encoder/nli-deberta-v3-xsmall")
            verdicts, scores = nli_verify(nli, statements, refs, passages, threshold)
        else:
            if llm is None or not llm.generative:
                sp.set(note="the llm verifier needs a generative LLM; skipped")
                return {"claims": [], "checked": 0, "supported": 0, "unsupported": 0, "uncited": 0,
                        "supported_share": None, "verifier": verifier,
                        "note": "citation check skipped: needs a generative LLM or verifier nli"}
            verdicts = llm_verify(llm, statements, refs, passages)
            scores = [None] * len(claims)
        counts = {"supported": 0, "unsupported": 0, "uncited": 0}
        for c, v, sc in zip(claims, verdicts, scores):
            del c["raw"]
            bad = [n for n in c["cites"] if n not in passages]
            if not c["cites"]:
                c["status"] = "uncited"
                c["supported_by_any"] = v
            elif bad:
                c["status"] = "unsupported"
                c["reason"] = f"cites source {bad[0]}, which was not given"
            elif v is None:
                c["status"] = "unchecked"
            else:
                c["status"] = "supported" if v else "unsupported"
            if sc is not None:
                c["entailment"] = round(sc, 4)
            if c["status"] in counts:
                counts[c["status"]] += 1
        checked = sum(1 for c in claims if c["status"] != "unchecked")
        share = counts["supported"] / checked if checked else None
        sp.set(verdicts=[[c["status"], c["sentence"][:120]] for c in claims], supported_share=share)
    return {"claims": claims, "checked": checked, **counts,
            "supported_share": None if share is None else round(share, 4), "verifier": verifier}


def flagged(check: dict[str, Any]) -> list[dict]:
    """Claims a reader should not trust: unsupported, or uncited and supported by nothing."""
    return [c for c in check.get("claims", []) if c["status"] == "unsupported"
            or (c["status"] == "uncited" and c.get("supported_by_any") is False)]
