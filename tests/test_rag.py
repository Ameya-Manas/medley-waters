"""Acceptance tests for SPEC section Q (retrieval-augmented generation) and L-10.

Most tests use the ``hashing`` embedder, no reranker and a scripted LLM, so they run in
seconds without downloads. ``test_real_models`` checks the default embedder and reranker.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from medley_waters.cli import main
from medley_waters.rag import Rag, RagConfig
from medley_waters.rag.bm25 import BM25Index
from medley_waters.rag.chunking import count_tokens, split_text
from medley_waters.rag.config import ChunkingConfig
from medley_waters.rag.index import RagIndex
from medley_waters.rag.llm import LLM, Generation, choose_provider
from medley_waters.rag.loaders import discover, parse_file
from medley_waters.rag.pipeline import _parse_action
from medley_waters.rag.retrieval import SearchResult

FAST = {"embedding.model": "hashing", "retrieval.reranker": None, "llm.provider": "extractive"}


# ---- fixtures and helpers ---------------------------------------------------------------
def _minimal_pdf(pages: list[str]) -> bytes:
    """A valid PDF with one line of text per page (no PDF library needed)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        content = len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


@pytest.fixture()
def docs(tmp_path):
    d = tmp_path / "my docs"  # a space in the path, as on many Windows machines
    (d / "sub").mkdir(parents=True)
    (d / "returns.md").write_text(
        "# Returns policy\n\nCustomers may return items within 30 days of delivery. Refunds go to the "
        "original payment method within 5 business days.\n\n## Damaged items\n\nIf an item arrives "
        "damaged, email support with a photo and we ship a replacement free of charge.\n", encoding="utf-8")
    (d / "warehouse.txt").write_text(
        "The warehouse in Pune opens at 9 AM and closes at 6 PM. Error code E1042 means the barcode "
        "scanner lost its connection; restart the scanner hub.\n", encoding="utf-8")
    (d / "staff.csv").write_text("name,role,city\nAsha,engineer,Pune\nRavi,manager,Delhi\n", encoding="utf-8")
    (d / "sub" / "faq.html").write_text(
        "<html><head><title>FAQ</title><script>var secret = 1;</script></head><body><h1>Shipping</h1>"
        "<p>Standard shipping takes 3 to 5 days.</p></body></html>", encoding="utf-8")
    (d / "ignored.xyz").write_text("not a document", encoding="utf-8")
    return d


class ScriptedLLM(LLM):
    """Replies from a list (or a function of the messages); records every call."""
    provider, model = "scripted", "v1"

    def __init__(self, replies):
        self.replies = list(replies) if not callable(replies) else replies
        self.calls = []

    def generate(self, system, messages, max_tokens=1024):
        self.calls.append((system, messages))
        if callable(self.replies):
            text = self.replies(system, messages)
        else:
            text = self.replies.pop(0) if self.replies else "done [1]"
        return Generation(text, 10, 5)


class FixedConfidence:
    """Stands in for the cross-encoder: every passage gets the same score."""

    def __init__(self, value):
        self.value = value

    def score(self, query, texts):
        return np.full(len(texts), self.value, dtype=np.float32)


def _rag(docs, tmp_path, llm=None, **overrides):
    rag = Rag.build([str(docs)], tmp_path / "idx", **{**FAST, **overrides})
    if llm is not None:
        rag._llm = llm
    return rag


# ---- Q-1 .. Q-3 configuration ------------------------------------------------------------
def test_config_defaults_yaml_and_errors(tmp_path):
    cfg = RagConfig()
    assert (cfg.chunking.chunk_size, cfg.chunking.chunk_overlap, cfg.retrieval.top_k) == (250, 25, 10) and cfg.retrieval.fusion == "rrf"
    assert cfg.retrieval.reranker == "cross-encoder/ettin-reranker-17m-v1" and cfg.agent.mode == "auto"
    assert cfg.cache.answers and cfg.cache.memory and not cfg.cache.semantic and not cfg.cache.long_term_memory
    assert main(["rag", "init", "-o", str(tmp_path / "rag.yaml")]) == 0
    back = RagConfig.from_dict(__import__("yaml").safe_load((tmp_path / "rag.yaml").read_text()))
    assert back.to_dict() == cfg.to_dict()
    with pytest.raises(ValueError, match="Unknown setting chunking.size"):
        RagConfig().update({"chunking": {"size": 3}})
    with pytest.raises(ValueError, match="llm.provider must be one of"):
        RagConfig().update({"llm.provider": "gpt"})
    with pytest.raises(ValueError, match="at least one retriever"):
        RagConfig().update({"retrieval.bm25": False, "retrieval.dense": False})


def test_stored_settings_and_index_only_overrides(docs, tmp_path, monkeypatch):
    rag = _rag(docs, tmp_path, **{"chunking.chunk_size": 120})
    stored = RagConfig.from_dict(__import__("yaml").safe_load((tmp_path / "idx" / "config.yaml").read_text()))
    assert stored.chunking.chunk_size == 120
    assert all(os.path.isabs(p) for p in stored.documents.paths)  # Q-3
    Rag.load(tmp_path / "idx", **{"retrieval.top_k": 2, "agent.mode": "fast"})  # query-time: fine
    with pytest.raises(ValueError, match="re-run `mw rag index`"):
        Rag.load(tmp_path / "idx", **{"chunking.chunk_size": 300})
    # a later index run from another folder finds the documents again
    monkeypatch.chdir(tmp_path)
    assert Rag.build(None, tmp_path / "idx").last_report["unchanged"] == rag.last_report["documents"]


# ---- Q-4 documents ---------------------------------------------------------------------------
def test_loaders_formats(docs, tmp_path):
    import docx

    files = discover([str(docs)], RagConfig().documents.extensions)
    names = sorted(f.name for f in files)
    assert names == ["faq.html", "returns.md", "staff.csv", "warehouse.txt"]
    html = parse_file(docs / "sub" / "faq.html")
    assert html.title == "FAQ" and "secret" not in html.sections[0].text
    assert "Standard shipping" in html.sections[0].text
    csv = parse_file(docs / "staff.csv")
    assert [s.meta["row"] for s in csv.sections] == [1, 2]
    assert csv.sections[1].text == "name: Ravi\nrole: manager\ncity: Delhi"
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(_minimal_pdf(["Pump pressure is 3 bar.", "Filter changes every 6 months."]))
    p = parse_file(pdf)
    assert [s.meta["page"] for s in p.sections] == [1, 2] and "Filter" in p.sections[1].text
    d = docx.Document()
    d.add_heading("Leave policy", level=1)
    d.add_paragraph("Employees get 24 days of paid leave.")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Sick days", "12"
    d.save(tmp_path / "hr.docx")
    w = parse_file(tmp_path / "hr.docx")
    assert w.title == "Leave policy" and "24 days" in w.sections[0].text and "Sick days | 12" in w.sections[0].text
    (tmp_path / "items.jsonl").write_text('{"sku": "A1", "price": 3}\n{"sku": "B2", "price": 5}\n')
    j = parse_file(tmp_path / "items.jsonl")
    assert len(j.sections) == 2 and "sku: B2" in j.sections[1].text


def test_broken_file_is_reported_not_fatal(docs, tmp_path):
    (docs / "broken.pdf").write_bytes(b"%PDF-1.4 this is not really a pdf")
    rag = _rag(docs, tmp_path)
    failed = rag.last_report["failed"]
    assert len(failed) == 1 and next(iter(failed)).endswith("broken.pdf")
    assert rag.last_report["documents"] == 4


# ---- Q-5 chunking --------------------------------------------------------------------------
def test_chunking_sizes_overlap_and_coverage():
    para = " ".join(f"Sentence number {i} talks about topic {i % 7} in some detail." for i in range(120))
    text = "\n\n".join([para[:2000], para[2000:4000], para[4000:]])
    cfg = ChunkingConfig(chunk_size=80, chunk_overlap=15)
    chunks = split_text(text, cfg)
    assert len(chunks) > 5
    assert all(count_tokens(c) <= 80 for c in chunks)
    words = set(text.split())
    assert words == set(" ".join(chunks).split())  # nothing lost
    shared = [len(set(a.split()[-12:]) & set(b.split()[:20])) for a, b in zip(chunks, chunks[1:])]
    assert sum(1 for s in shared if s) >= len(shared) // 2  # neighbours overlap
    fixed = split_text(text, ChunkingConfig(strategy="fixed", chunk_size=50, chunk_overlap=0))
    assert all(count_tokens(c) <= 50 for c in fixed)
    assert split_text(text, ChunkingConfig(strategy="none", chunk_size=50, chunk_overlap=0)) == [text]


def test_chunks_keep_citation_metadata(docs, tmp_path):
    rag = _rag(docs, tmp_path, **{"chunking.chunk_size": 20, "chunking.chunk_overlap": 0})
    by_heading = {c.meta.get("heading") for c in rag.index.chunks if c.meta["source"].endswith("returns.md")}
    assert {"Returns policy", "Damaged items"} <= by_heading
    rows = [c.meta.get("row") for c in rag.index.chunks if c.meta["source"].endswith("staff.csv")]
    assert rows == [1, 2]


# ---- Q-6, Q-7, Q-10 retrieval ---------------------------------------------------------------
def test_bm25_ranks_exact_terms():
    bm = BM25Index().fit(["the scanner shows error E1042", "error codes overview", "lunch menu"])
    hits = bm.search("E1042", 3)
    assert hits[0][0] == 0 and len(hits) == 1
    assert bm.search("nothing matches", 3) == []


def test_hybrid_fusion_and_bm25_only(docs, tmp_path):
    rag = _rag(docs, tmp_path)
    hits = rag.search("error E1042 scanner", top_k=3)
    assert hits[0]["source"].endswith("warehouse.txt")
    assert hits[0]["scores"]["bm25"] is not None and hits[0]["scores"]["dense"] is not None
    # rrf: a chunk found by both retrievers outranks one found by a single list
    assert hits[0]["scores"]["fused"] == pytest.approx(2 / 61, abs=1e-4)
    kw = Rag.build([str(docs)], tmp_path / "kw", **{**FAST, "retrieval.dense": False})
    assert not (tmp_path / "kw" / "vectors.npy").exists()
    assert kw.search("Delhi", 1)[0]["text"].endswith("city: Delhi")
    w = Rag.load(tmp_path / "idx", **{"retrieval.fusion": "weighted"})
    assert w.search("refunds payment", 1)[0]["source"].endswith("returns.md")


def test_reranker_sets_order_and_confidence(docs, tmp_path):
    rag = _rag(docs, tmp_path)

    class ByLength:
        def score(self, query, texts):
            return np.array([min(1.0, len(t) / 1000) for t in texts], dtype=np.float32)

    rag.retriever.reranker = ByLength()
    res = rag.retriever.search("shipping", 3)
    scores = [h.rerank for h in res.hits]
    assert scores == sorted(scores, reverse=True) and res.confidence == scores[0]


# ---- Q-8, Q-9 indexing -------------------------------------------------------------------------
def test_incremental_indexing(docs, tmp_path):
    rag = _rag(docs, tmp_path)
    first = rag.last_report
    assert first["changed"] == 4 and first["embedded"] == first["chunks"]
    again = Rag.build(None, tmp_path / "idx").last_report
    assert again["changed"] == 0 and again["embedded"] == 0 and not again["content_changed"]
    assert again["fingerprint"] == first["fingerprint"]
    # touching a file without changing it: re-hashed, not re-parsed
    os.utime(docs / "staff.csv", (time.time() + 5, time.time() + 5))
    assert Rag.build(None, tmp_path / "idx").last_report["changed"] == 0
    # one changed, one removed, one added
    (docs / "warehouse.txt").write_text("The warehouse in Pune now closes at 8 PM.", encoding="utf-8")
    (docs / "staff.csv").unlink()
    (docs / "new.md").write_text("# Holidays\n\nThe office is closed on 26 January.", encoding="utf-8")
    rep = Rag.build(None, tmp_path / "idx").last_report
    assert (rep["changed"], rep["removed"], rep["documents"]) == (2, 1, 4)
    assert rep["embedded"] == 2 and rep["content_changed"] and rep["fingerprint"] != first["fingerprint"]
    idx = RagIndex.load(tmp_path / "idx")
    assert not any(c.meta["source"].endswith("staff.csv") for c in idx.chunks)
    assert idx.vectors.shape[0] == len(idx.chunks)
    # vectors still match their chunks after the shuffle
    from medley_waters.rag.embedders import HashingEmbedder

    fresh = HashingEmbedder().encode_documents([c.text for c in idx.chunks])
    assert np.allclose(fresh, idx.vectors, atol=1e-6)
    # a chunking change re-chunks everything
    rep = Rag.build(None, tmp_path / "idx", **{"chunking.chunk_size": 30,
                                                  "chunking.chunk_overlap": 5}).last_report
    assert rep["changed"] == 4


def test_ray_parallel_indexing_matches_local(docs, tmp_path):
    import ray

    ray.init(num_cpus=2, ignore_reinit_error=True, include_dashboard=False)
    local = _rag(docs, tmp_path)
    par = Rag.build([str(docs)], tmp_path / "par", **{**FAST, "indexing.parallel": "on",
                                                       "indexing.files_per_task": 2})
    assert [c.chunk_id for c in par.index.chunks] == [c.chunk_id for c in local.index.chunks]
    assert np.allclose(par.index.vectors, local.index.vectors, atol=1e-6)


# ---- Q-11 modes -----------------------------------------------------------------------------------
def test_fast_mode_cites_sources(docs, tmp_path):
    llm = ScriptedLLM(["Refunds take 5 business days [1]."])
    rag = _rag(docs, tmp_path, llm)
    out = rag.ask("How long do refunds take?", mode="fast")
    assert out["answer"] == "Refunds take 5 business days [1]." and out["mode_used"] == "fast"
    assert out["sources"][0]["cited"] and not any(s["cited"] for s in out["sources"][1:])
    assert out["sources"][0]["source"].endswith("returns.md")
    system, messages = llm.calls[0]
    assert "[1]" in messages[-1]["content"] and "Question: How long do refunds take?" in messages[-1]["content"]


def test_auto_escalates_on_low_confidence(docs, tmp_path):
    llm = ScriptedLLM(['{"action": "search", "query": "warehouse closing time"}',
                       '{"action": "answer", "answer": "It closes at 6 PM [2]."}'])
    rag = _rag(docs, tmp_path, llm)
    rag.retriever.reranker = FixedConfidence(0.1)
    out = rag.ask("When can I pick things up?", mode="auto", use_cache=False)
    assert out["mode_used"] == "agent" and out["escalated"]
    assert "below 0.35" in out["escalation_reason"]
    assert [s["query"] for s in out["steps"]] == ["When can I pick things up?", "warehouse closing time"]
    numbers = [s["n"] for s in out["sources"]]
    assert numbers == list(range(1, len(numbers) + 1))
    assert len({s["chunk_id"] for s in out["sources"]}) == len(numbers)  # no passage twice


def test_auto_stays_fast_when_confident_and_escalates_on_insufficient(docs, tmp_path):
    rag = _rag(docs, tmp_path, ScriptedLLM(["Five business days [1]."]))
    rag.retriever.reranker = FixedConfidence(0.9)
    assert rag.ask("How long do refunds take?", use_cache=False)["mode_used"] == "fast"
    llm = ScriptedLLM(["INSUFFICIENT: the closing time on Sundays",
                       '{"action": "answer", "answer": "The sources give no Sunday hours."}'])
    rag._llm = llm
    out = rag.ask("When does the warehouse close on Sundays?", use_cache=False)
    assert out["mode_used"] == "agent" and "not enough" in out["escalation_reason"]
    assert "Sunday" in out["escalation_reason"]


def test_agent_step_cap_and_forced_answer(docs, tmp_path):
    def always_search(system, messages):
        if "Stop searching" in messages[-1]["content"]:
            return '{"action": "search", "query": "still searching"}'  # ignores the stop
        return '{"action": "search", "query": "more %d"}' % len(messages)

    llm = ScriptedLLM(always_search)
    rag = _rag(docs, tmp_path, llm, **{"agent.max_steps": 2})
    out = rag.ask("Tell me everything", mode="agent", use_cache=False)
    assert len(out["steps"]) == 3  # the seed search + 2 agent searches
    assert out["mode_used"] == "agent"
    assert any("Stop searching" in m["content"] for m in llm.calls[-2][1] if m["role"] == "user")


def test_agent_falls_back_to_text_and_not_found(docs, tmp_path):
    rag = _rag(docs, tmp_path, ScriptedLLM(["Plain text answer without JSON [1]."]))
    assert rag.ask("Refund time?", mode="agent", use_cache=False)["answer"].startswith("Plain text")
    rag._llm = ScriptedLLM(['{"action": "answer", "answer": "INSUFFICIENT: no salary data"}'])
    out = rag.ask("What is the CEO salary?", mode="agent", use_cache=False)
    assert out["answer"].startswith("I couldn't find this in the documents")


def test_parse_action_handles_prose_and_fences():
    assert _parse_action('Sure!\n```json\n{"action": "search", "query": "a {b}"}\n```') == \
        {"action": "search", "query": "a {b}"}
    assert _parse_action('{"note": 1} then {"action": "answer", "answer": "x"}')["action"] == "answer"
    assert _parse_action("no json here") is None


def test_extractive_answer_without_llm(docs, tmp_path):
    rag = _rag(docs, tmp_path)
    out = rag.ask("What does error E1042 mean?")
    assert "barcode scanner lost its connection" in out["answer"] and "[1]" in out["answer"]
    assert out["mode_used"] == "extractive" and out["sources"][0]["cited"]
    assert rag.ask("What does error E1042 mean?", mode="agent", use_cache=False)["note"]


def test_provider_selection(monkeypatch):
    import medley_waters.rag.llm as llm_mod

    cfg = RagConfig().llm
    monkeypatch.setattr(llm_mod, "ollama_models", lambda *a, **k: ["qwen2.5:3b"])
    assert choose_provider(cfg) == "ollama"
    monkeypatch.setattr(llm_mod, "ollama_models", lambda *a, **k: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert choose_provider(cfg) == "anthropic"
    cfg.allow_api = False  # --local-only
    assert choose_provider(cfg) in ("hf", "extractive")
    cfg.provider = "openai"
    assert choose_provider(cfg) == "openai"


def test_api_providers_build_requests(monkeypatch):
    from types import SimpleNamespace

    from medley_waters.rag.llm import AnthropicLLM, OpenAILLM

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    seen = {}

    def fake_claude(**kw):
        seen["claude"] = kw
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="Hi [1]")],
                               usage=SimpleNamespace(input_tokens=3, output_tokens=2))

    a = AnthropicLLM(None)
    monkeypatch.setattr(a.client.beta.messages, "create", fake_claude)
    g = a.generate("sys", [{"role": "user", "content": "q"}], 100)
    assert g.text == "Hi [1]" and seen["claude"]["model"] == "claude-opus-5-5"
    assert seen["claude"]["system"] == "sys" and seen["claude"]["fallbacks"] == "default"

    def fake_openai(**kw):
        seen["openai"] = kw
        msg = SimpleNamespace(content="Yo [2]")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    o = OpenAILLM(None, None, 0.0)
    monkeypatch.setattr(o.client.chat.completions, "create", fake_openai)
    assert o.generate("sys", [{"role": "user", "content": "q"}]).text == "Yo [2]"
    assert seen["openai"]["messages"][0] == {"role": "system", "content": "sys"}
    assert "temperature" not in seen["openai"]


# ---- Q-12, Q-13 caches and memory ----------------------------------------------------------
def test_answer_cache_and_invalidation(docs, tmp_path):
    llm = ScriptedLLM(lambda s, m: f"answer {len(llm.calls)} [1]")
    rag = _rag(docs, tmp_path, llm, **{"cache.memory": False})
    first = rag.ask("How long do refunds take?", mode="fast")
    again = rag.ask("how long do refunds take", mode="fast")  # case and punctuation ignored
    assert again["cached"] == "exact" and again["answer"] == first["answer"] and len(llm.calls) == 1
    assert rag.ask("How long do refunds take?", mode="fast", use_cache=False)["cached"] is None
    # a document change invalidates the cache
    (docs / "returns.md").write_text("# Returns\n\nRefunds take 10 business days.", encoding="utf-8")
    rag2 = Rag.build(None, tmp_path / "idx")
    rag2._llm = llm
    assert rag2.ask("How long do refunds take?", mode="fast")["cached"] is None


def test_semantic_cache_opt_in(docs, tmp_path):
    llm = ScriptedLLM(lambda s, m: "five days [1]")
    rag = _rag(docs, tmp_path, llm, **{"cache.memory": False, "cache.semantic": True,
                                        "cache.semantic_threshold": 0.8})
    rag.ask("How long do refunds take to arrive?", mode="fast")
    out = rag.ask("How long do the refunds take to arrive?", mode="fast")
    assert out["cached"] == "semantic" and out["cache_similarity"] >= 0.8


def test_conversation_memory_rewrites_follow_ups(docs, tmp_path):
    def reply(system, messages):
        if system.startswith("Rewrite"):
            return "When does the Pune warehouse close?"
        return "At 6 PM [1]."

    llm = ScriptedLLM(reply)
    rag = _rag(docs, tmp_path, llm)
    rag.ask("Where is the warehouse?", mode="fast", session="s1")
    out = rag.ask("When does it close?", mode="fast", session="s1")
    assert out["query"] == "When does the Pune warehouse close?"
    last_messages = llm.calls[-1][1]
    assert last_messages[0] == {"role": "user", "content": "Where is the warehouse?"}
    # another session has no history; a standalone question is not rewritten
    out = rag.ask("When does the warehouse close?", mode="fast", session="s2")
    assert out["query"] == "When does the warehouse close?"
    assert rag.forget("s1") == 2 and rag.memory.history("s1", 6) == []


def test_long_term_memory_opt_in(docs, tmp_path):
    llm = ScriptedLLM(lambda s, m: "ok [1]")
    rag = _rag(docs, tmp_path, llm, **{"cache.long_term_memory": True, "cache.answers": False})
    rag.ask("What is the refund policy for damaged items?", mode="fast", session="old")
    rag.ask("What is the refund policy for damaged items please", mode="fast", session="new")
    assert "Notes from earlier conversations" in llm.calls[-1][1][-1]["content"]


# ---- Q-15 evaluation ------------------------------------------------------------------------
def test_evaluation_retrieval_and_faithfulness(docs, tmp_path):
    rag = _rag(docs, tmp_path)
    rep = rag.evaluate(n_questions=4, answers=False)
    assert rep["questions"] == 4 and 0 <= rep["recall@1"] <= rep["recall@k"] <= 1
    assert rep["faithfulness"] is None and (tmp_path / "idx" / "eval_questions.jsonl").exists()

    def reply(system, messages):
        if system.startswith("You write evaluation"):
            return '{"question": "How long do refunds take?", "answer": "Refunds take 5 business days."}'
        if system.startswith("You check"):  # one statement per call here: supported
            return '{"verdicts": [{"id": 1, "supported": true}]}'
        return "Refunds reach the original payment method within five business days [1]."

    rag._llm = ScriptedLLM(reply)
    rep = rag.evaluate(n_questions=3, regenerate=True, metrics=["retrieval", "faithfulness"])
    assert rep["faithfulness"] == 1.0 and rep["answered"] == 1.0
    assert all(d["question"] == "How long do refunds take?" for d in rep["details"])
    assert all(d["reference"] == "Refunds take 5 business days." for d in rep["details"])


# ---- Q-16 serving ------------------------------------------------------------------------------
def test_serving_handler(docs, tmp_path):
    from medley_waters.rag.serving import RagDeployment

    _rag(docs, tmp_path)
    dep = RagDeployment.func_or_class(str(tmp_path / "idx"))
    assert dep.info()["documents"] == 4
    assert dep.handle({"search": "Delhi", "top_k": 1})["hits"][0]["text"].endswith("Delhi")
    out = dep.handle({"question": "What does error E1042 mean?", "session": "web"})
    assert "barcode" in out["answer"] and out["session"] == "web"
    assert "error" in dep.handle({"nope": 1})


# ---- L-10 command line ---------------------------------------------------------------------------
def test_cli_end_to_end(docs, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    flags = ["--embedder", "hashing", "--reranker", "none", "--llm", "extractive"]
    assert main(["rag", "index", str(docs), *flags]) == 0
    assert "4 documents" in capsys.readouterr().out and (tmp_path / "mw-rag-index").exists()
    assert main(["rag", "ask", "What does error E1042 mean?"]) == 0
    out = capsys.readouterr()
    assert "barcode" in out.out and "warehouse.txt" in out.out and "mode: extractive" in out.err
    assert main(["rag", "ask", "What does error E1042 mean?", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["cached"] == "exact" and data["sources"][0]["cited"]
    assert main(["rag", "search", "Delhi", "--top-k", "1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["text"].endswith("Delhi")
    assert main(["rag", "info", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["chunks"] >= 4
    assert main(["rag", "eval", "--questions", "3", "--min-recall", "0.0"]) == 0
    assert main(["rag", "eval", "--questions", "3", "--min-recall", "1.01"]) == 2
    capsys.readouterr()
    assert main(["rag", "forget", "--all", "--cache"]) == 0
    assert main(["rag", "ask", "x", "--index", str(tmp_path / "missing")]) == 1
    assert "No RAG index" in capsys.readouterr().err
    assert main(["rag", "index", str(tmp_path / "nowhere")]) == 1


def test_atomic_writes_leave_no_temp_files(docs, tmp_path):
    _rag(docs, tmp_path)
    Rag.build(None, tmp_path / "idx")
    assert not [p for p in (tmp_path / "idx").iterdir() if p.name.endswith(".tmp")]


def test_q6_a_model_brings_its_own_prompts(monkeypatch):
    from medley_waters.rag.embedders import SentenceTransformerEmbedder

    class Model:
        prompts = {"query": "Search: ", "document": ""}

        def encode(self, texts, **kw):
            self.seen = texts
            return [[1.0, 0.0]] * len(texts)

    for name, setting, query in (("some/model", "auto", "Search: a"), ("some/model", None, "a"), ("some/model", "Q: ", "Q: a"),
                                 ("intfloat/e5-small", "auto", "query: a")):
        e = SentenceTransformerEmbedder(name, query_instruction=setting)
        e._model = Model()
        e.encode_queries(["a"])
        assert e._model.seen == [query]
        e.encode_documents(["b"])
        assert e._model.seen == ["passage: b" if "e5" in name else "b"]


# ---- real default models (downloads bge-small and ettin-reranker-17m once) -----------------------
@pytest.mark.network
def test_real_models(docs, tmp_path):
    pytest.importorskip("sentence_transformers")
    try:
        rag = Rag.build([str(docs)], tmp_path / "real", **{"llm.provider": "extractive"})
    except OSError as exc:  # no network to Hugging Face
        pytest.skip(f"models unavailable: {exc}")
    res = rag.retriever.search("How many days until my money comes back?", 3)
    assert res.hits[0].meta["source"].endswith("returns.md")
    assert res.confidence > 0.35  # auto mode answers directly
    off = rag.retriever.search("What is the price of tea in Lisbon?", 3)
    assert off.confidence < 0.35  # auto mode would escalate
