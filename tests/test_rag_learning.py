"""Acceptance tests for the RAG "learning bundle": SPEC Q-18 .. Q-24.

Tracing, richer evaluation and comparison, contextual retrieval, corrective RAG,
sentence-level citation checks and LLM reranking. Like test_rag.py, they use the
``hashing`` embedder and a scripted LLM, so they run in seconds without downloads.
"""
import json

import numpy as np
import pytest

from medley_waters.cli import main
from medley_waters.rag import Rag, RagConfig
from medley_waters.rag import trace as tracing
from medley_waters.rag.chunking import search_text
from medley_waters.rag.llm import LLM, Generation, TracedLLM
from medley_waters.rag.retrieval import LLMReranker
from medley_waters.rag.verify import cited_numbers, split_sentences, strip_citations, verify_answer

FAST = {"embedding.model": "hashing", "retrieval.reranker": None, "llm.provider": "extractive"}


@pytest.fixture()
def docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "returns.md").write_text(
        "# Returns policy\n\nCustomers may return items within 30 days of delivery. Refunds go to the "
        "original payment method within 5 business days.\n\n## Damaged items\n\nIf an item arrives "
        "damaged, email support with a photo and we ship a replacement free of charge.\n", encoding="utf-8")
    (d / "warehouse.txt").write_text(
        "The warehouse in Pune opens at 9 AM and closes at 6 PM. Error code E1042 means the barcode "
        "scanner lost its connection; restart the scanner hub.\n", encoding="utf-8")
    (d / "acme.md").write_text(
        "# ACME annual report 2025\n\nThis report covers ACME's results.\n\n" + "Filler text. " * 80 +
        "\n\nRevenue grew 3% over the previous quarter, driven by exports.\n", encoding="utf-8")
    return d


class ScriptedLLM(LLM):
    provider, model = "scripted", "v1"

    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def generate(self, system, messages, max_tokens=1024):
        self.calls.append((system, messages))
        return Generation(self.fn(system, messages), 12, 6)


def _route(**replies):
    """An LLM that answers by the first words of the system prompt."""
    table = {
        "You answer questions": replies.get("answer", "Refunds take 5 business days [1]."),
        "You judge search results for": replies.get("grade", '{"relevant": [1]}'),
        "The search results did not": replies.get("requery", "refund timing"),
        "You correct an answer": replies.get("repair", "Refunds take 5 business days [1]."),
        "You check statements": replies.get("verify", '{"verdicts": [{"id": 1, "supported": true}]}'),
        "You write evaluation": replies.get("qa", '{"question": "How long do refunds take?", '
                                                  '"answer": "Five business days."}'),
        "Write three different": replies.get("relevance", "How long do refunds take?\nWhen is my refund paid?\n"
                                                          "How fast are refunds?"),
        "You grade an answer": replies.get("correct", '{"score": 5, "reason": "matches"}'),
        "You rank search results": replies.get("rank", "[2] > [1]"),
        "You judge search results. Rate": replies.get("point", "7"),
        "You write short search context": replies.get("context", "This chunk is from ACME's 2025 annual report."),
        "You answer a question from": replies.get("agent", '{"action": "answer", "answer": "done [1]"}'),
    }

    def fn(system, messages):
        for prefix, reply in table.items():
            if system.startswith(prefix):
                return reply(system, messages) if callable(reply) else reply
        return "ok"

    return ScriptedLLM(fn)


def _rag(docs, tmp_path, llm=None, **overrides):
    rag = Rag.build([str(docs)], tmp_path / "idx", llm=llm, **{**FAST, **overrides})
    return rag


# ---- Q-18 tracing ---------------------------------------------------------------------------------
def test_every_answer_is_traced(docs, tmp_path):
    llm = _route()
    rag = _rag(docs, tmp_path, llm, **{"agent.mode": "fast"})
    out = rag.ask("How long do refunds take?")
    t = tracing.load(tmp_path / "idx", out["trace_id"])
    names = []

    def walk(n):
        names.append(n["name"])
        for c in n["children"]:
            walk(c)

    walk(t)
    for step in ("cache-lookup", "search", "dense", "bm25", "fuse", "llm:answer"):
        assert step in names, step
    gen = next(c for c in t["children"] if c["name"] == "llm:answer")
    assert gen["kind"] == "generation" and gen["attrs"]["output_tokens"] == 6
    assert "Sources:" in json.dumps(gen["attrs"]["messages"]) and gen["attrs"]["reply"].startswith("Refunds")
    assert t["attrs"]["answer"] == out["answer"] and t["attrs"]["mode_used"] == "fast"
    text = tracing.render(t)
    assert "search [retriever]" in text and "llm:answer [generation]" in text
    assert "Sources:" in tracing.render(t, full=True)
    assert tracing.summarize(t)["llm_calls"] == 1
    # a cached answer is traced too, and old traces are pruned to tracing.keep
    rag2 = Rag.load(tmp_path / "idx", **{"tracing.keep": 2})
    rag2._llm = llm
    for _ in range(3):
        assert rag2.ask("How long do refunds take?")["cached"] == "exact"
    assert len(tracing.list_traces(tmp_path / "idx")) == 2
    # tracing off: no file, no id
    rag3 = Rag.load(tmp_path / "idx", **{"tracing.enabled": False})
    rag3._llm = llm
    assert "trace_id" not in rag3.ask("Where is the warehouse?")


def test_trace_export_to_opentelemetry_and_langfuse_settings(docs, tmp_path, monkeypatch):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exp = InMemorySpanExporter()
    tracing.set_otel_exporter(exp)
    try:
        rag = _rag(docs, tmp_path, _route(), **{"agent.mode": "fast", "tracing.export": "otel"})
        rag.ask("How long do refunds take?", session="s1")
        spans = exp.get_finished_spans()
        by_name = {s.name: s for s in spans}
        assert {"ask", "search", "llm:answer"} <= set(by_name)
        llm_span = by_name["llm:answer"]
        assert llm_span.attributes["gen_ai.request.model"] == "v1"
        assert llm_span.attributes["gen_ai.usage.output_tokens"] == 6
        assert llm_span.attributes["langfuse.observation.type"] == "generation"
        assert by_name["ask"].attributes["session.id"] == "s1"
        assert llm_span.parent.span_id == by_name["ask"].context.span_id
    finally:
        tracing._OTEL.clear()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-1")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-2")
    monkeypatch.setenv("LANGFUSE_HOST", "https://lf.example.com/")
    url, headers = tracing._langfuse_settings()
    assert url == "https://lf.example.com/api/public/otel/v1/traces"
    assert headers["Authorization"] == "Basic cGstbGYtMTpzay1sZi0y"


# ---- Q-19 / Q-20 evaluation and comparison ----------------------------------------------------------
def test_eval_metrics_and_compare(docs, tmp_path, capsys):
    llm = _route(grade='{"relevant": [1]}', relevance="How long do refunds take?\n" * 3)
    rag = _rag(docs, tmp_path, llm, **{"agent.mode": "fast"})
    rep = rag.evaluate(n_questions=3, name="base")
    for m in ("context_precision", "context_recall", "faithfulness", "answer_relevance", "correctness"):
        assert rep[m] is not None and 0 <= rep[m] <= 1, m
    assert rep["correctness"] == 1.0 and rep["faithfulness"] == 1.0 and rep["context_recall"] == 1.0
    assert rep["context_precision"] == 1.0  # the only relevant passage is ranked first
    assert rep["answer_relevance"] > 0.99  # the judge's questions repeat the real one
    assert rep["cost"]["answer_llm_calls_mean"] == 1.0
    assert (tmp_path / "idx" / "evals" / "base.json").exists()
    # a second run with other settings, judged worse
    rag2 = Rag.load(tmp_path / "idx", **{"retrieval.top_k": 2, "agent.mode": "fast"})
    rag2._llm = _route(correct='{"score": 3}', verify='{"verdicts": [{"id": 1, "supported": false}]}')
    rep2 = rag2.evaluate(n_questions=3, name="other")
    assert rep2["correctness"] == 0.5 and rep2["faithfulness"] == 0.0
    assert main(["rag", "compare", "base", "other", "--index", str(tmp_path / "idx")]) == 0
    out = capsys.readouterr().out
    assert "correctness" in out and "-0.500" in out and "retrieval.top_k: 5 -> 2" in out
    assert main(["rag", "compare", "base", "other", "--index", str(tmp_path / "idx"), "--json"]) == 0
    c = json.loads(capsys.readouterr().out)
    assert c["per_question"]["correctness"]["a_better"] == 3
    # the same questions on another index (e.g. with contextual retrieval)
    rag3 = Rag.build([str(docs)], tmp_path / "idx2", llm=llm, **{**FAST, "agent.mode": "fast"})
    rep3 = rag3.evaluate(n_questions=3, question_file=str(tmp_path / "idx" / "eval_questions.jsonl"),
                         metrics=["retrieval"])
    assert [d["question"] for d in rep3["details"]] == [d["question"] for d in rep["details"]]
    with pytest.raises(ValueError, match="Unknown metrics"):
        rag.evaluate(n_questions=1, metrics=["bleu"])


# ---- Q-21 contextual retrieval ------------------------------------------------------------------------
def test_contextual_retrieval_adds_context_and_caches_it(docs, tmp_path):
    llm = _route()
    rag = _rag(docs, tmp_path, llm, **{"contextual.enabled": True, "chunking.chunk_size": 60,
                                         "chunking.chunk_overlap": 0})
    rev = next(c for c in rag.index.chunks if "Revenue grew" in c.text)
    assert "ACME" not in rev.text and rev.meta["context"].startswith("This chunk is from ACME")
    assert search_text(rev).startswith("This chunk is from ACME")
    ctx_calls = [c for c in llm.calls if c[0].startswith("You write short search context")]
    assert len(ctx_calls) == len(rag.index.chunks)
    # the document is given ahead of the chunk (a cacheable prefix)
    first = ctx_calls[0][1][0]["content"]
    assert first.startswith("<document>") and "<chunk>" in first
    rep = rag.last_report["contexts"]
    assert rep["generated"] == len(rag.index.chunks) and rep["cached"] == 0
    # BM25 now finds the revenue chunk by a word that is only in its context
    hits = rag.retriever.search("ACME revenue growth", 1).hits
    assert "Revenue grew" in hits[0].text
    # re-indexing reuses the stored contexts (no new LLM calls) and the index reports it
    n = len(llm.calls)
    rag2 = Rag.build(None, tmp_path / "idx", llm=llm)
    assert len(llm.calls) == n and rag2.index.info()["contextualized_chunks"] == len(rag2.index.chunks)
    # a changed setting that needs re-indexing cannot be passed to ask
    with pytest.raises(ValueError, match="re-run"):
        Rag.load(tmp_path / "idx", **{"contextual.enabled": False})


def test_contextual_skips_csv_rows_and_anthropic_caches_document(tmp_path, monkeypatch):
    d = tmp_path / "d"
    d.mkdir()
    (d / "staff.csv").write_text("name,role\nAsha,engineer\nRavi,manager\n", encoding="utf-8")
    llm = _route()
    rag = Rag.build([str(d)], tmp_path / "idx", llm=llm, **{**FAST, "contextual.enabled": True})
    assert not any("context" in c.meta for c in rag.index.chunks) and not llm.calls

    from medley_waters.rag import llm as llm_mod

    sent = {}

    class Messages:
        def create(self, **kw):
            sent.update(kw)

            class U:
                input_tokens, output_tokens = 5, 3

            class B:
                type, text = "text", "ctx"

            class R:
                stop_reason, content, usage = "end_turn", [B()], U()
            return R()

    class Client:
        beta = type("Beta", (), {"messages": Messages()})()

    a = llm_mod.AnthropicLLM.__new__(llm_mod.AnthropicLLM)
    a.model, a.client = "claude-opus-5-5", Client()
    TracedLLM(a).generate("sys", [{"role": "user", "content": "chunk"}], cached_prefix="<document>D</document>")
    blocks = sent["messages"][0]["content"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"} and blocks[0]["text"].startswith("<document>")
    assert blocks[1]["text"] == "chunk"


# ---- Q-22 corrective RAG -------------------------------------------------------------------------------
def test_corrective_drops_irrelevant_passages_and_researches(docs, tmp_path):
    grades = iter(['{"relevant": []}', '{"relevant": [1]}'])
    llm = _route(grade=lambda s, m: next(grades))
    rag = _rag(docs, tmp_path, llm, **{"agent.mode": "fast", "agent.corrective": True,
                                         "retrieval.top_k": 2})
    out = rag.ask("How long do refunds take?")
    corr = out["correction"]
    assert corr["requeries"] == ["refund timing"] and corr["dropped"] == corr["graded"] - 1
    assert len(out["sources"]) == 1  # only the passage judged relevant reaches the LLM
    assert out["verification"]["checked"] == 1  # corrective also checks the answer
    # nothing relevant even after re-searching: fast mode says so instead of guessing
    llm2 = _route(grade='{"relevant": []}')
    rag2 = Rag.load(tmp_path / "idx", **{"agent.mode": "fast", "agent.corrective": True})
    rag2._llm = llm2
    out2 = rag2.ask("What is the CEO's salary?", use_cache=False)
    assert out2["answer"].startswith("I couldn't find") and out2["correction"]["requeries"]
    assert not any(c[0].startswith("You answer questions") for c in llm2.calls)


def test_corrective_repairs_unsupported_sentences(docs, tmp_path):
    verdicts = iter(['{"verdicts": [{"id": 1, "supported": true}, {"id": 2, "supported": false}]}',
                     '{"verdicts": [{"id": 1, "supported": true}]}'])
    llm = _route(answer="Refunds take 5 business days [1]. They are paid in gold coins [1].",
                 verify=lambda s, m: next(verdicts))
    rag = _rag(docs, tmp_path, llm, **{"agent.mode": "fast", "agent.corrective": True})
    out = rag.ask("How long do refunds take?")
    assert out["answer"] == "Refunds take 5 business days [1]."
    assert out["repairs"][0]["flagged"] == ["They are paid in gold coins."]
    assert out["verification"]["unsupported"] == 0


# ---- Q-23 sentence-level citations ----------------------------------------------------------------------
def test_sentence_splitting_and_citation_parsing():
    text = "Orders ship in 2 days [3]. Prices start at $3.50 [1, 2].\nReturns are free.[4] Ok."
    assert split_sentences(text) == ["Orders ship in 2 days [3].", "Prices start at $3.50 [1, 2].",
                                     "Returns are free.[4]", "Ok."]
    assert cited_numbers("a [2][3] b [3, 5]") == [2, 3, 5]
    assert strip_citations("Ships in 2 days [3].") == "Ships in 2 days."


def test_citation_statuses(docs, tmp_path):
    llm = _route(verify='{"verdicts": [{"id": 1, "supported": true}, {"id": 2, "supported": false}, '
                        '{"id": 3, "supported": false}]}')
    passages = {1: "Refunds take 5 business days.", 2: "The warehouse opens at 9 AM."}
    check = verify_answer("Refunds take five business days [1]. The warehouse opens at 8 AM [2]. "
                          "Shipping is always free of charge. Hours are listed here [7].",
                          passages, TracedLLM(llm))
    statuses = [c["status"] for c in check["claims"]]
    assert statuses == ["supported", "unsupported", "uncited", "unsupported"]
    assert check["claims"][3]["reason"].startswith("cites source 7")
    assert check["claims"][2]["supported_by_any"] is False and check["supported_share"] == 0.25
    # through ask, with --verify: claims in the result, the CLI flags the bad sentence
    rag = _rag(docs, tmp_path, _route(answer="Refunds take 5 business days [1]. They are paid in gold [1].",
                                      verify='{"verdicts": [{"id": 1, "supported": true}, '
                                             '{"id": 2, "supported": false}]}'),
               **{"agent.mode": "fast", "citations.verify": True})
    out = rag.ask("How long do refunds take?")
    assert [c["status"] for c in out["claims"]] == ["supported", "unsupported"]
    assert "repairs" not in out  # verify flags; only corrective repairs


def test_nli_verifier_with_a_stub_model(monkeypatch):
    from medley_waters.rag import verify as v

    class Stub:
        def entailment(self, premises, hypothesis):
            return 0.9 if "5 business days" in hypothesis else 0.1

        name = "stub"

    check = verify_answer("Refunds take 5 business days [1]. Refunds take a year [1].",
                          {1: "Refunds take 5 business days."}, None, "nli", Stub())
    assert [c["status"] for c in check["claims"]] == ["supported", "unsupported"]
    assert check["claims"][0]["entailment"] == 0.9


# ---- Q-24 LLM reranking ---------------------------------------------------------------------------------
def test_llm_reranker_listwise_and_pointwise(docs, tmp_path):
    llm = _route(rank=lambda s, m: "[2] > [1] > [3]")
    rr = LLMReranker(lambda: TracedLLM(llm), "listwise", window=3)
    scores = rr.score("q", ["a", "b", "c", "d"])
    # windows from the end: [1..3] of {b, c, d} then {a, b', ...}; the second item rises
    assert scores.shape == (4,) and len(set(scores.tolist())) == 4
    order = list(np.argsort(-scores))
    assert order[0] != 0  # passage "a" was moved down by the ranking
    pts = iter(["9", "2", "x"])
    llm2 = _route(point=lambda s, m: next(pts))
    pw = LLMReranker(lambda: TracedLLM(llm2), "pointwise")
    assert pw.score("q", ["a", "b", "c"]).tolist() == pytest.approx([0.9, 0.2, 0.0])
    assert pw.calibrated and not rr.calibrated
    # through the retriever: listwise gives no confidence, so auto mode relies on the LLM
    rag = _rag(docs, tmp_path, _route(rank="[2] > [1]"), **{"retrieval.reranker": "llm",
                                                             "retrieval.llm_rerank_candidates": 2})
    res = rag.retriever.search("refunds", 2)
    assert res.confidence is None and len(res.hits) == 2
    rag_p = Rag.load(tmp_path / "idx", **{"retrieval.reranker": "llm:pointwise"})
    rag_p._llm = _route(point="8")
    assert rag_p.retriever.search("refunds", 1).confidence == pytest.approx(0.8)
    with pytest.raises(ValueError, match="llm:listwise or llm:pointwise"):
        RagConfig().update({"retrieval.reranker": "llm:bubble"})


# ---- config and CLI --------------------------------------------------------------------------------------
def test_new_settings_defaults_and_old_config_files(tmp_path):
    cfg = RagConfig()
    assert not cfg.contextual.enabled and not cfg.agent.corrective and not cfg.citations.verify
    assert cfg.tracing.enabled and cfg.tracing.export == "none" and cfg.citations.verifier == "llm"
    assert "contextual" not in cfg.index_signature()  # older indexes keep their signature
    old = {"chunking": {"chunk_size": 300}, "llm": {"provider": "extractive"}}  # a v0.7 config.yaml
    assert RagConfig.from_dict(old).tracing.keep == 200
    with pytest.raises(ValueError, match="tracing.export"):
        RagConfig().update({"tracing.export": "datadog"})


def test_cli_trace_eval_compare_and_flags(docs, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    flags = ["--embedder", "hashing", "--reranker", "none", "--llm", "extractive"]
    assert main(["rag", "index", str(docs), *flags]) == 0
    assert main(["rag", "ask", "What does error E1042 mean?"]) == 0
    err = capsys.readouterr().err
    assert "trace: mw rag trace" in err
    assert main(["rag", "trace"]) == 0
    out = capsys.readouterr().out
    assert "search [retriever]" in out and "searches" in out
    assert main(["rag", "trace", "--list"]) == 0
    assert "E1042" in capsys.readouterr().out
    assert main(["rag", "trace", "nope"]) == 1
    assert main(["rag", "ask", "Pune hours?", "--no-trace", "--set", "retrieval.top_k=2", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert "trace_id" not in data and len(data["sources"]) <= 2
    assert main(["rag", "eval", "--questions", "3", "--name", "a"]) == 0
    assert main(["rag", "eval", "--questions", "3", "--name", "b", "--set", "retrieval.bm25=false"]) == 0
    capsys.readouterr()
    assert main(["rag", "compare", "a", "b"]) == 0
    assert "retrieval.bm25: True -> False" in capsys.readouterr().out
    assert main(["rag", "compare", "a", "missing"]) == 1


def test_real_nli_verifier():
    pytest.importorskip("sentence_transformers")
    from medley_waters.rag.verify import NLIVerifier

    v = NLIVerifier("cross-encoder/nli-deberta-v3-xsmall", "cpu")
    try:
        check = verify_answer("Refunds go to the original payment method within 5 business days [1]. "
                              "Refunds are paid in cash at the store [1].",
                              {1: "Customers may return items within 30 days of delivery. Refunds go to "
                                  "the original payment method within 5 business days."}, None, "nli", v)
    except OSError as exc:  # no network to Hugging Face
        pytest.skip(f"model unavailable: {exc}")
    assert [c["status"] for c in check["claims"]] == ["supported", "unsupported"]
