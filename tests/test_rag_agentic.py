"""Acceptance tests for the agentic RAG upgrades: SPEC Q-35 .. Q-41.

Native tool calls, exact-text search, question splitting at the rerank stage, the
"do you need RAG?" long-context check and the sufficient-context check. Like
test_rag.py they use the ``hashing`` embedder and scripted LLMs, so they run in seconds
without downloads.
"""
import json

import numpy as np
import pytest

from medley_waters.cli import main
from medley_waters.rag import Rag, RagConfig
from medley_waters.rag import trace as tracing
from medley_waters.rag.llm import (DEFAULT_MODELS, LLM, Generation, ToolCall, parse_text_tool_calls,
                                   plain_messages, strip_thinking)
from medley_waters.rag.pipeline import NOT_FOUND
from medley_waters.rag.retrieval import Qwen3Reranker, make_reranker, parse_parts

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
    (d / "codes.txt").write_text(
        "Error   code e1042 again: see the warehouse notes. Codes E1042 and E2001 are both scanner errors.\n",
        encoding="utf-8")
    return d


class Scripted(LLM):
    """Replies by the first words of the system prompt; optionally offers native tools."""

    provider, model = "scripted", "v1"

    def __init__(self, table, tools=False):
        self.table = table
        self.supports_tools = tools
        self.calls = []

    def generate(self, system, messages, max_tokens=1024, tools=None, tool_choice="auto", cached_prefix=None):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages], "tools": tools,
                           "tool_choice": tool_choice, "cached_prefix": cached_prefix})
        for prefix, reply in self.table.items():
            if system.startswith(prefix):
                out = reply(system, messages, tools, tool_choice) if callable(reply) else reply
                return out if isinstance(out, Generation) else Generation(out, 10, 5)
        return Generation("ok", 1, 1)


def _rag(docs, tmp_path, llm=None, **overrides):
    return Rag.build([str(docs)], tmp_path / "idx", llm=llm, **{**FAST, **overrides})


def _names(t):
    out = []

    def walk(n):
        out.append(n["name"])
        for c in n["children"]:
            walk(c)

    walk(t)
    return out


# ---- Q-35 default local LLM -------------------------------------------------------------------
def test_default_local_models_are_qwen35():
    assert DEFAULT_MODELS["hf_cpu"] == "Qwen/Qwen3.5-2B"
    assert DEFAULT_MODELS["hf_gpu"] == "Qwen/Qwen3.5-4B"
    assert DEFAULT_MODELS["ollama"] == "qwen3.5:4b"


def test_thinking_blocks_are_dropped():
    assert strip_thinking("<think>\nhmm\n</think>\n\nParis [1].") == "Paris [1]."
    assert strip_thinking("reasoning that started in the prompt</think>Paris [1].") == "Paris [1]."
    assert strip_thinking("Paris [1].") == "Paris [1]."


# ---- Q-36 native tool calls ---------------------------------------------------------------------
def test_text_tool_calls_both_formats():
    text, calls = parse_text_tool_calls(
        "Let me look.\n<tool_call>\n<function=search>\n<parameter=query>\nrefund days\n</parameter>\n"
        "</function>\n</tool_call>")
    assert text == "Let me look." and calls[0].name == "search" and calls[0].arguments == {"query": "refund days"}
    text, calls = parse_text_tool_calls('<tool_call>\n{"name": "find_text", "arguments": {"text": "E1042"}}\n'
                                        '</tool_call>\n<tool_call>{"name": "search", "arguments": "{\\"query\\": '
                                        '\\"x\\"}"}</tool_call>')
    assert [c.name for c in calls] == ["find_text", "search"] and calls[1].arguments == {"query": "x"}
    assert text == ""
    assert parse_text_tool_calls("Refunds take 5 days [1].") == ("Refunds take 5 days [1].", [])


def _tool_agent(script):
    """An agent LLM with native tools: replays ``script`` (ToolCall lists, then the answer)."""
    step = {"n": 0}

    def agent(system, messages, tools, tool_choice):
        i = step["n"]
        step["n"] += 1
        if tool_choice == "none" or i >= len(script):
            return Generation("Refunds take 5 business days [1]. E1042 is a scanner error [2].", 10, 7)
        return Generation("", 10, 3, tool_calls=script[i])

    return agent


def test_agent_uses_native_tools_and_exact_search(docs, tmp_path):
    llm = Scripted({"You answer a question from": _tool_agent([
        [ToolCall("search", {"query": "refund timing"}, "c1")],
        [ToolCall("find_text", {"text": "e1042"}, "c2")]])}, tools=True)
    rag = _rag(docs, tmp_path, llm, **{"agent.mode": "agent", "retrieval.top_k": 1})
    out = rag.ask("What is the returns policy?", use_cache=False)
    assert out["mode_used"] == "agent" and out["protocol"] == "tools"
    assert [s.get("tool") for s in out["steps"]] == ["search", "search", "find_text"]
    first = llm.calls[0]
    assert [t["name"] for t in first["tools"]] == ["search", "find_text"]
    assert "find_text" in first["system"] and '"action"' not in first["system"]
    # the second call sees the assistant tool call and its result as a tool message
    second = llm.calls[1]["messages"]
    assert second[-2]["tool_calls"][0]["id"] == "c1"
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c1"
    assert "Results for 'refund timing'" in second[-1]["content"]
    third = llm.calls[2]["messages"][-1]
    assert third["role"] == "tool" and "Passages containing 'e1042'" in third["content"]
    assert any("E1042" in s["text"] for s in out["sources"])
    t = tracing.load(tmp_path / "idx", out["trace_id"])
    assert "find-text" in _names(t)


def test_agent_budget_stops_tool_calls(docs, tmp_path):
    loop = [[ToolCall("search", {"query": f"q{i}"}, f"c{i}")] for i in range(10)]
    llm = Scripted({"You answer a question from": _tool_agent(loop)}, tools=True)
    rag = _rag(docs, tmp_path, llm, **{"agent.mode": "agent", "agent.max_steps": 2})
    out = rag.ask("Anything about refunds?", use_cache=False)
    assert len(out["steps"]) == 3  # the seed search + 2 agent searches
    assert llm.calls[-1]["tool_choice"] == "none"
    assert "Stop searching now" in json.dumps(llm.calls[-1]["messages"][-1])
    assert out["answer"].startswith("Refunds take")


def test_json_protocol_still_works_and_can_find(docs, tmp_path):
    replies = iter(['{"action": "find", "text": "E2001"}', '{"action": "answer", "answer": "A scanner error [2]."}'])
    llm = Scripted({"You answer a question from": lambda *a: next(replies)}, tools=True)
    rag = _rag(docs, tmp_path, llm, **{"agent.mode": "agent", "agent.protocol": "json"})
    out = rag.ask("What is E2001?", use_cache=False)
    assert out["protocol"] == "json" and llm.calls[0]["tools"] is None
    assert '"action": "find"' in llm.calls[0]["system"]
    assert out["steps"][-1]["tool"] == "find_text" and out["answer"] == "A scanner error [2]."


def test_model_without_tools_falls_back_to_json(docs, tmp_path):
    llm = Scripted({"You answer a question from": '{"action": "answer", "answer": "ok [1]"}'}, tools=False)
    rag = _rag(docs, tmp_path, llm, **{"agent.mode": "agent", "agent.exact_search": False})
    out = rag.ask("Refunds?", use_cache=False)
    assert out["protocol"] == "json" and "find" not in llm.calls[0]["system"]


def test_plain_messages_for_models_without_tools():
    msgs = [{"role": "user", "content": "Q"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "search",
                                                                 "arguments": {"query": "x"}}]},
            {"role": "tool", "tool_call_id": "a", "name": "search", "content": "[1] text"},
            {"role": "user", "content": "Stop searching now."}]
    out = plain_messages(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert 'search({"query": "x"})' in out[1]["content"] and "Stop searching" in out[2]["content"]


def test_providers_convert_tool_turns(monkeypatch):
    from types import SimpleNamespace

    from medley_waters.rag.llm import AnthropicLLM, HFLLM, OllamaLLM, OpenAILLM, tool_schema

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    tools = [tool_schema("search", "Search", {"query": "words"})]
    history = [{"role": "user", "content": "Q"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "name": "search",
                                                                    "arguments": {"query": "x"}}]},
               {"role": "tool", "tool_call_id": "t1", "name": "search", "content": "[1] found"},
               {"role": "user", "content": "Stop searching now."}]
    seen = {}

    def fake_claude(**kw):
        seen["claude"] = kw
        return SimpleNamespace(stop_reason="tool_use", usage=SimpleNamespace(input_tokens=3, output_tokens=2),
                               content=[SimpleNamespace(type="tool_use", id="t2", name="search",
                                                        input={"query": "y"},
                                                        model_dump=lambda **k: {"type": "tool_use", "id": "t2",
                                                                                "name": "search",
                                                                                "input": {"query": "y"}})])

    a = AnthropicLLM(None)
    monkeypatch.setattr(a.client.beta.messages, "create", fake_claude)
    g = a.generate("sys", history, 100, tools=tools, tool_choice="none")
    kw = seen["claude"]
    assert kw["tools"][0]["input_schema"]["properties"]["query"]["type"] == "string"
    assert kw["tool_choice"] == {"type": "none"}
    msgs = kw["messages"]
    assert msgs[1]["content"][0]["type"] == "tool_use" and msgs[1]["content"][0]["id"] == "t1"
    assert msgs[2]["role"] == "user" and msgs[2]["content"][0]["type"] == "tool_result"
    assert msgs[2]["content"][-1] == {"type": "text", "text": "Stop searching now."}  # merged into one turn
    assert len(msgs) == 3
    assert g.tool_calls[0].name == "search" and g.as_message()["_raw"][0]["id"] == "t2"

    def fake_openai(**kw):
        seen["openai"] = kw
        call = SimpleNamespace(id="o1", function=SimpleNamespace(name="search", arguments='{"query": "z"}'))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]))],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    o = OpenAILLM(None, None, 0.0)
    monkeypatch.setattr(o.client.chat.completions, "create", fake_openai)
    g = o.generate("sys", history, tools=tools)
    om = seen["openai"]["messages"]
    assert om[2]["tool_calls"][0]["function"]["arguments"] == '{"query": "x"}'
    assert om[3] == {"role": "tool", "tool_call_id": "t1", "content": "[1] found"}
    assert seen["openai"]["tools"][0]["type"] == "function" and g.tool_calls[0].arguments == {"query": "z"}

    ol = OllamaLLM("qwen3.5:4b", None, 0.0)
    monkeypatch.setattr(ol, "_post", lambda body: seen.__setitem__("ollama", body) or {
        "message": {"content": "", "tool_calls": [{"function": {"name": "search", "arguments": {"query": "w"}}}]},
        "prompt_eval_count": 4, "eval_count": 2})
    g = ol.generate("sys", history, tools=tools)
    body = seen["ollama"]
    assert body["think"] is False and body["tools"][0]["function"]["name"] == "search"
    assert body["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"query": "x"}
    assert body["messages"][3] == {"role": "tool", "content": "[1] found", "tool_name": "search"}
    assert g.tool_calls[0].arguments == {"query": "w"}

    tm = HFLLM._template_message(history[1])
    assert tm["tool_calls"][0]["function"] == {"name": "search", "arguments": {"query": "x"}}
    assert HFLLM._template_message(history[2]) == {"role": "tool", "content": "[1] found", "name": "search"}


# ---- Q-38 exact text ----------------------------------------------------------------------------
def test_find_text_is_literal_and_ignores_case_and_spacing(docs, tmp_path):
    rag = _rag(docs, tmp_path)
    hits = rag.retriever.find_text("ERROR CODE E1042", 5).hits
    assert len(hits) == 2 and {h.meta["source"].split("/")[-1].split("\\")[-1] for h in hits} == \
        {"warehouse.txt", "codes.txt"}
    best = rag.retriever.find_text("e1042", 5).hits
    assert best[0].score == 2.0 and best[0].meta["source"].endswith("codes.txt")  # most occurrences first
    assert rag.retriever.find_text("e1042", 5, exclude={best[0].chunk_id}).hits[0].chunk_id != best[0].chunk_id
    assert rag.retriever.find_text("x", 5).hits == [] and rag.find_text("no such phrase") == []


def test_cli_search_exact(docs, tmp_path, capsys):
    _rag(docs, tmp_path)
    assert main(["rag", "search", "e2001", "--exact", "--index", str(tmp_path / "idx"), "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert len(hits) == 1 and "E2001" in hits[0]["text"]


# ---- Q-37 question splitting at the rerank stage -------------------------------------------------
def test_parse_parts():
    q = "Which warehouse opens at 9 AM and what does E1042 mean?"
    assert parse_parts("1. When does the warehouse open?\n2. What does E1042 mean?", q) == [
        "When does the warehouse open?", "What does E1042 mean?"]
    assert parse_parts(q, q) == [q]
    assert parse_parts("- a b\n- c d\n- e f\n- g h", q, 3) == ["a b", "c d", "e f"]
    assert parse_parts("", q) == [q]


class WordReranker:
    """Scores a passage by the share of query words it contains (calibrated 0..1)."""

    calibrated = True
    name = "words"

    def __init__(self):
        self.queries = []

    def score(self, query, texts):
        self.queries.append(query)
        words = {w for w in query.lower().replace("?", "").split() if len(w) > 3}
        return np.array([sum(w in t.lower() for w in words) / max(1, len(words)) for t in texts], dtype=np.float32)


def test_decompose_scores_each_part_and_averages(docs, tmp_path):
    llm = Scripted({"You split a search question": "When does the warehouse open?\nWhat do refunds take?"})
    rag = _rag(docs, tmp_path, llm, **{"retrieval.decompose": True})
    rr = rag.retriever.reranker = WordReranker()
    res = rag.retriever.search("When does the warehouse open and how long do refunds take?", 3)
    assert rr.queries == ["When does the warehouse open?", "What do refunds take?"]
    a = WordReranker().score("When does the warehouse open?", [res.hits[0].text])[0]
    b = WordReranker().score("What do refunds take?", [res.hits[0].text])[0]
    assert res.hits[0].rerank == pytest.approx((a + b) / 2, abs=1e-6)
    # the split is cached per query: one LLM call for two searches
    rag.retriever.search("When does the warehouse open and how long do refunds take?", 3)
    assert sum(1 for c in llm.calls if c["system"].startswith("You split")) == 1
    # turned off, the reranker scores the question itself
    rag2 = Rag.load(tmp_path / "idx", llm=llm, **{"retrieval.decompose": False})
    rag2.retriever.reranker = rr2 = WordReranker()
    rag2.retriever.search("refunds", 3)
    assert rr2.queries == ["refunds"]


def test_decompose_is_traced(docs, tmp_path):
    llm = Scripted({"You split a search question": "When does the warehouse open?\nWhat is E1042?",
                    "You answer questions": "It opens at 9 AM [1]."})
    rag = _rag(docs, tmp_path, llm, **{"retrieval.decompose": True, "agent.mode": "fast"})
    rag.retriever.reranker = WordReranker()
    out = rag.ask("When does the warehouse open and what is E1042?")
    t = tracing.load(tmp_path / "idx", out["trace_id"])
    assert "decompose" in _names(t) and "llm:decompose" in _names(t)


# ---- Q-39 do you need RAG? --------------------------------------------------------------------------
def test_full_mode_sends_the_whole_collection(docs, tmp_path):
    llm = Scripted({"You answer questions": "Refunds take 5 business days [1]."})
    rag = _rag(docs, tmp_path, llm)
    out = rag.ask("How long do refunds take?", mode="full")
    assert out["mode_used"] == "full" and out["sources_given"] == len(rag.index.chunks)
    first = llm.calls[-1]["messages"][0]["content"]  # no prompt cache here: the prefix leads the message
    assert first.startswith("Sources (the whole collection)") and "Question: How long" in first
    assert all(c.text.strip()[:30] in first for c in rag.index.chunks)
    assert [s["n"] for s in out["sources"]] == [1] and out["sources"][0]["cited"]


def test_long_context_auto_routes_by_size(docs, tmp_path):
    llm = Scripted({"You answer questions": "Refunds take 5 business days [1]."})
    rag = _rag(docs, tmp_path, llm, **{"agent.long_context": "auto", "agent.long_context_tokens": 100_000})
    check = rag.long_context_check()
    assert check["fits"] and 0 < check["corpus_tokens"] < 1000 and check["limit"] == 100_000
    assert rag.ask("How long do refunds take?", use_cache=False)["mode_used"] == "full"
    small = Rag.load(tmp_path / "idx", llm=llm, **{"agent.long_context_tokens": 10})
    assert not small.long_context_check()["fits"]
    assert small.ask("How long do refunds take?", use_cache=False)["mode_used"] in ("fast", "agent")
    off = Rag.load(tmp_path / "idx", llm=llm, **{"agent.long_context": "off"})
    assert off.ask("How long do refunds take?", use_cache=False)["mode_used"] in ("fast", "agent")


def test_long_context_limits_by_provider(docs, tmp_path, monkeypatch):
    rag = _rag(docs, tmp_path)
    assert rag.long_context_limit() == ("extractive", 0)
    rag._llm = type("A", (LLM,), {"provider": "anthropic", "model": "m"})()
    assert rag.long_context_limit() == ("anthropic", 150_000)
    monkeypatch.setattr("medley_waters.rag.embedders.resolve_device", lambda *a: "cpu")
    rag._llm = type("H", (LLM,), {"provider": "hf", "model": "m"})()
    assert rag.long_context_limit() == ("hf", 0)  # CPU: never by default


def test_info_reports_long_context(docs, tmp_path, capsys):
    _rag(docs, tmp_path)
    assert main(["rag", "info", "--index", str(tmp_path / "idx")]) == 0
    assert "whole collection: about" in capsys.readouterr().out


# ---- Q-40 sufficient context ----------------------------------------------------------------------
def test_abstains_after_searching_more_when_context_is_insufficient(docs, tmp_path):
    llm = Scripted({"You answer questions": "Tea costs 3 euros [1].",
                    "You check whether numbered sources": '{"sufficient": false, "missing": "tea prices"}',
                    "You answer a question from": '{"action": "answer", "answer": "Tea costs 3 euros [1]."}'})
    rag = _rag(docs, tmp_path, llm, **{"agent.abstain": True})
    out = rag.ask("What does tea cost in Lisbon?", use_cache=False)
    assert out["mode_used"] == "agent" and out["escalated"]
    assert "sufficient-context" in out["escalation_reason"]
    assert out["abstained"] and out["answer"].startswith(NOT_FOUND) and "tea prices" in out["answer"]
    assert out["draft_answer"] == "Tea costs 3 euros [1]."
    assert not any(s["cited"] for s in out["sources"])
    t = tracing.load(tmp_path / "idx", out["trace_id"])
    assert "sufficient-context" in _names(t) and "abstained" in _names(t)


def test_fast_mode_abstains_directly_and_sufficient_answers_stay(docs, tmp_path):
    verdict = {"v": '{"sufficient": false}'}
    llm = Scripted({"You answer questions": "Refunds take 5 business days [1].",
                    "You check whether numbered sources": lambda *a: verdict["v"]})
    rag = _rag(docs, tmp_path, llm, **{"agent.abstain": True, "agent.mode": "fast"})
    out = rag.ask("How long do refunds take?", use_cache=False)
    assert out["mode_used"] == "fast" and out["abstained"] and out["answer"].startswith(NOT_FOUND)
    checks = sum(1 for c in llm.calls if c["system"].startswith("You check whether"))
    assert checks == 1  # the fast check is reused, not run twice
    verdict["v"] = '{"sufficient": true}'
    out = rag.ask("How long do refunds take?", use_cache=False)
    assert not out.get("abstained") and out["answer"].startswith("Refunds") and out["sufficiency"]["sufficient"]
    verdict["v"] = "I cannot tell."  # unreadable: never abstain on a parsing failure
    assert not rag.ask("How long do refunds take?", use_cache=False).get("abstained")


def test_abstain_off_by_default(docs, tmp_path):
    llm = Scripted({"You answer questions": "Refunds take 5 business days [1]."})
    rag = _rag(docs, tmp_path, llm, **{"agent.mode": "fast"})
    out = rag.ask("How long do refunds take?", use_cache=False)
    assert "sufficiency" not in out and not any(c["system"].startswith("You check whether") for c in llm.calls)


# ---- Q-41 newer small retrieval models -------------------------------------------------------------
def test_qwen3_models_are_recognised():
    from medley_waters.rag.embedders import _auto_instruction

    q, p = _auto_instruction("Qwen/Qwen3-Embedding-0.6B")
    assert q.startswith("Instruct: ") and q.endswith("Query: ") and p == ""
    cfg = RagConfig()
    cfg.retrieval.reranker = "Qwen/Qwen3-Reranker-0.6B"
    assert isinstance(make_reranker(cfg), Qwen3Reranker)  # loads nothing until it scores


# ---- config and CLI --------------------------------------------------------------------------------
def test_new_settings_validate_and_cli_flags(docs, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="agent.protocol"):
        RagConfig.from_dict({"agent": {"protocol": "xml"}})
    with pytest.raises(ValueError, match="agent.long_context"):
        RagConfig.from_dict({"agent": {"long_context": "always"}})
    assert RagConfig.from_dict({"agent": {"mode": "full"}}).agent.mode == "full"
    from medley_waters.rag_cli import _query_overrides
    from medley_waters.cli import build_parser

    args = build_parser().parse_args(["rag", "ask", "q", "--decompose", "--abstain", "--long-context", "auto",
                                      "--long-context-tokens", "5000", "--protocol", "json",
                                      "--no-exact-search", "--mode", "full"])
    o = _query_overrides(args)
    assert o["retrieval.decompose"] and o["agent.abstain"] and o["agent.long_context"] == "auto"
    assert o["agent.long_context_tokens"] == 5000 and o["agent.protocol"] == "json"
    assert o["agent.exact_search"] is False and o["agent.mode"] == "full"


@pytest.mark.network
def test_real_qwen35_calls_the_search_tool(docs, tmp_path):
    """The default CPU model (Qwen3.5-2B) uses native tool calls through its chat template."""
    pytest.importorskip("transformers")
    from medley_waters.rag.llm import HFLLM, tool_schema

    llm = HFLLM(None, 0.0, "cpu")
    try:
        assert llm.supports_tools
    except OSError as exc:
        pytest.skip(f"model unavailable: {exc}")
    g = llm.generate("Answer from the documents. Use the search tool to find facts.",
                     [{"role": "user", "content": "What does error code E1042 mean?"}], 80,
                     tools=[tool_schema("search", "Search the documents", {"query": "keywords"})])
    assert g.tool_calls and g.tool_calls[0].name == "search" and g.tool_calls[0].arguments.get("query")
