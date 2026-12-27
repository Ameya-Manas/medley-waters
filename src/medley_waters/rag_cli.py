"""``mw rag`` commands (SPEC L-10, section Q).

    mw rag index ./docs                 build or update an index (incremental)
    mw rag ask "How long do refunds take?"
    mw rag chat                         interactive, with conversation memory
    mw rag search "error E1042"         passages only, no LLM
    mw rag study ./docs                 find the setup that finds the most, scored on locked questions
    mw rag eval --name base             retrieval and answer metrics on generated questions
    mw rag compare base corrective      two eval runs side by side
    mw rag trace                        every step of the last answer
    mw rag serve --port 8000            Ray Serve endpoint
    mw rag info | forget | init

The index folder defaults to ./mw-rag-index (env MW_RAG_INDEX).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

PROVIDERS = ("auto", "ollama", "hf", "anthropic", "openai", "extractive")


def default_index() -> str:
    return os.environ.get("MW_RAG_INDEX") or "mw-rag-index"


def _llm_option(value: str) -> dict[str, Any]:
    provider, _, model = value.partition(":")
    if provider not in PROVIDERS:
        raise argparse.ArgumentTypeError(
            f"--llm must start with one of {', '.join(PROVIDERS)}, e.g. ollama:llama3.1:8b, "
            "anthropic, openai:gpt-5-mini, hf:Qwen/Qwen2.5-3B-Instruct")
    return {"llm.provider": provider, "llm.model": model or None}


def _set_option(value: str) -> tuple[str, Any]:
    key, sep, raw = value.partition("=")
    if not sep or "." not in key:
        raise argparse.ArgumentTypeError("--set takes SECTION.SETTING=VALUE, e.g. agent.corrective=true")
    import yaml

    try:
        parsed = yaml.safe_load(raw) if raw.strip() else None
    except yaml.YAMLError:
        parsed = raw
    return key.strip(), parsed


def _contextual_llm(value: str) -> dict[str, Any]:
    d = _llm_option(value)
    return {"contextual.provider": None if d["llm.provider"] == "auto" else d["llm.provider"],
            "contextual.model": d["llm.model"]}


def _index_overrides(args) -> dict[str, Any]:
    o: dict[str, Any] = {}
    if getattr(args, "contextual", False):
        o["contextual.enabled"] = True
    if getattr(args, "contextual_llm", None):
        o["contextual.enabled"] = True
        o.update(args.contextual_llm)
    if getattr(args, "embedder", None):
        o["embedding.model"] = args.embedder
    if getattr(args, "chunking", None):
        o["chunking.strategy"] = args.chunking
    if getattr(args, "chunk_size", None):
        o["chunking.chunk_size"] = args.chunk_size
    if getattr(args, "chunk_overlap", None) is not None:
        o["chunking.chunk_overlap"] = args.chunk_overlap
    if getattr(args, "titles", False):
        o["chunking.titles"] = True
    if getattr(args, "no_bm25", False):
        o["retrieval.bm25"] = False
    if getattr(args, "no_dense", False):
        o["retrieval.dense"] = False
    if getattr(args, "vector_store", None):
        o["store.vector_store"] = args.vector_store
    if getattr(args, "parallel", None):
        o["indexing.parallel"] = args.parallel
    if getattr(args, "device", None):
        o["embedding.device"] = args.device
    if getattr(args, "exclude", None):
        o["documents.exclude"] = [p for p in args.exclude.split(",") if p]
    if getattr(args, "colbert", False) or getattr(args, "colbert_model", None):
        o["colbert.enabled"] = True
    if getattr(args, "colbert_model", None):
        o["colbert.model"] = args.colbert_model
    if getattr(args, "visual", False) or getattr(args, "visual_model", None):
        o["visual.enabled"] = True
    if getattr(args, "visual_model", None):
        o["visual.model"] = args.visual_model
    return o


def _query_overrides(args) -> dict[str, Any]:
    o: dict[str, Any] = {}
    if getattr(args, "llm", None):
        o.update(args.llm)
    if getattr(args, "llm_url", None):
        o["llm.base_url"] = args.llm_url
    if getattr(args, "local_only", False):
        o["llm.allow_api"] = False
    if getattr(args, "reranker", None):
        o["retrieval.reranker"] = None if args.reranker == "none" else args.reranker
    if getattr(args, "fusion", None):
        o["retrieval.fusion"] = args.fusion
    if getattr(args, "source", None):
        o["retrieval.source"] = args.source
    if getattr(args, "no_colbert", False):
        o["retrieval.colbert"] = False
    if getattr(args, "page_top_k", None):
        o["retrieval.page_top_k"] = args.page_top_k
    elif getattr(args, "source", None) == "pages" and getattr(args, "top_k", None):
        o["retrieval.page_top_k"] = args.top_k  # only pages: --top-k counts pages (Q-31)
    if getattr(args, "vision_model", None):
        o["llm.vision_model"] = args.vision_model
    if getattr(args, "top_k", None):
        o["retrieval.top_k"] = args.top_k
    if getattr(args, "candidates", None):
        o["retrieval.candidates"] = args.candidates
    if getattr(args, "mode", None):
        o["agent.mode"] = args.mode
    if getattr(args, "max_steps", None):
        o["agent.max_steps"] = args.max_steps
    if getattr(args, "escalate_below", None) is not None:
        o["agent.escalate_below"] = args.escalate_below
    if getattr(args, "no_memory", False):
        o["cache.memory"] = False
    if getattr(args, "no_answer_cache", False):
        o["cache.answers"] = False
    if getattr(args, "semantic_cache", False):
        o["cache.semantic"] = True
    if getattr(args, "long_term_memory", False):
        o["cache.long_term_memory"] = True
    if getattr(args, "corrective", False):
        o["agent.corrective"] = True
    if getattr(args, "decompose", False):
        o["retrieval.decompose"] = True
    if getattr(args, "abstain", False):
        o["agent.abstain"] = True
    if getattr(args, "long_context", None):
        o["agent.long_context"] = args.long_context
    if getattr(args, "long_context_tokens", None):
        o["agent.long_context_tokens"] = args.long_context_tokens
    if getattr(args, "protocol", None):
        o["agent.protocol"] = args.protocol
    if getattr(args, "no_exact_search", False):
        o["agent.exact_search"] = False
    if getattr(args, "verify", False):
        o["citations.verify"] = True
    if getattr(args, "verifier", None):
        o["citations.verifier"] = args.verifier
    if getattr(args, "no_trace", False):
        o["tracing.enabled"] = False
    if getattr(args, "trace_export", None):
        o["tracing.export"] = args.trace_export
    for key, value in getattr(args, "set", None) or []:
        o[key] = value
    return o


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path)
    except ValueError:  # another drive on Windows
        return path


def _say(args):
    if getattr(args, "json", False) or getattr(args, "quiet", False):
        return lambda msg: None
    return lambda msg: print(msg, file=sys.stderr)


def _load(args):
    from .rag import Rag

    return Rag.load(args.index, **_query_overrides(args))


def _print_answer(out: dict, show_sources: bool) -> None:
    print(out["answer"])
    cited = [s for s in out.get("sources", []) if s.get("cited")]
    shown = out.get("sources", []) if show_sources else cited
    if shown:
        print("\nSources:")
        for s in shown:
            where = [_rel(s["source"])]
            for key in ("page", "row", "rows", "item"):
                if key in s:
                    where.append(f"{key} {s[key]}")
            if s.get("kind") == "page":
                where.append("page image")
            if s.get("heading"):
                where.append(f"§ {s['heading']}")
            print(f"  [{s['n']}] {', '.join(where)}")
            if show_sources:
                print("      " + s["text"][:300].replace("\n", " "))
    claims = out.get("claims") or []
    if claims:
        from .rag.verify import flagged

        bad = flagged({"claims": claims})
        ver = out.get("verification") or {}
        share = ver.get("supported_share")
        print(f"\nCitation check ({ver.get('verifier', 'llm')}): {ver.get('supported', 0)} of "
              f"{ver.get('checked', 0)} sentences supported by their sources"
              + (f" ({share:.0%})" if share is not None else ""))
        for c in claims:
            if c["status"] == "unsupported" or (c["status"] == "uncited" and c in bad):
                why = c.get("reason") or ("no citation, and no source supports it" if c["status"] == "uncited"
                                          else "its sources do not support it")
                print(f"  [unsupported] {c['sentence']}  ({why})")
            elif c["status"] == "uncited":
                print(f"  [no citation] {c['sentence']}")
    if out.get("note"):
        print(f"\nNote: {out['note']}", file=sys.stderr)
    corr = out.get("correction")
    bits = [f"mode: {out.get('mode_used')}"]
    if out.get("pages_read_as") == "images":
        bits.append(f"pages read as images by {out.get('vision_llm')}")
    if corr:
        bits.append(f"corrective: {corr['dropped']} of {corr['graded']} passages dropped"
                    + (f", re-searched {len(corr['requeries'])}x" if corr["requeries"] else ""))
    if out.get("repairs"):
        bits.append(f"answer repaired {sum(1 for r in out['repairs'] if r.get('kept', True))}x")
    if out.get("escalated"):
        bits.append(f"escalated to agent ({out.get('escalation_reason')})")
    if out.get("mode_used") == "agent":
        bits.append(f"{len(out.get('steps', []))} searches" + (f" ({out['protocol']})" if out.get("protocol") else ""))
    if out.get("mode_used") == "full":
        bits.append(f"whole collection ({out.get('sources_given', 0)} passages)")
    if out.get("abstained"):
        bits.append("abstained: the sources were not enough")
    if out.get("cached"):
        bits.append(f"cached ({out['cached']})")
    bits.append(f"llm: {out.get('llm')}")
    if str(out.get("llm", "")).startswith("hf:") and any(x in str(out.get("llm")) for x in ("1.5B", "0.8B", "2B")):
        bits.append("tip: Ollama or --llm anthropic/openai give better answers")
    bits.append(f"{out.get('seconds', 0):.1f}s")
    if out.get("trace_id"):
        bits.append(f"trace: mw rag trace {out['trace_id']}")
    print("\n" + " | ".join(bits), file=sys.stderr)


# ---- commands ------------------------------------------------------------------------
def cmd_init(args) -> int:
    from .rag.config import RagConfig, dump_yaml

    path = Path(args.out)
    if path.exists() and not args.force:
        raise ValueError(f"{path} exists (use --force to overwrite)")
    cfg = RagConfig()
    if args.documents:
        cfg.documents.paths = list(args.documents)
    dump_yaml(cfg, path)
    print(f"Wrote {path} with every setting at its default. Edit it, then: "
          f"mw rag index --config {path}")
    return 0


def cmd_index(args) -> int:
    from .rag import Rag

    overrides = {**_index_overrides(args), **_query_overrides(args)}
    t0 = time.time()
    rag = Rag.build(args.documents or None, args.index, args.config, add=args.add,
                    progress=_say(args), **overrides)
    rep = rag.last_report
    if args.json:
        print(json.dumps({"report": rep, "info": rag.info()}, default=str))
        return 0
    print(f"Index {args.index}: {rep['documents']} documents, {rep['chunks']} chunks "
          f"({rep['changed']} new or changed, {rep['removed']} removed, {rep['embedded']} chunks embedded) "
          f"in {time.time() - t0:.1f}s")
    for path, err in rep["failed"].items():
        print(f"  could not read {_rel(path)}: {err}")
    cb = rep.get("colbert")
    if cb:
        print(f"  ColBERT ({cb['model']}): {cb['tokens']} token vectors, {cb['tokens_per_chunk']} per chunk "
              f"({cb['encoded']} chunks encoded, {cb['reused']} reused)"
              + (f", {cb['centroids']} centroids" if cb.get("centroids") else ""))
    pg = rep.get("pages")
    if pg:
        print(f"  ColPali ({pg['model']}): {pg['pages']} page images ({pg['rendered']} rendered and embedded, "
              f"{pg['reused']} reused), about {pg['tokens_per_page']} vectors per page")
    ctx = rep.get("contexts")
    if ctx:
        line = (f"  contextual retrieval: {ctx['generated']} contexts written, {ctx['cached']} reused"
                + (f", {ctx['failed']} failed" if ctx.get("failed") else ""))
        if ctx.get("llm"):
            line += (f" ({ctx['llm']}, {ctx.get('seconds', 0):.0f}s, {ctx.get('input_tokens', 0)} input / "
                     f"{ctx.get('output_tokens', 0)} output tokens)")
        print(line)
    print(f'Next: mw rag ask "your question"{"" if args.index == default_index() else f" --index {args.index}"}')
    return 0


def cmd_ask(args) -> int:
    rag = _load(args)
    out = rag.ask(args.question, mode=args.mode, session=args.session, use_cache=not args.no_cache)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, default=str))
    else:
        _print_answer(out, args.show_sources)
    return 0


def cmd_chat(args) -> int:
    rag = _load(args)
    if args.new:
        rag.forget(args.session)
    print("Ask about your documents. Empty line or Ctrl+C to quit; ':new' starts a new conversation.",
          file=sys.stderr)
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return 0
        if not q:
            return 0
        if q == ":new":
            rag.forget(args.session)
            print("(new conversation)", file=sys.stderr)
            continue
        out = rag.ask(q, mode=args.mode, session=args.session, use_cache=not args.no_cache)
        _print_answer(out, args.show_sources)


def cmd_search(args) -> int:
    rag = _load(args)
    hits = rag.find_text(args.query, args.top_k) if getattr(args, "exact", False) else rag.search(args.query, args.top_k)
    if args.json:
        print(json.dumps(hits, ensure_ascii=False, default=str))
        return 0
    for n, h in enumerate(hits, start=1):
        where = [_rel(h["source"])] + [f"{k} {h[k]}" for k in ("page", "row", "rows", "item") if k in h]
        if h.get("kind") == "page":
            where.append(f"page image: {_rel(h['image'])}")
        print(f"[{n}] {h['score']:.3f}  {', '.join(where)}")
        print("    " + (h["text"][:300].replace("\n", " ") or "(no text layer)"))
    return 0


def cmd_eval(args) -> int:
    rag = _load(args)
    metrics = None
    if args.metrics:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    if args.retrieval_only:
        metrics = ["retrieval"]
    rep = rag.evaluate(args.questions, answers=not args.retrieval_only, regenerate=args.regenerate,
                       seed=args.seed, progress=_say(args), metrics=metrics, name=args.name,
                       question_file=args.question_file)
    failed = []
    if args.min_recall is not None and (rep.get("recall@k") is None or rep["recall@k"] < args.min_recall):
        failed.append(f"recall@{rep['k']} {rep.get('recall@k')} < {args.min_recall}")
    if args.min_faithfulness is not None:
        f = rep["faithfulness"]
        if f is None or f < args.min_faithfulness:
            failed.append(f"faithfulness {f} < {args.min_faithfulness}")
    if args.json:
        out = {k: v for k, v in rep.items() if k != "details" or args.details}
        out["passed"] = not failed
        print(json.dumps(out, ensure_ascii=False, default=str))
    else:
        k = rep["k"]
        print(f"{rep['questions']} questions (by {rep['llm']}), run {rep['name']!r}")
        if rep.get("recall@k") is not None:
            print(f"  retrieval   recall@1 {rep['recall@1']:.3f}   recall@{k} {rep['recall@k']:.3f}   "
                  f"MRR {rep['mrr']:.3f}   doc recall@{k} {rep['doc_recall@k']:.3f}")
        names = [("context_precision", "context precision"), ("context_recall", "context recall"),
                 ("faithfulness", "faithfulness"), ("answer_relevance", "answer relevance"),
                 ("correctness", "correctness (judge)"), ("answered", "answered"),
                 ("citation_support", "citations supported")]
        shown = [(label, rep.get(key)) for key, label in names if rep.get(key) is not None]
        if shown:
            print("  answers     " + "   ".join(f"{label} {v:.3f}" for label, v in shown))
            cost = rep.get("cost") or {}
            print(f"  cost        {cost.get('answer_seconds_mean', 0):.1f}s, "
                  f"{cost.get('answer_llm_calls_mean', 0):.1f} LLM calls and "
                  f"{cost.get('answer_output_tokens_mean', 0):.0f} output tokens per answer "
                  f"(+{cost.get('judge_llm_calls', 0)} judge calls in total)")
        elif not args.retrieval_only:
            print("  answers not scored (needs a generative LLM)")
        print(f"Details: {_rel(rep['path'])}   Compare runs: mw rag compare {rep['name']} OTHER_RUN")
        for f in failed:
            print(f"check failed: {f}", file=sys.stderr)
    return 2 if failed else 0


def cmd_study(args) -> int:
    from .cli import CLIError
    from .rag.study import StudyError, StudySettings, run_study, summary

    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(args.documents[0]).resolve().stem.split("*")[0]).strip("-") or "documents"
    out = Path(args.out or f"mw-models/{stem}-rag-study-{time.strftime('%Y%m%d-%H%M%S')}")
    s = StudySettings(embedders=args.embedder or [], rerankers=args.reranker or [], **{k: getattr(args, k) for k in (
        "questions", "llm", "llm_url", "local_only", "write", "languages", "read", "max_hours", "device", "seed")})
    say = (lambda text: None) if args.json or args.quiet else (lambda text: print(text, flush=True))
    try:
        r = run_study(args.documents, folder=out, settings=s, say=say)
    except StudyError as exc:
        raise CLIError(str(exc)) from exc
    if args.json:
        print(json.dumps({**r, "report": str(out / "report.md")}, default=str))
        return 0
    print("\n" + "\n".join(summary(r)))
    print(f"\nThe report, with every setup that was tried: {out / 'report.md'}")
    print(f'The index over all documents: mw rag ask "your question" --index {out / "index"}')
    return 0


def cmd_compare(args) -> int:
    from .rag.evaluate import compare, load_run, render_comparison

    a = load_run(args.a, args.index)
    b = load_run(args.b, args.index)
    c = compare(a, b)
    if args.json:
        print(json.dumps(c, ensure_ascii=False, default=str))
    else:
        print(render_comparison(c))
    return 0


def cmd_trace(args) -> int:
    from .rag import trace

    if args.list:
        files = trace.list_traces(args.index)
        rows = []
        for f in files[-args.last:]:
            try:
                t = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rows.append({"id": t["id"], "seconds": t["seconds"], **{
                k: t["attrs"].get(k) for k in ("question", "mode_used", "cached")}})
        if args.json:
            print(json.dumps(rows, ensure_ascii=False))
        elif not rows:
            print("No traces yet: ask a question first")
        else:
            for r in rows:
                q = str(r.get("question") or "")
                print(f"{r['id']}  {r['seconds']:6.2f}s  {str(r.get('mode_used') or '-'):<10} "
                      f"{q[:70]}{'...' if len(q) > 70 else ''}")
        return 0
    t = trace.load(args.index, args.id)
    if args.export:
        n = trace.export(t, args.export)
        print(f"Sent {n} spans of trace {t['id']} to {args.export}")
        return 0
    if args.json:
        print(json.dumps(t, ensure_ascii=False))
        return 0
    print(trace.render(t, full=args.full))
    s = trace.summarize(t)
    print(f"\n{s['llm_calls']} LLM calls ({s['input_tokens']} input / {s['output_tokens']} output tokens, "
          f"{s['llm_seconds']:.2f}s), {s['searches']} searches ({s['search_seconds']:.2f}s)"
          + ("" if args.full else "   (--full shows prompts, replies and scores)"))
    return 0


def cmd_serve(args) -> int:
    import ray
    from ray import serve

    from .rag.serving import serve_rag

    serve.start(http_options={"host": args.host, "port": args.port})
    replicas: Any = "auto" if args.replicas == "auto" else int(args.replicas)
    serve_rag(args.index, name=args.name, num_replicas=replicas, overrides=_query_overrides(args))
    url = f"http://localhost:{args.port}/{args.name}"
    print(f"Serving {args.index} at {url}")
    print(f"  GET  info:  curl {url}")
    print(f"  POST ask:   curl -X POST {url} -H \"Content-Type: application/json\" "
          "-d \"{\\\"question\\\": \\\"...\\\"}\"")
    print("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        serve.shutdown()
        ray.shutdown()
    return 0


def cmd_info(args) -> int:
    from .rag.index import RagIndex

    index = RagIndex.load(args.index)
    info = index.info()
    try:  # Q-39: does the whole collection fit the answering LLM's context?
        from .rag import Rag

        info["long_context"] = Rag(index).long_context_check()
    except Exception as exc:  # informational only
        info["long_context"] = {"error": str(exc)}
    if args.json:
        print(json.dumps(info, default=str))
        return 0
    print(f"Index {info['index']}: {info['documents']} documents, {info['chunks']} chunks")
    print(f"  dense: {info['embedding_model'] or 'off'} ({info['dimensions'] or '-'} dims, "
          f"{info['vector_store'] or '-'})   bm25: {'on' if info['bm25'] else 'off'}")
    if info.get("colbert"):
        c = info["colbert"]
        print(f"  colbert: {c['model']} ({c['tokens']} token vectors of {c['dim']} dims"
              + (f", {c['centroids']} centroids" if c.get("centroids") else "") + ")")
    if info.get("pages"):
        p = info["pages"]
        print(f"  pages (ColPali): {p['model']} ({p['pages']} pages of {p['documents']} documents, "
              f"{p['vectors']} patch vectors)")
    print(f"  sources: {', '.join(info['sources'])}   updated {info['updated']}")
    lc = info.get("long_context") or {}
    if "corpus_tokens" in lc:
        if lc["fits"]:
            verdict = (f"fits the {lc['llm']} limit of {lc['limit']:,}: try mw rag ask --mode full, or "
                       "--long-context auto (compare with mw rag eval)")
        elif lc["limit"]:
            verdict = f"over the {lc['llm']} limit of {lc['limit']:,}: RAG it is"
        else:
            verdict = f"no long-context limit for {lc['llm']} on this machine"
        print(f"  whole collection: about {lc['corpus_tokens']:,} LLM tokens; {verdict}")
    for path, err in (info.get("failed") or {}).items():
        print(f"  could not read {_rel(path)}: {err}")
    return 0


def cmd_forget(args) -> int:
    from .rag.memory import Memory

    mem = Memory(Path(args.index) / "cache.sqlite")
    n = mem.clear_session(None if args.all else args.session)
    msg = f"Forgot {n} conversation turns"
    if args.cache:
        msg += f" and {mem.purge_answers(None)} cached answers"
    print(msg)
    return 0


# ---- parser ----------------------------------------------------------------------------
def _add_query_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("answering (override the index's settings for this run)")
    g.add_argument("--llm", type=_llm_option, metavar="PROVIDER[:MODEL]",
                   help="auto (default: Ollama if running, else Claude/OpenAI if their key is set, "
                        "else a local Hugging Face model), ollama[:MODEL], hf[:MODEL], "
                        "anthropic[:MODEL], openai[:MODEL], or extractive (no LLM)")
    g.add_argument("--llm-url", help="Ollama or OpenAI-compatible server URL")
    g.add_argument("--local-only", action="store_true",
                   help="auto never picks an API provider (documents stay on this machine)")
    g.add_argument("--mode", choices=("auto", "fast", "agent", "full"),
                   help="fast: one search; agent: the LLM searches until it can answer; full: no "
                        "search, the whole collection goes to the LLM; auto (default): fast, "
                        "switching to agent when retrieval is weak")
    g.add_argument("--long-context", choices=("off", "auto"),
                   help="auto: answer from the whole collection (mode full) when it fits the LLM's "
                        "long-context limit (mw rag info shows whether it does)")
    g.add_argument("--long-context-tokens", type=int, metavar="N",
                   help="long-context limit in estimated tokens (default: by provider)")
    g.add_argument("--decompose", action="store_true",
                   help="split a question with several conditions into sub-questions for reranking "
                        "(one LLM call per search)")
    g.add_argument("--abstain", action="store_true",
                   help="check whether the sources are enough to answer; if not, search more, then say "
                        "what is missing instead of guessing")
    g.add_argument("--protocol", choices=("auto", "tools", "json"),
                   help="how the agent calls search: native tool calls or JSON replies (auto: tools "
                        "when the model supports them)")
    g.add_argument("--no-exact-search", action="store_true",
                   help="don't give the agent the exact-text tool (find_text)")
    g.add_argument("--reranker", metavar="NAME|llm|colbert|none",
                   help="cross-encoder (default cross-encoder/ettin-reranker-17m-v1), llm / llm:listwise / "
                        "llm:pointwise (the LLM ranks passages), colbert[:MODEL] (late interaction), "
                        "or none")
    g.add_argument("--source", choices=("auto", "text", "pages", "both"),
                   help="answer from text chunks, page images (ColPali index) or both "
                        "(auto: both when the index has page images)")
    g.add_argument("--no-colbert", action="store_true",
                   help="leave the index's ColBERT vectors out of this search")
    g.add_argument("--page-top-k", type=int, help="page images given to the LLM (default 3)")
    g.add_argument("--vision-model", metavar="MODEL",
                   help="model that reads page images (default: the answering model when it can see "
                        "images, Qwen3-VL for local Hugging Face answers)")
    g.add_argument("--fusion", choices=("rrf", "weighted"))
    g.add_argument("--top-k", type=int, help="passages given to the LLM (default 10)")
    g.add_argument("--candidates", type=int, help="passages per retriever before fusion (default 50)")
    g.add_argument("--max-steps", type=int, help="agent: most searches (default 4)")
    g.add_argument("--escalate-below", type=float,
                   help="auto: switch to agent when the best reranker score is below this (default 0.35)")
    g.add_argument("--no-memory", action="store_true", help="no conversation memory")
    g.add_argument("--no-answer-cache", action="store_true", help="don't cache answers")
    g.add_argument("--semantic-cache", action="store_true",
                   help="reuse answers to near-identical questions")
    g.add_argument("--long-term-memory", action="store_true",
                   help="recall relevant exchanges from earlier conversations")
    g.add_argument("--corrective", action="store_true",
                   help="corrective RAG: grade passages, re-search when none helps, check the answer "
                        "against its sources and repair unsupported sentences (more LLM calls)")
    g.add_argument("--verify", action="store_true",
                   help="check every answer sentence against the sources it cites")
    g.add_argument("--verifier", choices=("llm", "nli"),
                   help="citation checker: the LLM (default) or a small local entailment model")
    g.add_argument("--no-trace", action="store_true", help="don't write a trace of this answer")
    g.add_argument("--trace-export", choices=("none", "otel", "langfuse"),
                   help="also send traces to an OpenTelemetry collector or Langfuse")
    g.add_argument("--set", type=_set_option, action="append", metavar="SECTION.KEY=VALUE",
                   help="any query-time setting, e.g. --set retrieval.reranker=llm (repeatable)")


def add_rag_parser(sub) -> None:
    r = sub.add_parser("rag", help="retrieval-augmented generation: index documents, ask questions",
                       description="Answer questions from your documents with hybrid search "
                                   "(BM25 + vectors + reranker) and a local or API LLM.")
    rs = r.add_subparsers(dest="rag_command", required=True)

    def with_index(p):
        p.add_argument("--index", default=default_index(),
                       help="index folder (default ./mw-rag-index, env MW_RAG_INDEX)")
        return p

    ini = rs.add_parser("init", help="write a rag.yaml with every setting at its default")
    ini.add_argument("documents", nargs="*")
    ini.add_argument("-o", "--out", default="rag.yaml")
    ini.add_argument("--force", action="store_true")
    ini.set_defaults(func=cmd_init)

    ix = with_index(rs.add_parser("index", help="build or update an index from documents",
                                  description="Index files and folders (PDF, DOCX, HTML, Markdown, "
                                              "text, CSV, JSON). Re-running only processes changed files."))
    ix.add_argument("documents", nargs="*", help="files, folders or globs (default: the index's own)")
    ix.add_argument("--config", help="rag.yaml with any settings (flags override it)")
    ix.add_argument("--add", action="store_true", help="add these documents to the index's sources")
    ix.add_argument("--embedder", metavar="NAME",
                    help="sentence-transformers name (default BAAI/bge-small-en-v1.5), "
                         "openai:<model>, or hashing (no download)")
    ix.add_argument("--chunking", choices=("recursive", "fixed", "page", "none"))
    ix.add_argument("--chunk-size", type=int, help="tokens per chunk (default 250)")
    ix.add_argument("--chunk-overlap", type=int, help="tokens shared by neighbouring chunks (default 25)")
    ix.add_argument("--titles", action="store_true",
                    help="search every chunk together with the title of its document and the heading above it")
    ix.add_argument("--exclude", help="comma-separated folder or file patterns to skip")
    ix.add_argument("--no-bm25", action="store_true", help="no keyword index")
    ix.add_argument("--no-dense", action="store_true", help="no vectors (keyword search only)")
    ix.add_argument("--vector-store", choices=("auto", "faiss", "numpy"))
    ix.add_argument("--parallel", choices=("auto", "on", "off"),
                    help="Ray tasks for parsing and Ray actors for embedding (auto: large corpora)")
    ix.add_argument("--device", choices=("auto", "gpu", "cpu"))
    ix.add_argument("--contextual", action="store_true",
                    help="contextual retrieval: an LLM writes a short context for every chunk "
                         "(one LLM call per new chunk)")
    ix.add_argument("--contextual-llm", type=_contextual_llm, metavar="PROVIDER[:MODEL]",
                    help="LLM that writes the contexts (default: the answering LLM); implies --contextual")
    ix.add_argument("--colbert", action="store_true",
                    help="also store ColBERT token vectors (late interaction; a third retriever)")
    ix.add_argument("--colbert-model", metavar="NAME",
                    help="ColBERT checkpoint (default answerdotai/answerai-colbert-small-v1); implies --colbert")
    ix.add_argument("--visual", action="store_true",
                    help="also index PDF pages and images as page images with ColPali (slow without a GPU)")
    ix.add_argument("--visual-model", metavar="NAME",
                    help="ColPali-family model (default: vidore/colqwen2.5-v0.2 on a GPU, "
                         "ModernVBERT/colmodernvbert on a CPU); implies --visual")
    ix.add_argument("--json", action="store_true")
    ix.add_argument("-q", "--quiet", action="store_true")
    _add_query_flags(ix)
    ix.set_defaults(func=cmd_index)

    for name, fn, hlp in (("ask", cmd_ask, "answer one question"),
                          ("chat", cmd_chat, "ask questions interactively")):
        p = with_index(rs.add_parser(name, help=hlp))
        if name == "ask":
            p.add_argument("question")
            p.add_argument("--json", action="store_true", help="print the full result as JSON")
        else:
            p.add_argument("--new", action="store_true", help="start a new conversation")
        p.add_argument("--session", default="default", help="conversation name (memory is per session)")
        p.add_argument("--no-cache", action="store_true", help="don't use cached answers")
        p.add_argument("--show-sources", action="store_true", help="list every passage with its text")
        _add_query_flags(p)
        p.set_defaults(func=fn)

    se = with_index(rs.add_parser("search", help="show the best passages (no LLM)"))
    se.add_argument("query")
    se.add_argument("--top-k", type=int, default=None)
    se.add_argument("--reranker", metavar="NAME|llm|colbert|none")
    se.add_argument("--fusion", choices=("rrf", "weighted"))
    se.add_argument("--source", choices=("auto", "text", "pages", "both"))
    se.add_argument("--no-colbert", action="store_true")
    se.add_argument("--exact", action="store_true",
                    help="passages containing the exact text (case and spacing ignored), not a ranked search")
    se.add_argument("--json", action="store_true")
    se.set_defaults(func=cmd_search)

    ev = with_index(rs.add_parser("eval", help="score retrieval and answers on generated questions"))
    ev.add_argument("--questions", type=int, default=30)
    ev.add_argument("--retrieval-only", action="store_true", help="skip answer faithfulness")
    ev.add_argument("--regenerate", action="store_true", help="write new questions")
    ev.add_argument("--min-recall", type=float, help="exit with code 2 if recall@k is lower")
    ev.add_argument("--min-faithfulness", type=float, help="exit with code 2 if faithfulness is lower")
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--details", action="store_true", help="with --json: include every question")
    ev.add_argument("--name", help="name of this run, for mw rag compare (default: run-<time>)")
    ev.add_argument("--metrics", help="comma-separated subset of: retrieval, context_precision, "
                                      "context_recall, faithfulness, answer_relevance, correctness")
    ev.add_argument("--question-file", help="use these questions (e.g. another index's "
                                            "eval_questions.jsonl) so two indexes answer the same ones")
    ev.add_argument("--json", action="store_true")
    _add_query_flags(ev)
    ev.set_defaults(func=cmd_eval)

    st = rs.add_parser("study", help="find the setup that finds the most in your documents, with a score that you can trust",
                       description="Compares passage sizes, keyword search and search by meaning, embedding models and "
                                   "rerankers with plain mw rag index, by how much text must be read until the answer is "
                                   "found. Questions that were locked away are opened once, at the end, for the best setup "
                                   "and the plain one, and the better one becomes the index. Needs questions whose answers "
                                   "stand in the documents: yours, or written by a language model.")
    st.add_argument("documents", nargs="+", help="files, folders or globs")
    st.add_argument("--questions", metavar="FILE",
                    help="questions of people (CSV, Excel, JSON): columns question and quote (the text that answers it) or "
                         "answer, and source (the name of the document) if you know it")
    st.add_argument("--llm", default="auto", metavar="PROVIDER[:MODEL]",
                    help="writes questions when there are fewer than 60 from people: auto, ollama, hf, anthropic, openai, each "
                         "with :MODEL if you like, or none")
    st.add_argument("--llm-url", metavar="URL", help="Ollama or OpenAI-compatible server")
    st.add_argument("--local-only", action="store_true", help="never send texts to an online model")
    st.add_argument("--write", type=int, default=150, metavar="N", help="questions by the language model (default 150)")
    st.add_argument("--embedder", action="append", metavar="NAME", help="an embedding model to try as well (repeatable)")
    st.add_argument("--reranker", action="append", metavar="NAME", help="a reranker to try as well (repeatable)")
    st.add_argument("--languages", choices=("auto", "english", "many"), default="auto",
                    help="models for English or for many languages (default: from the texts)")
    st.add_argument("--read", type=int, metavar="TOKENS",
                    help="text that the answering model reads per question (default: as much as plain mw rag gives it)")
    st.add_argument("--max-hours", type=float, default=2.0, help="time for writing questions and comparing (default 2)")
    st.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    st.add_argument("--seed", type=int, default=0)
    st.add_argument("-o", "--out", help="folder of the study (default mw-models/<documents>-rag-study-<time>)")
    st.add_argument("--json", action="store_true", help="print the report as one JSON object")
    st.add_argument("-q", "--quiet", action="store_true")
    st.set_defaults(func=cmd_study)

    cp = with_index(rs.add_parser("compare", help="show two eval runs side by side",
                                  description="Compare two runs of mw rag eval: each metric, the "
                                              "difference, per-question wins and the settings that differ. "
                                              "A run is a name in INDEX/evals or a path to its JSON."))
    cp.add_argument("a")
    cp.add_argument("b")
    cp.add_argument("--json", action="store_true")
    cp.set_defaults(func=cmd_compare)

    tr = with_index(rs.add_parser("trace", help="show every step of an answer",
                                  description="Show the trace of an answer: searches with their scores, "
                                              "LLM calls with prompts and tokens, agent decisions, checks."))
    tr.add_argument("id", nargs="?", default=None, help="trace id or part of it (default: the last one)")
    tr.add_argument("--list", action="store_true", help="list recent traces")
    tr.add_argument("--last", type=int, default=20, help="with --list: how many")
    tr.add_argument("--full", action="store_true", help="also print prompts, replies and score lists")
    tr.add_argument("--export", choices=("otel", "langfuse"), help="send this trace to OpenTelemetry or Langfuse")
    tr.add_argument("--json", action="store_true")
    tr.set_defaults(func=cmd_trace)

    sv = with_index(rs.add_parser("serve", help="serve the index over HTTP with Ray Serve"))
    sv.add_argument("--name", default="rag")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--replicas", default="1")
    _add_query_flags(sv)
    sv.set_defaults(func=cmd_serve)

    inf = with_index(rs.add_parser("info", help="describe an index"))
    inf.add_argument("--json", action="store_true")
    inf.set_defaults(func=cmd_info)

    fg = with_index(rs.add_parser("forget", help="clear conversation memory (and cached answers)"))
    fg.add_argument("--session", default="default")
    fg.add_argument("--all", action="store_true", help="every session")
    fg.add_argument("--cache", action="store_true", help="also clear cached answers")
    fg.set_defaults(func=cmd_forget)
