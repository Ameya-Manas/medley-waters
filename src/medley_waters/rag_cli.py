"""``mw rag`` commands (SPEC L-10, section Q).

    mw rag index ./docs                 build or update an index (incremental)
    mw rag ask "How long do refunds take?"
    mw rag chat                         interactive, with conversation memory
    mw rag search "error E1042"         passages only, no LLM
    mw rag eval                         recall@k and faithfulness on generated questions
    mw rag serve --port 8000            Ray Serve endpoint
    mw rag info | forget | init

The index folder defaults to ./mw-rag-index (env MW_RAG_INDEX).
"""
from __future__ import annotations

import argparse
import json
import os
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


def _index_overrides(args) -> dict[str, Any]:
    o: dict[str, Any] = {}
    if getattr(args, "embedder", None):
        o["embedding.model"] = args.embedder
    if getattr(args, "chunking", None):
        o["chunking.strategy"] = args.chunking
    if getattr(args, "chunk_size", None):
        o["chunking.chunk_size"] = args.chunk_size
    if getattr(args, "chunk_overlap", None) is not None:
        o["chunking.chunk_overlap"] = args.chunk_overlap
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
            if s.get("heading"):
                where.append(f"§ {s['heading']}")
            print(f"  [{s['n']}] {', '.join(where)}")
            if show_sources:
                print("      " + s["text"][:300].replace("\n", " "))
    bits = [f"mode: {out.get('mode_used')}"]
    if out.get("escalated"):
        bits.append(f"escalated to agent ({out.get('escalation_reason')})")
    if out.get("mode_used") == "agent":
        bits.append(f"{len(out.get('steps', []))} searches")
    if out.get("cached"):
        bits.append(f"cached ({out['cached']})")
    bits.append(f"llm: {out.get('llm')}")
    if str(out.get("llm", "")).startswith("hf:") and "1.5B" in str(out.get("llm")):
        bits.append("tip: Ollama or --llm anthropic/openai give better answers")
    bits.append(f"{out.get('seconds', 0):.1f}s")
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
    hits = rag.search(args.query, args.top_k)
    if args.json:
        print(json.dumps(hits, ensure_ascii=False, default=str))
        return 0
    for n, h in enumerate(hits, start=1):
        where = [_rel(h["source"])] + [f"{k} {h[k]}" for k in ("page", "row", "rows", "item") if k in h]
        print(f"[{n}] {h['score']:.3f}  {', '.join(where)}")
        print("    " + h["text"][:300].replace("\n", " "))
    return 0


def cmd_eval(args) -> int:
    rag = _load(args)
    rep = rag.evaluate(args.questions, answers=not args.retrieval_only, regenerate=args.regenerate,
                       seed=args.seed, progress=_say(args))
    failed = []
    if args.min_recall is not None and rep["recall@k"] < args.min_recall:
        failed.append(f"recall@{rep['k']} {rep['recall@k']:.3f} < {args.min_recall}")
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
        print(f"{rep['questions']} questions generated from the documents (by {rep['llm']})")
        print(f"  recall@1 {rep['recall@1']:.3f}   recall@{k} {rep['recall@k']:.3f}   "
              f"MRR {rep['mrr']:.3f}   doc recall@{k} {rep[f'doc_recall@{k}']:.3f}")
        if rep["faithfulness"] is not None:
            print(f"  faithfulness {rep['faithfulness']:.3f}   answered {rep['answered']:.3f}")
        elif not args.retrieval_only:
            print("  answers not scored (needs a generative LLM)")
        print(f"Details: {_rel(str(Path(args.index) / 'eval_report.json'))}")
        for f in failed:
            print(f"check failed: {f}", file=sys.stderr)
    return 2 if failed else 0


def cmd_serve(args) -> int:
    import ray
    from ray import serve

    from .rag.serve import serve_rag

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

    info = RagIndex.load(args.index).info()
    if args.json:
        print(json.dumps(info, default=str))
        return 0
    print(f"Index {info['index']}: {info['documents']} documents, {info['chunks']} chunks")
    print(f"  dense: {info['embedding_model'] or 'off'} ({info['dimensions'] or '-'} dims, "
          f"{info['vector_store'] or '-'})   bm25: {'on' if info['bm25'] else 'off'}")
    print(f"  sources: {', '.join(info['sources'])}   updated {info['updated']}")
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
    g.add_argument("--mode", choices=("auto", "fast", "agent"),
                   help="fast: one search; agent: the LLM searches until it can answer; auto "
                        "(default): fast, switching to agent when retrieval is weak")
    g.add_argument("--reranker", metavar="NAME|none", help="cross-encoder (default BAAI/bge-reranker-base)")
    g.add_argument("--fusion", choices=("rrf", "weighted"))
    g.add_argument("--top-k", type=int, help="passages given to the LLM (default 5)")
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
    ix.add_argument("--chunk-size", type=int, help="tokens per chunk (default 500)")
    ix.add_argument("--chunk-overlap", type=int, help="tokens shared by neighbouring chunks (default 50)")
    ix.add_argument("--exclude", help="comma-separated folder or file patterns to skip")
    ix.add_argument("--no-bm25", action="store_true", help="no keyword index")
    ix.add_argument("--no-dense", action="store_true", help="no vectors (keyword search only)")
    ix.add_argument("--vector-store", choices=("auto", "faiss", "numpy"))
    ix.add_argument("--parallel", choices=("auto", "on", "off"),
                    help="Ray tasks for parsing and Ray actors for embedding (auto: large corpora)")
    ix.add_argument("--device", choices=("auto", "gpu", "cpu"))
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
    se.add_argument("--reranker", metavar="NAME|none")
    se.add_argument("--fusion", choices=("rrf", "weighted"))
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
    ev.add_argument("--json", action="store_true")
    _add_query_flags(ev)
    ev.set_defaults(func=cmd_eval)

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
