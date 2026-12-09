"""Newer small retrieval models against the current defaults (SPEC Q-41).

Runs the real ``mw rag`` search on BEIR SciFact (5,183 abstracts, 300 test claims, human
relevance labels) and reports nDCG@10, recall@k, MRR@10 and seconds per query for:

- hybrid BM25 + bge-small-en-v1.5, reranked by bge-reranker-base (the current default);
- the same candidates reranked by Qwen3-Reranker-0.6B;
- dense and hybrid search with Qwen3-Embedding-0.6B instead of bge-small.

    python benchmarks/rag_models.py --data DATA/scifact --work WORK [--out results.json]

Download the data with ``huggingface_hub.snapshot_download("mteb/scifact",
repo_type="dataset")``. No LLM is needed. Measured numbers are in
``docs/agentic-rag-how-it-works.md``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from late_interaction import SKIP, folder_mb, run_setups  # noqa: E402

QWEN_EMBEDDER = "Qwen/Qwen3-Embedding-0.6B"
QWEN_RERANKER = "Qwen/Qwen3-Reranker-0.6B"


def load_beir(data: Path):
    corpus = [json.loads(line) for line in open(data / "corpus.jsonl", encoding="utf-8")]
    queries = {}
    for line in open(data / "queries.jsonl", encoding="utf-8"):
        q = json.loads(line)
        queries[str(q["_id"])] = q["text"]
    qrels: dict[str, dict] = {}
    with open(data / "qrels" / "test.tsv", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            qid, did, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[did] = int(score)
    return corpus, {q: t for q, t in queries.items() if q in qrels}, qrels


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--out")
    p.add_argument("--queries", type=int, default=0, help="use only the first N test queries (0 = all)")
    p.add_argument("--skip-embedder", action="store_true", help="do not build the Qwen3-Embedding index")
    p.add_argument("--skip", default="", help="comma-separated setup names (or parts) not to run")
    args = p.parse_args()
    SKIP.update(x.strip() for x in args.skip.split(",") if x.strip())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from medley_waters import rag as mw_rag

    data, work = Path(args.data), Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    corpus, queries, qrels = load_beir(data)
    if args.queries:
        queries = dict(list(queries.items())[: args.queries])
    docs = work / "docs"
    docs.mkdir(exist_ok=True)
    item_to_id = {}
    with open(docs / "corpus.jsonl", "w", encoding="utf-8") as fh:
        for i, d in enumerate(corpus, start=1):
            fh.write(json.dumps({"title": d.get("title", ""), "text": d["text"]}) + "\n")
            item_to_id[i] = str(d["_id"])

    def to_ids(hits):
        out = []
        for h in hits:
            did = item_to_id[h.meta["item"]]
            if did not in out:
                out.append(did)
        return out

    results = []
    indexes = [("bge-small", "BAAI/bge-small-en-v1.5")]
    if not args.skip_embedder:
        indexes.append(("qwen3-emb", QWEN_EMBEDDER))
    for short, model in indexes:
        t0 = time.time()
        rag = mw_rag.index([str(docs)], str(work / f"index-{short}"), **{
            "chunking.strategy": "none", "embedding.model": model, "llm.provider": "extractive",
            "embedding.batch_size": 16}, progress=print)
        index_sec = round(time.time() - t0, 1)
        size = {"hybrid": folder_mb(work / f"index-{short}", ["vectors.npy", "bm25*"])}
        setups = [
            (f"dense {short}", {"retrieval.reranker": None, "retrieval.bm25": False}, "hybrid"),
            (f"hybrid {short}, no reranker", {"retrieval.reranker": None}, "hybrid"),
        ]
        if short == "bge-small":  # rerankers compared on the same candidates
            setups += [
                (f"hybrid {short} + bge-reranker-base", {}, "hybrid"),
                (f"hybrid {short} + Qwen3-Reranker-0.6B", {"retrieval.reranker": QWEN_RERANKER}, "hybrid"),
            ]
        for r in run_setups(rag, setups, queries, to_ids, qrels, 10, size):
            r["index_seconds"] = index_sec
            results.append(r)
    if args.out:
        out = Path(args.out)
        old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
        names = {r["setup"] for r in results}
        results = [r for r in old if r["setup"] not in names] + results
        out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    cols = ["setup", "ndcg@10", "recall@1", "recall@5", "recall@10", "mrr@10", "seconds_per_query", "index_seconds"]
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in results:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")


if __name__ == "__main__":
    main()
