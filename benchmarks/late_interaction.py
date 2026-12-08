"""Retrieval benchmark: ColBERT and ColPali against the default hybrid search (SPEC Q-34).

Two public test sets with human relevance labels, run through the real ``mw rag`` code
(indexing, fusion, rerankers), so the numbers describe what a user gets:

    # text: BEIR SciFact (5,183 abstracts, 300 test claims)
    python benchmarks/late_interaction.py beir --data DATA/scifact --work WORK

    # page images: ViDoRe v3 (real PDFs, human-checked queries and page labels)
    python benchmarks/late_interaction.py vidore --data DATA/vidore_v3_hr --work WORK \
        --docs a_demographic,employment_and_social_developments_in_europe-KE,european_network,research_perspectives,future-oriented

Download the data with ``huggingface_hub.snapshot_download`` (repo_type="dataset"):
``mteb/scifact`` and ``vidore/vidore_v3_hr``. Retrieval metrics need no LLM.

Metrics: nDCG@10 (graded relevance, the BEIR / ViDoRe headline number), recall@k and
MRR@10, plus seconds per query and index size. For PDFs, text chunks are mapped to the
page they come from and repeated pages are dropped, so text and page-image retrieval are
scored on the same unit: the page.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np


def ndcg(ranked: list, rel: dict, k: int = 10) -> float:
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall(ranked: list, rel: dict, k: int) -> float:
    pos = {d for d, r in rel.items() if r > 0}
    return len(pos & set(ranked[:k])) / len(pos) if pos else 0.0


def mrr(ranked: list, rel: dict, k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def folder_mb(folder: Path, patterns: list[str]) -> float:
    return round(sum(f.stat().st_size for p in patterns for f in folder.glob(p)) / 1e6, 1)


def score_runs(name, runs: dict, qrels: dict, extra: dict) -> dict:
    out = {"setup": name, "queries": len(runs)}
    for k in (1, 5, 10):
        out[f"recall@{k}"] = round(float(np.mean([recall(runs[q], qrels[q], k) for q in runs])), 4)
    out["ndcg@10"] = round(float(np.mean([ndcg(runs[q], qrels[q], 10) for q in runs])), 4)
    out["ndcg@5"] = round(float(np.mean([ndcg(runs[q], qrels[q], 5) for q in runs])), 4)
    out["mrr@10"] = round(float(np.mean([mrr(runs[q], qrels[q], 10) for q in runs])), 4)
    out.update(extra)
    print(json.dumps(out), flush=True)
    return out


def retriever_for(rag, **settings):
    """A Retriever over the same index with some query-time settings changed."""
    from medley_waters.rag.retrieval import Retriever

    cfg = rag.config.copy()
    for key, value in settings.items():
        section, name = key.split(".")
        setattr(getattr(cfg, section), name, value)
    return Retriever(rag.index, cfg)


SKIP: set[str] = set()  # --skip: setup names (or parts of them) not to run


def run_setups(rag, setups, queries: dict, to_ids, qrels, top_k: int, sizes: dict) -> list[dict]:
    results = []
    for name, settings, size_key in setups:
        if any(part.lower() in name.lower() for part in SKIP):
            continue
        r = retriever_for(rag, **settings)
        r.search(next(iter(queries.values())), top_k)  # load models before timing
        runs, t0 = {}, time.time()
        for qid, text in queries.items():
            runs[qid] = to_ids(r.search(text, top_k).hits)
        sec = (time.time() - t0) / max(1, len(queries))
        results.append(score_runs(name, runs, qrels, {"seconds_per_query": round(sec, 3),
                                                      "index_mb": sizes.get(size_key)}))
    return results


# ---- BEIR ------------------------------------------------------------------------------------
def beir(args) -> list[dict]:
    from medley_waters import rag as mw_rag

    data, work = Path(args.data), Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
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
    queries = {q: t for q, t in queries.items() if q in qrels}
    docs = work / "docs"
    docs.mkdir(exist_ok=True)
    item_to_id = {}
    with open(docs / "corpus.jsonl", "w", encoding="utf-8") as fh:
        for i, d in enumerate(corpus, start=1):
            fh.write(json.dumps({"title": d.get("title", ""), "text": d["text"]}) + "\n")
            item_to_id[i] = str(d["_id"])
    timings = {}
    t0 = time.time()
    rag = mw_rag.index([str(docs)], str(work / "index"), **{
        "chunking.strategy": "none", "colbert.enabled": True, "colbert.model": args.colbert_model,
        "llm.provider": "extractive"}, progress=print)
    timings["index_seconds"] = round(time.time() - t0, 1)
    print(json.dumps(rag.last_report, default=str)[:600])
    idx = Path(work / "index")
    prefix = rag.index.manifest["stores"]["colbert"]
    sizes = {"dense": folder_mb(idx, ["vectors.npy"]), "bm25": folder_mb(idx, ["bm25*"]),
             "colbert": folder_mb(idx, [f"{prefix}_*.npy"])}
    sizes["hybrid"] = round(sizes["dense"] + sizes["bm25"], 1)
    sizes["all"] = round(sizes["hybrid"] + sizes["colbert"], 1)

    def to_ids(hits):
        out = []
        for h in hits:
            did = item_to_id[h.meta["item"]]
            if did not in out:
                out.append(did)
        return out

    off = {"retrieval.reranker": None}
    setups = [
        ("BM25", {**off, "retrieval.dense": False, "retrieval.colbert": False}, "bm25"),
        ("dense (bge-small)", {**off, "retrieval.bm25": False, "retrieval.colbert": False}, "dense"),
        ("hybrid BM25 + dense", {**off, "retrieval.colbert": False}, "hybrid"),
        ("hybrid + cross-encoder (current default)", {"retrieval.colbert": False}, "hybrid"),
        (f"ColBERT ({args.colbert_model.split('/')[-1]})",
         {**off, "retrieval.bm25": False, "retrieval.dense": False}, "colbert"),
        ("hybrid + ColBERT (3-way RRF)", off, "all"),
        ("hybrid + ColBERT + cross-encoder", {}, "all"),
        ("hybrid, ColBERT reranker", {"retrieval.colbert": False, "retrieval.reranker": "colbert"}, "all"),
        ("ColBERT, centroid search (PLAID-style)",
         {**off, "retrieval.bm25": False, "retrieval.dense": False, "colbert.search": "centroid"}, "colbert"),
    ]
    if "centroid" in [s[1].get("colbert.search") for s in setups] and rag.index.colbert.centroids is None:
        rag.index.colbert.train_centroids()
    results = run_setups(rag, setups, queries, to_ids, qrels, 10, sizes)
    for r in results:
        r.update(timings)
    return results


# ---- ViDoRe ----------------------------------------------------------------------------------
def _parquet(folder: Path, columns=None):
    import pyarrow.parquet as pq

    files = sorted(folder.glob("*.parquet"))
    import pyarrow as pa

    return pa.concat_tables([pq.read_table(f, columns=columns) for f in files]).to_pandas()


def vidore(args) -> list[dict]:
    import shutil

    from medley_waters import rag as mw_rag

    data, work = Path(args.data), Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    meta = _parquet(data / "documents_metadata")
    corpus = _parquet(data / "corpus", ["corpus_id", "doc_id", "page_number_in_doc"])
    queries = _parquet(data / "queries", ["query_id", "query", "language", "content_type"])
    qrels_df = _parquet(data / "qrels", ["query_id", "corpus_id", "score"])
    wanted = [d for d in meta.doc_id if any(d.startswith(p) for p in args.docs.split(","))] if args.docs \
        else list(meta.doc_id)
    pdfs = work / "pdfs"
    pdfs.mkdir(exist_ok=True)
    file_of = dict(zip(meta.doc_id, meta.file_name))
    for d in wanted:
        if not (pdfs / file_of[d]).exists():
            shutil.copy(data / "pdfs" / file_of[d], pdfs / file_of[d])
    page_key = {int(r.corpus_id): (r.doc_id, int(r.page_number_in_doc) + 1) for r in corpus.itertuples()}
    qrels: dict[str, dict] = {}
    docs_of: dict[str, set] = {}
    for r in qrels_df.itertuples():
        key = page_key[int(r.corpus_id)]
        qrels.setdefault(str(r.query_id), {})[f"{key[0]}#{key[1]}"] = int(r.score)
        docs_of.setdefault(str(r.query_id), set()).add(key[0])
    qs = queries[queries.language == "english"]
    selected = {str(r.query_id): r.query for r in qs.itertuples()
                if docs_of.get(str(r.query_id)) and docs_of[str(r.query_id)] <= set(wanted)}
    print(f"{len(wanted)} documents, {len(selected)} English queries", flush=True)
    t0 = time.time()
    rag = mw_rag.index([str(pdfs)], str(work / "index"), **{
        "visual.enabled": True, "visual.model": args.visual_model, "colbert.enabled": True,
        "llm.provider": "extractive"}, progress=print)
    index_seconds = round(time.time() - t0, 1)
    print(json.dumps(rag.last_report, default=str)[:800], flush=True)
    stem_to_doc = {Path(file_of[d]).stem: d for d in wanted}

    def to_pages(hits):
        out = []
        for h in hits:
            key = f"{stem_to_doc[Path(h.meta['source']).stem]}#{h.meta.get('page')}"
            if key not in out:
                out.append(key)
        return out

    idx = Path(work / "index")
    st = rag.index.manifest["stores"]
    sizes = {"hybrid": folder_mb(idx, ["vectors.npy", "bm25*"]),
             "colbert": folder_mb(idx, [f"{st['colbert']}_*.npy"]),
             "pages": round(folder_mb(idx, [f"{st['pages']}_*.npy"]) + folder_mb(idx / "pages", ["*.jpg"]), 1)}
    text = {"retrieval.source": "text"}
    off = {"retrieval.reranker": None}
    k = 20  # text chunks: several chunks can come from one page; deduplicated to pages
    setups = [
        ("BM25 (pypdf text)", {**text, **off, "retrieval.dense": False, "retrieval.colbert": False,
                               "retrieval.top_k": k}, "hybrid"),
        ("hybrid BM25 + dense", {**text, **off, "retrieval.colbert": False, "retrieval.top_k": k}, "hybrid"),
        ("hybrid + cross-encoder (current default)", {**text, "retrieval.colbert": False,
                                                       "retrieval.top_k": k}, "hybrid"),
        ("ColBERT on pypdf text", {**text, **off, "retrieval.bm25": False, "retrieval.dense": False,
                                   "retrieval.top_k": k}, "colbert"),
        ("hybrid + ColBERT + cross-encoder", {**text, "retrieval.top_k": k}, "colbert"),
        ("hybrid, ColBERT reranker", {**text, "retrieval.colbert": False, "retrieval.reranker": "colbert",
                                      "retrieval.top_k": k}, "colbert"),
        (f"ColPali page images ({rag.config.visual.model.split('/')[-1]})",
         {"retrieval.source": "pages", "retrieval.page_top_k": 10}, "pages"),
    ]
    results = run_setups(rag, setups, selected, to_pages, qrels, k, sizes)
    for r in results:
        r["index_seconds"] = index_seconds
        r["pages"] = len(rag.index.pages)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="bench", required=True)
    b = sub.add_parser("beir")
    b.add_argument("--data", required=True)
    b.add_argument("--work", required=True)
    b.add_argument("--colbert-model", default="answerdotai/answerai-colbert-small-v1")
    v = sub.add_parser("vidore")
    v.add_argument("--data", required=True)
    v.add_argument("--work", required=True)
    v.add_argument("--docs", help="comma-separated doc_id prefixes (default: all)")
    v.add_argument("--visual-model", default="auto")
    for s in (b, v):
        s.add_argument("--out", help="write the results as JSON here (added to the setups already there)")
        s.add_argument("--skip", default="", help="comma-separated setup names (or parts) not to run")
    args = p.parse_args()
    SKIP.update(x.strip() for x in args.skip.split(",") if x.strip())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    results = beir(args) if args.bench == "beir" else vidore(args)
    if args.out:
        out = Path(args.out)
        old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
        names = {r["setup"] for r in results}
        results = [r for r in old if r["setup"] not in names] + results
        out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    cols = ["setup", "ndcg@10", "recall@1", "recall@5", "recall@10", "mrr@10", "seconds_per_query", "index_mb"]
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in results:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")


if __name__ == "__main__":
    main()
