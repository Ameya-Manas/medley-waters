"""Agentic RAG measurements on public data (SPEC Q-35 .. Q-40).

Each experiment runs the real ``mw rag`` pipeline with a local LLM (no API key needed):

    # Q-35/Q-36: does the agent follow its protocol and find both hops? (HotpotQA)
    python benchmarks/agentic_rag.py agent --data DATA --work WORK --questions 20 \
        --llm hf:Qwen/Qwen2.5-1.5B-Instruct:json --llm hf:Qwen/Qwen3.5-2B:auto

    # Q-37: question splitting at the rerank stage (HotpotQA, retrieval only)
    python benchmarks/agentic_rag.py decompose --data DATA --work WORK --questions 100

    # Q-40: sufficient-context check on answerable and unanswerable questions (SQuAD 2.0)
    python benchmarks/agentic_rag.py abstain --data DATA --work WORK --questions 20

    # Q-39: whole document in the prompt vs RAG (SQuAD 2.0, one article)
    python benchmarks/agentic_rag.py fullcontext --data DATA --work WORK --questions 20

DATA holds ``hotpot/distractor/validation-00000-of-00001.parquet`` (``hotpotqa/hotpot_qa``)
and ``squad2/squad_v2/validation-00000-of-00001.parquet`` (``rajpurkar/squad_v2``), from
``huggingface_hub.hf_hub_download(..., repo_type="dataset")``. An answer counts as correct
when it contains a reference answer (case, punctuation and articles ignored). Measured
numbers are in ``docs/agentic-rag-how-it-works.md``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import string
import time
from pathlib import Path

import numpy as np

NOT_FOUND_PREFIX = "I couldn't find"


def norm(text: str) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def contains(answer: str, golds) -> bool:
    a = norm(re.sub(r"\[\d+\]", " ", answer))
    for g in golds:
        g = norm(g)
        if g in ("yes", "no"):
            words = a.split()
            if words[:3].count(g) or (g in words and ("no" if g == "yes" else "yes") not in words):
                return True
        elif g and g in a:
            return True
    return False


def abstained(out: dict) -> bool:
    return bool(out.get("abstained")) or out.get("answer", "").startswith(NOT_FOUND_PREFIX)


def llm_overrides(spec: str) -> dict:
    """hf:MODEL[:protocol] or ollama:MODEL[:protocol] -> config overrides."""
    parts = spec.split(":")
    provider, protocol = parts[0], "auto"
    if parts[-1] in ("auto", "tools", "json"):
        protocol = parts[-1]
        parts = parts[:-1]
    model = ":".join(parts[1:]) or None
    return {"llm.provider": provider, "llm.model": model, "agent.protocol": protocol}


BASE = {"cache.memory": False, "cache.answers": False, "tracing.enabled": False}


# ---- data --------------------------------------------------------------------------------------
def hotpot(data: Path, n: int, seed: int = 0):
    import pandas as pd

    df = pd.read_parquet(data / "hotpot" / "distractor" / "validation-00000-of-00001.parquet")
    rows = df.sample(n=n, random_state=seed).to_dict("records")
    paras, questions = {}, []
    for r in rows:
        for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
            paras.setdefault(str(title), "".join(sents))
        questions.append({"question": r["question"], "answers": [r["answer"]], "type": r["type"],
                          "support": sorted(set(map(str, r["supporting_facts"]["title"])))})
    return paras, questions


def title_of_chunk(text: str) -> str:
    """A JSON Lines record is indexed as "title: ...\ntext: ..." lines (Q-4)."""
    return text.split("\n", 1)[0].removeprefix("title: ").strip()


def write_hotpot(paras: dict, work: Path) -> Path:
    docs = work / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    with open(docs / "paragraphs.jsonl", "w", encoding="utf-8") as fh:
        for title, text in paras.items():
            fh.write(json.dumps({"title": title, "text": f"{title}. {text}"}) + "\n")
    return docs


def squad(data: Path):
    import pandas as pd

    return pd.read_parquet(data / "squad2" / "squad_v2" / "validation-00000-of-00001.parquet")


def write_articles(df, titles, work: Path) -> Path:
    docs = work / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    for t in titles:
        ctx = list(dict.fromkeys(df[df.title == t].context))
        (docs / f"{t}.md").write_text(f"# {t.replace('_', ' ')}\n\n" + "\n\n".join(ctx) + "\n", encoding="utf-8")
    return docs


# ---- experiments ---------------------------------------------------------------------------------
def run_agent(args) -> list[dict]:
    from medley_waters import rag as mw_rag

    work = Path(args.work) / "agent"
    paras, qs = hotpot(Path(args.data), args.questions, args.seed)
    docs = write_hotpot(paras, work)
    rag = mw_rag.index([str(docs)], str(work / "index"), **{"chunking.strategy": "none",
                                                            "llm.provider": "extractive"})
    titles = {c.meta["item"]: title_of_chunk(c.text) for c in rag.index.chunks}
    results = []
    for spec in args.llm:
        r = mw_rag.Rag.load(work / "index", **{**BASE, **llm_overrides(spec), "agent.mode": "agent",
                                               "retrieval.top_k": 3, "agent.max_steps": 4})
        correct, support, searches, own, secs, tokens = [], [], [], [], [], []
        for q in qs:
            t0 = time.time()
            out = r.ask(q["question"], use_cache=False, remember=False)
            secs.append(time.time() - t0)
            correct.append(contains(out["answer"], q["answers"]))
            found = {titles.get(s.get("item")) for s in out["sources"]}
            support.append(len(found & set(q["support"])) / len(q["support"]))
            searches.append(len(out["steps"]) - 1)
            own.append(len(out["steps"]) > 1)
            tokens.append(out.get("tokens", 0))
            print(json.dumps({"llm": spec, "q": q["question"][:70], "correct": correct[-1],
                              "support": support[-1], "steps": [s.get("query") for s in out["steps"]],
                              "answer": out["answer"][:160]}), flush=True)
        res = {"experiment": "agent", "llm": spec, "questions": len(qs),
               "protocol": out.get("protocol"), "correct": round(float(np.mean(correct)), 3),
               "support_recall": round(float(np.mean(support)), 3),
               "searched_again": round(float(np.mean(own)), 3),
               "searches_per_question": round(float(np.mean(searches)), 2),
               "seconds_per_question": round(float(np.mean(secs)), 1),
               "output_tokens": round(float(np.mean(tokens)), 1)}
        print(json.dumps(res), flush=True)
        results.append(res)
        free_models()
    return results


def free_models() -> None:
    """Drop loaded local LLMs, so the next one fits in memory."""
    import gc

    from medley_waters.rag import llm as llm_mod

    llm_mod._HF.clear()
    gc.collect()


def run_decompose(args) -> list[dict]:
    from medley_waters import rag as mw_rag

    work = Path(args.work) / "decompose"
    paras, qs = hotpot(Path(args.data), args.questions, args.seed)
    docs = write_hotpot(paras, work)
    rag = mw_rag.index([str(docs)], str(work / "index"), **{"chunking.strategy": "none",
                                                            "llm.provider": "extractive"})
    title_of = {c.chunk_id: title_of_chunk(c.text) for c in rag.index.chunks}
    results = []
    for name, settings in (("whole question (default)", {}), ("split for reranking", {"retrieval.decompose": True})):
        r = mw_rag.Rag.load(work / "index", **{**BASE, **llm_overrides(args.llm[0]), **settings})
        both5, rec5, rec2, secs, split = [], [], [], [], []
        for q in qs:
            t0 = time.time()
            res = r.retriever.search(q["question"], 5)
            secs.append(time.time() - t0)
            got = [title_of[h.chunk_id] for h in res.hits]
            sup = set(q["support"])
            rec5.append(len(sup & set(got[:5])) / len(sup))
            rec2.append(len(sup & set(got[:2])) / len(sup))
            both5.append(sup <= set(got[:5]))
            split.append(len(r.retriever._parts.get(q["question"], [q["question"]])) > 1)
        out = {"experiment": "decompose", "setup": name, "llm": args.llm[0], "questions": len(qs),
               "both_supporting_in_top5": round(float(np.mean(both5)), 3),
               "support_recall@5": round(float(np.mean(rec5)), 3),
               "support_recall@2": round(float(np.mean(rec2)), 3),
               "questions_split": round(float(np.mean(split)), 3),
               "seconds_per_question": round(float(np.mean(secs)), 2)}
        for kind in ("bridge", "comparison"):
            idx = [i for i, q in enumerate(qs) if q["type"] == kind]
            out[f"both_in_top5_{kind}"] = round(float(np.mean([both5[i] for i in idx])), 3) if idx else None
        print(json.dumps(out), flush=True)
        results.append(out)
    return results


def run_abstain(args) -> list[dict]:
    from medley_waters import rag as mw_rag

    work = Path(args.work) / "abstain"
    df = squad(Path(args.data))
    titles = args.articles.split(",")
    docs = write_articles(df, titles, work)
    sub = df[df.title.isin(titles)]
    rng = random.Random(args.seed)
    ans = [r for r in sub.to_dict("records") if len(r["answers"]["text"])]
    una = [r for r in sub.to_dict("records") if not len(r["answers"]["text"])]
    qs = rng.sample(ans, args.questions) + rng.sample(una, args.questions)
    mw_rag.index([str(docs)], str(work / "index"), **{"chunking.chunk_size": 200, "chunking.chunk_overlap": 20,
                                                      "llm.provider": "extractive"})
    results = []
    for name, settings in (("no check (default)", {}), ("sufficient-context check", {"agent.abstain": True})):
        r = mw_rag.Rag.load(work / "index", **{**BASE, **llm_overrides(args.llm[0]), "agent.mode": args.mode,
                                               "retrieval.top_k": 3, **settings})
        rows = []
        for q in qs:
            t0 = time.time()
            out = r.ask(q["question"], use_cache=False, remember=False)
            golds = list(q["answers"]["text"])
            rows.append({"answerable": bool(golds), "abstained": abstained(out),
                         "correct": bool(golds) and not abstained(out) and contains(out["answer"], golds),
                         "seconds": time.time() - t0})
            print(json.dumps({"setup": name, "q": q["question"][:70], **rows[-1],
                              "answer": out["answer"][:120]}), flush=True)
        a = [x for x in rows if x["answerable"]]
        u = [x for x in rows if not x["answerable"]]
        answered = [x for x in a if not x["abstained"]]
        res = {"experiment": "abstain", "setup": name, "llm": args.llm[0], "mode": args.mode,
               "answerable": len(a), "unanswerable": len(u),
               "abstained_on_unanswerable": round(float(np.mean([x["abstained"] for x in u])), 3),
               "abstained_on_answerable": round(float(np.mean([x["abstained"] for x in a])), 3),
               "correct_on_answerable": round(float(np.mean([x["correct"] for x in a])), 3),
               "precision_of_answers": round(float(np.mean([x["correct"] for x in answered])), 3) if answered else None,
               "right_overall": round(float(np.mean([x["correct"] for x in a] + [x["abstained"] for x in u])), 3),
               "seconds_per_question": round(float(np.mean([x["seconds"] for x in rows])), 1)}
        print(json.dumps(res), flush=True)
        results.append(res)
    return results


def run_fullcontext(args) -> list[dict]:
    from medley_waters import rag as mw_rag

    work = Path(args.work) / "fullcontext"
    df = squad(Path(args.data))
    title = args.articles.split(",")[0]
    docs = write_articles(df, [title], work)
    sub = [r for r in df[df.title == title].to_dict("records") if len(r["answers"]["text"])]
    qs = random.Random(args.seed).sample(sub, args.questions)
    mw_rag.index([str(docs)], str(work / "index"), **{"chunking.chunk_size": 200, "chunking.chunk_overlap": 20,
                                                      "llm.provider": "extractive"})
    results = []
    for name, mode in (("RAG, fast (top 3 passages)", "fast"), ("whole article (mode full)", "full")):
        r = mw_rag.Rag.load(work / "index", **{**BASE, **llm_overrides(args.llm[0]), "retrieval.top_k": 3})
        correct, secs = [], []
        for q in qs:
            t0 = time.time()
            out = r.ask(q["question"], mode=mode, use_cache=False, remember=False)
            secs.append(time.time() - t0)
            correct.append(contains(out["answer"], list(q["answers"]["text"])))
            print(json.dumps({"setup": name, "q": q["question"][:70], "correct": correct[-1],
                              "answer": out["answer"][:120]}), flush=True)
        res = {"experiment": "fullcontext", "setup": name, "llm": args.llm[0], "article": title,
               "article_tokens": r.corpus_tokens(), "questions": len(qs),
               "correct": round(float(np.mean(correct)), 3),
               "seconds_per_question": round(float(np.mean(secs)), 1)}
        print(json.dumps(res), flush=True)
        results.append(res)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=("agent", "decompose", "abstain", "fullcontext"))
    p.add_argument("--data", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--questions", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--llm", action="append", help="hf:MODEL[:auto|tools|json] (repeatable for agent)")
    p.add_argument("--mode", default="fast", help="abstain: answering mode (fast or auto)")
    p.add_argument("--articles", default="Normans,Amazon_rainforest",
                   help="SQuAD 2.0 article titles (abstain: all; fullcontext: the first)")
    p.add_argument("--out", help="append the results to this JSON file")
    args = p.parse_args()
    args.llm = args.llm or ["hf:Qwen/Qwen3.5-2B:auto"]
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    fn = {"agent": run_agent, "decompose": run_decompose, "abstain": run_abstain,
          "fullcontext": run_fullcontext}[args.experiment]
    results = fn(args)
    if args.out:
        out = Path(args.out)
        old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
        out.write_text(json.dumps(old + results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
