# How the RAG techniques work

This page explains, one technique at a time, what `mw rag` does, why, what it costs,
and how to see it working on your own documents. The rules each one follows are in
[SPEC.md](../SPEC.md) section Q (the rule number is given with each heading).

The order matters: **tracing** and **evaluation** come first because they are how you
see and measure the other four. To find the best passage size, search model and reranker for your documents in one go, see
[mw rag study](rag-study-how-it-works.md).

- [1. Tracing: watch every step](#1-tracing-watch-every-step-q-18)
- [2. Evaluation: measure, then compare](#2-evaluation-measure-then-compare-q-15-q-19-q-20)
- [3. Contextual retrieval](#3-contextual-retrieval-q-21)
- [4. Corrective RAG and self-checking](#4-corrective-rag-and-self-checking-q-22)
- [5. Sentence-level citations](#5-sentence-level-citations-q-23)
- [6. LLM reranking](#6-llm-reranking-q-24)
- [7. Late interaction: ColBERT and ColPali](#7-late-interaction-colbert-and-colpali-q-25-q-34)
- The agentic upgrades (Qwen3.5 local LLM, native tool calls, exact-text search, question
  splitting, "do you need RAG?", sufficient context) have their own page:
  [agentic-rag-how-it-works.md](agentic-rag-how-it-works.md)
- [Measured on a small corpus](#measured-on-a-small-corpus)
- [A learning path](#a-learning-path)

The pipeline these plug into, for reference:

```
question -> (rewrite follow-up) -> cache? -> search -> [grade] -> answer -> [check citations] -> [repair]
                                              |
                       BM25 list + dense list -> fusion (RRF) -> rerank (cross-encoder | LLM)
indexing: parse -> chunk -> [contextualize] -> embed + BM25
```

Brackets are the optional steps added here.

---

## 1. Tracing: watch every step (Q-18)

**Idea.** A RAG answer is the end of a chain: the query is rewritten, two retrievers
return lists, the lists are fused, a reranker reorders them, an LLM writes, a checker
reads. When an answer is wrong, the question is *which link broke*. A trace records
every link with its inputs, outputs and time.

**What you get.** Every `mw rag ask` writes a trace (on by default; `--no-trace` to
skip). The last line of the answer names it:

```
mode: fast | llm: hf:Qwen/Qwen2.5-1.5B-Instruct | 9.3s | trace: mw rag trace 20261207-101501-a3f9c2
```

```bash
mw rag trace              # the last answer, as a tree
mw rag trace --full       # plus every prompt, reply and score list
mw rag trace --list       # recent traces
mw rag trace ID --json    # the raw JSON
```

An example (shortened):

```
Trace 20261207-101501-a3f9c2  9.31s  How long do refunds take?
|- cache-lookup [span] 1ms  hit=false
|- search [retriever] 412ms  query=How long do refunds take?  confidence=0.91  found=10
|  |- dense [retriever] 38ms  model=BAAI/bge-small-en-v1.5
|  |    dense: [["returns.md#0:0", 0.83], ...]
|  |- bm25 [retriever] 1ms
|  |- fuse [span] 0ms  method=rrf
|  `- rerank [retriever] 371ms  reranker=cross-encoder/ettin-reranker-17m-v1  scored=30  confidence=0.91
`- llm:answer [generation] 8890ms  provider=hf  model=Qwen/...  input_tokens=812  output_tokens=31
```

Things to look for: did the right chunk appear in the BM25 list but not the dense one
(or the reverse)? Did the reranker move it up or down? How many tokens did the prompt
take, and where did the seconds go?

**Exporting.** Traces are plain JSON in `<index>/traces`. To view them in a tracing UI,
install the extra (`pip install -e ".[tracing]"`) and set `--trace-export otel` (any
OpenTelemetry collector, configured with the usual `OTEL_EXPORTER_OTLP_ENDPOINT`) or
`--trace-export langfuse` (with `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
`LANGFUSE_HOST`). LLM calls carry the OpenTelemetry GenAI attributes, so they show up
as generations with token counts. `mw rag trace ID --export langfuse` sends one saved
trace.

---

## 2. Evaluation: measure, then compare (Q-15, Q-19, Q-20)

**Idea.** You cannot improve what you do not measure, and RAG has two things to measure:
did search find the right passages, and is the answer good? Labelled test sets are rare,
so `mw rag eval` writes its own: it picks chunks spread across your documents and has
the LLM write, for each, a question and its reference answer.

**Retrieval metrics** (no LLM needed): for each question we know which chunk it came
from, so we check where that chunk ranks: `recall@1`, `recall@k` (in the top k given to
the LLM), `MRR` (mean of 1/rank) and document recall.

**Answer metrics** (RAGAS-style, judged by an LLM). Each question goes through the real
pipeline with your settings, then:

| metric | question it answers | how |
|---|---|---|
| context precision | were the passages relevant, best first? | judge labels each passage; average precision |
| context recall | could the right answer be written from them? | share of the reference answer's sentences the passages support |
| faithfulness | is the answer grounded in the passages? | share of the answer's sentences the passages support |
| answer relevance | does it answer *this* question? | judge writes 3 questions for the answer; cosine similarity to the real one |
| correctness | is it right? | LLM-as-judge, 1-5 against the reference answer |

Precision and recall diagnose **search**; faithfulness and relevance diagnose the
**generator**; correctness is the end-to-end score. A low faithfulness with high context
recall means the LLM had what it needed and still made things up. Each run also reports
the cost per answer (seconds, LLM calls, tokens), because most techniques here trade cost
for quality.

**Comparing.** Name runs and compare them:

```bash
mw rag eval --name base
mw rag eval --name corrective --corrective
mw rag compare base corrective
```

Real output, from the measurements below (15 questions, local 1.5B model):

```
A = ans_fast   B = ans_corrective   (15 questions in common)

metric                             A             B     B - A
context_precision              0.967         1.000    +0.033
faithfulness                   0.857         0.786    -0.071
correctness                    1.000         0.900    -0.100
answered                       1.000         0.933    -0.067

answer_seconds_mean                10.80         22.59    +11.79
answer_llm_calls_mean               1.00          3.60     +2.60

per question:  A better / B better / same
  correctness            2 /   0 /  13

settings that differ:
  agent.corrective: False -> True
```

Any query-time setting can be tried with `--set SECTION.KEY=VALUE` (e.g.
`--set retrieval.reranker=llm`). For settings that need a new index (chunking,
embedder, contextual retrieval), build a second index and give it the first one's
questions: `mw rag eval --index idx2 --question-file mw-rag-index/eval_questions.jsonl`.

**Caveats worth knowing.** Generated questions tend to reuse the passage's words, which
flatters keyword search. A judge model is itself an LLM with biases; a small local
judge is noisy, so look at per-question wins, not only averages, and at the `details`
in the run's JSON.

---

## 3. Contextual retrieval (Q-21)

**Problem.** Chunking cuts a document into pieces, and a piece often loses what it is
about. "The city has a humid subtropical climate" does not say which city. A question
that names the city cannot match it by keyword, and its embedding is vague.

**Technique** (Anthropic, *Introducing Contextual Retrieval*, 2024). At indexing time an
LLM reads the whole document and one chunk and writes a short context that situates the
chunk ("This chunk is from the Jacksonville, Florida article, on its climate."). The
context is put in front of the chunk for BM25, the embedder and the reranker. The
answering LLM still reads the bare chunk. Anthropic reported that contextual embeddings
plus contextual BM25 cut retrieval failures (top-20) by 49%, and 67% with reranking.

```bash
mw rag index ./docs --contextual                      # uses your answering LLM
mw rag index ./docs --contextual-llm anthropic         # or another one for this job
```

**Cost.** One LLM call per chunk, at indexing time only. The document is the long part of
each prompt; with Claude it is sent as a cached prefix, so after the first chunk of a
document it is read at a tenth of the price. Contexts are cached in `contexts.json`, so
re-indexing only writes them for new or changed chunks. On a CPU with the built-in
1.5B model expect tens of seconds per chunk, so it suits small corpora or an API model.
CSV rows are skipped: `column: value` rows already say what they are.

**See it.** `mw rag search "..." --json` shows each hit's `context`; `mw rag info`
counts contextualized chunks. Compare with and without it on the same questions (two
indexes, `--question-file`).

---

## 4. Corrective RAG and self-checking (Q-22)

**Problem.** The fast path trusts the search: whatever the top 5 passages are, the LLM
answers from them. If they are off-topic the LLM either refuses or, worse, stitches an
answer from irrelevant text. And nothing checks the answer afterwards.

**Technique.** Two published ideas combined:

- *Corrective RAG* (CRAG, Yan et al. 2024): grade the retrieved passages before
  answering. Here the LLM labels each passage relevant or not; irrelevant ones are
  dropped. If none is relevant, the LLM writes a new query (other words, a narrower
  sub-question) and searches again; if that also fails, auto mode hands over to the
  search agent and fast mode says it found nothing instead of guessing.
- *Self-RAG* (Asai et al. 2023) style self-critique: after answering, check each
  sentence against its sources (section 5). If some are unsupported, the LLM rewrites
  the answer keeping only what the sources say. A rewrite that is worse than the
  original is thrown away.

```bash
mw rag ask "..." --corrective
mw rag trace          # see grade-passages, re-query and repair-answer steps
```

**Cost.** One grading call per search, one checking call per answer, plus one call per
re-search or repair. Typically two to four times the LLM calls of the fast path. With
corrective on, the grader decides relevance, so the reranker's confidence threshold is
not used for escalation.

---

## 5. Sentence-level citations (Q-23)

**Problem.** "Cites [2]" does not mean source 2 says it. LLMs attach plausible citation
numbers to claims they partly invented.

**Technique.** Split the answer into sentences, keep each sentence's `[n]` citations, and
check each claim against exactly the sources it cites:

- `--verifier llm` (default): the LLM gets the sources and the numbered sentences and
  says supported / not supported for each, in one call.
- `--verifier nli`: a small local *natural-language-inference* model
  (`cross-encoder/nli-deberta-v3-xsmall`, 70 MB) scores whether the passage *entails*
  the sentence. No LLM call and fast on a CPU; stricter about paraphrase.

Each sentence gets a status: `supported`, `unsupported` (also when it cites a source
that was never shown), or `uncited` (and whether any source would support it).

```bash
mw rag ask "..." --verify
...
Citation check (llm): 2 of 3 sentences supported by their sources (67%)
  [unsupported] Refunds are paid in cash.  (its sources do not support it)
```

`--verify` only flags; `--corrective` also repairs. The full list is in
`result["claims"]` (`--json`).

---

## 6. LLM reranking (Q-24)

**Idea.** The default reranker is a cross-encoder: a small model trained to score
(question, passage) pairs. An LLM can do the same job with more world knowledge and
instructions, at a much higher cost. Two ways:

- **Listwise** (`--reranker llm`, as in RankGPT, Sun et al. 2023): show the LLM a window
  of 10 passages and ask for them in order of relevance ("[3] > [1] > [7] ..."). Slide
  the window from the bottom of the list to the top by half a window, so good passages
  bubble up. About 3 calls for 20 candidates. Its scores are positions, not
  probabilities, so it gives no confidence and auto mode relies on the LLM's own
  "not enough" signal to escalate.
- **Pointwise** (`--reranker llm:pointwise`): one call per passage, "rate 0-10". Simple,
  calibrated (so auto mode can use it), but 20 calls per search.

Only the best `llm_rerank_candidates` (20) fused passages are reranked, each cut to
`llm_rerank_chars` (1,000). Compare it with the cross-encoder:

```bash
mw rag eval --name xenc --metrics retrieval
mw rag eval --name llm-rerank --metrics retrieval --reranker llm
mw rag compare xenc llm-rerank
```

---

## 7. Late interaction: ColBERT and ColPali (Q-25..Q-34)

Two more retrievers, each with its own page because each is a technique to study:

- [ColBERT](colbert-how-it-works.md) (`mw rag index --colbert`): one vector per token,
  matched token by token (MaxSim); a third retriever in the fusion, or a reranker.
- [ColPali](colpali-how-it-works.md) (`mw rag index --visual`): the same over page images,
  so tables, charts and scans are searchable; a vision model reads the pages it finds.

Both pages end with numbers measured on public benchmarks with human relevance labels
(BEIR SciFact and ViDoRe v3), produced by `benchmarks/late_interaction.py`.

---

## Measured on a small corpus

Setup (2026-12-07): 8 Wikipedia articles about places (Warsaw, Newcastle upon Tyne,
Fresno, Jacksonville, Southern California, Victoria (Australia), Kenya, the Amazon
rainforest), 14 paragraphs each, from the SQuAD v1.1 validation set; 100-token chunks
(193 chunks); **112 human-written SQuAD questions**, one per paragraph, each mapped to
the chunk that holds its answer. Defaults otherwise (bge-small embedder, BM25, RRF,
bge-reranker-base). LLM: Qwen2.5-1.5B-Instruct on a 4-core CPU (about 3 tokens/s), also
the judge; contexts by Qwen2.5-0.5B-Instruct. This is a small, easy corpus and a very
small model: read the numbers as a worked example of *how to measure*, not as verdicts
on the techniques. (Since version 0.26 the usual reranker is `ettin-reranker-17m`, and passages have
250 tokens: with the 500 that mw used in practice, bge-reranker-base did harm.
[What we found](rag-study-how-it-works.md#5-what-we-found-in-mw-itself).)

**Retrieval** (`recall@5` = the right chunk is among the 5 given to the LLM):

| setup | recall@1 | recall@5 | MRR |
|---|---|---|---|
| BM25 only | 0.768 | 0.938 | 0.833 |
| dense only | 0.714 | 0.955 | 0.815 |
| hybrid (RRF), no reranker | 0.786 | 0.955 | 0.861 |
| hybrid + cross-encoder reranker (default) | **0.884** | **0.973** | **0.923** |

Hybrid beats either retriever alone, and the reranker adds 10 points at rank 1.

**Contextual retrieval** (same questions, second index, 193 contexts written in 25
minutes, 364k input and 9k output tokens):

| setup | without contexts: recall@1 / @5 | with contexts: recall@1 / @5 |
|---|---|---|
| dense only | 0.714 / 0.955 | 0.670 / 0.893 |
| BM25 only | 0.768 / 0.938 | 0.741 / 0.911 |
| hybrid, no reranker | 0.786 / 0.955 | 0.741 / 0.929 |
| hybrid, recall@20 | 0.982 at 20 | 0.991 at 20 |
| hybrid + reranker (default) | 0.884 / 0.973 | **0.893 / 0.982** |

Mixed. With the reranker it helped a little (one more question in the top 5); without it,
it hurt. Why: here the question almost always names the place, and the right *document*
was already found 99% of the time (document recall@5 0.991). The hard part is picking
the right chunk *within* a document, and the 0.5B model's contexts mostly repeat the
document's headline facts ("The Amazon rainforest spans 7,000,000 square kilometers..."),
which makes chunks of the same document look more alike. Contextual retrieval pays off
when chunks lose *which document* they belong to (many similar reports, contracts,
quarterly filings) and with a stronger context writer. `mw rag compare` shows it per
question: 20 questions better without, 13 better with, 79 the same (dense only).

**LLM reranking** (20 questions, Qwen 1.5B, listwise over 20 candidates):

| reranker | recall@1 | recall@5 | MRR | seconds per question |
|---|---|---|---|---|
| cross-encoder bge-reranker-base | **0.95** | **1.00** | **0.963** | 3 |
| LLM listwise, Qwen2.5-1.5B | 0.55 | 0.90 | 0.713 | 52 |

A 1.5B model is a poor ranker: it put the right passage first only 11 times in 20.
Listwise ranking needs a strong model (RankGPT used GPT-3.5/4); try it with Ollama 7-8B
or an API model before drawing conclusions.

**Answers** (15 questions, fast mode, judged by the same 1.5B model):

| setup | faithfulness | correctness | answered | answer relevance | s / answer | LLM calls / answer |
|---|---|---|---|---|---|---|
| fast | **0.857** | **1.000** | **1.000** | **0.797** | 10.8 | 1.0 |
| fast + `--corrective` | 0.786 | 0.900 | 0.933 | 0.689 | 22.6 | 3.6 |

With a 1.5B model as grader, corrective RAG made things slightly worse at twice the time:
the grader once threw away the passage that held the answer (so the answer became "I
couldn't find this"), and once kept a passage about Newcastle for a question about a
Warsaw castle. The self-checks are only as good as the model doing the checking.

**Citation check with the NLI model** (`--verify --verifier nli`, no extra LLM call, under
a second per answer): of 15 checked sentences, 6 were supported by their cited source, 6
had no citation (the 1.5B model often forgets them; all 6 were supported by some
source), and 3 were flagged unsupported. One flag was a real hallucination the LLM judge
missed: "The Saxon Garden in Polish is known as the Szańskiej Hala" (the source says
*Ogród Saski*); the judge still scored that answer correct. A small specialised checker
can beat a small general judge.

**What to take from this.** (1) Measure on your own documents: the same technique helped
in one setup and hurt in another. (2) Retrieval quality was already high here, so the
answer side (model size) is the bottleneck. (3) Every LLM-powered technique here
(contexts, grading, repair, LLM reranking, LLM judging) scales with the model; re-run
these comparisons with Ollama 7-8B or Claude and watch which numbers move.

Reproduce: index the articles, write the question file, then for example
`mw rag eval --name base --metrics retrieval --question-file questions.jsonl` and
`mw rag compare base other`.

---

## A learning path

1. Index a folder you know well and ask five questions. Read `mw rag trace --full` for
   each: which retriever found the right passage, and what did the prompt look like?
2. `mw rag eval --name base`, then open `mw-rag-index/evals/base.json` and read the
   worst questions in `details`.
3. Change one thing at a time (`--reranker none`, `--top-k 3`, `--set
   retrieval.fusion=weighted`) and `mw rag compare` each run with `base`.
4. Build a second index with `--contextual` and evaluate it on the same questions.
5. Try `--corrective` and `--verify` on questions your documents cannot answer, and
   watch the trace for the grading and repair steps.
6. Swap the local model for a bigger one (Ollama 7-8B or an API model) and see which
   metrics move: usually faithfulness and correctness, not retrieval.
