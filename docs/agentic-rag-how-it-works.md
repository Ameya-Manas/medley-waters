# How the agentic RAG upgrades work (SPEC Q-35 .. Q-41)

In December 2026 we checked `mw rag` against 2025-26 research and independent re-tests
(the full notes, with sources, are at the end). The search side already matched strong
systems: hybrid BM25 + vectors, a cross-encoder reranker, contextual retrieval,
ColBERT and ColPali, NLI citation checks. The agent side was held back by its small
local LLM. This page explains the six changes that came out of that check, what each
costs, and what it measured on public data on a 4-core CPU with no GPU.

- [1. A better local LLM: Qwen3.5](#1-a-better-local-llm-qwen35-q-35)
- [2. Native tool calls](#2-native-tool-calls-q-36)
- [3. Exact-text search for the agent](#3-exact-text-search-for-the-agent-q-38)
- [4. Splitting a question, but only for reranking](#4-splitting-a-question-but-only-for-reranking-q-37)
- [5. Do you need RAG at all?](#5-do-you-need-rag-at-all-q-39)
- [6. Sufficient context: knowing when to say "not found"](#6-sufficient-context-knowing-when-to-say-not-found-q-40)
- [7. Newer small search models](#7-newer-small-search-models-q-41)
- [What we chose not to build, and why](#what-we-chose-not-to-build-and-why)
- [Reproduce the numbers](#reproduce-the-numbers)

The pipeline after these changes (brackets are opt-in):

```
question -> [fits in context? -> mode full: whole collection to the LLM]
         -> search -> [split question for reranking] -> answer -> [sufficient context?]
                                                          |             | no: agent searches more,
      agent: tools search(query) and find_text(text) <----+             |     then "not found: missing X"
```

---

## 1. A better local LLM: Qwen3.5 (Q-35)

**Why.** With no Ollama server and no API key, `mw rag` answers with a model that runs
inside Python. That was Qwen2.5-1.5B-Instruct, which often ignored the agent's
instructions. Qwen3.5 (Apache 2.0, March 2026) comes in 0.8B, 2B, 4B and 9B sizes; in an
[independent test of 13 local models](https://www.jdhodges.com/blog/local-llms-on-tool-calling-2026-pt1-local-lm/)
the 4B made 97.5% of tool calls correctly, the best score (Qwen3 8B 85%, Gemma 3 4B 55%).

**What changed.** The defaults are now `Qwen/Qwen3.5-2B` on a CPU, `Qwen/Qwen3.5-4B` on a
GPU and `qwen3.5:4b` on Ollama. Qwen3.5 can "think" (write a hidden reasoning block)
before answering; that is turned off, because on a CPU it multiplies the time per
answer and the answers here are grounded in passages anyway. Any reasoning block a
model prints anyway is removed. The old model is still one flag away:
`--llm hf:Qwen/Qwen2.5-1.5B-Instruct`.

**Cost.** Qwen3.5 mixes ordinary attention with a linear-attention layer (Gated
DeltaNet). On a GPU with `flash-linear-attention` and `causal-conv1d` installed it is fast;
on a CPU transformers uses a slower reference implementation. Measured here (4 cores,
2,400-token prompt): Qwen2.5-1.5B read the prompt in 23 s and wrote 12 tokens/s;
Qwen3.5-2B took 29 s and wrote 6 tokens/s; Qwen3.5-0.8B 15 s and 12 tokens/s. Per agent
question (below) that was 96 s against 79 s.

**Measured** (HotpotQA, 12 multi-hop questions, agent mode, top 3 passages per search,
at most 4 searches):

| local LLM | protocol | correct | supporting paragraphs found | searched again | searches / question | s / question |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B (old default) | JSON replies | 4 / 12 (33%) | 92% | 83% | 3.0 | 79 |
| **Qwen3.5-2B (new default)** | native tools | **9 / 12 (75%)** | 83% | 33% | 1.2 | 96 |

The old model searched a lot (often the same words again) and then failed to use what
it found: it had both supporting paragraphs for 10 of the 12 questions and still got 8
wrong, usually by saying the sources did not contain the answer. Qwen3.5-2B stopped
searching when the first results were enough and read them correctly. Twelve questions
is a small sample (a 95% interval on 9/12 is roughly 47-91%), but the gap is large and
consistent with the tool-calling benchmark above.

## 2. Native tool calls (Q-36)

**Idea.** The agent used to ask the model to reply with a JSON object such as
`{"action": "search", "query": "..."}` and parsed it out of the text. Current models are
trained to call *tools*: the request lists functions with a JSON schema, and the reply
carries structured calls. That is what they are best at, and every provider has its own
format.

**What happens.** `LLM.generate(..., tools=[...])` offers the tools in each provider's
format and returns `Generation.tool_calls`:

| provider | tools sent as | calls come back as | results go back as |
|---|---|---|---|
| Claude | `tools` (`input_schema`) | `tool_use` blocks | `tool_result` blocks, all of one turn in one user message |
| OpenAI (and compatible servers) | `tools` (`type: function`) | `message.tool_calls` | `role: tool` messages |
| Ollama | `tools` | `message.tool_calls` | `role: tool` with `tool_name` |
| local transformers model | the chat template's `tools` | `<tool_call>` text (JSON for Qwen2.5/Qwen3, `<function=...><parameter=...>` for Qwen3.5), parsed back | `role: tool`, rendered by the template |

The agent's tools are `search(query)` and `find_text(text)`. A reply without tool calls
is the answer. When the search budget is used up, the model is called once more with
`tool_choice: none` and told to answer. A model without tool support (or an agent loop
that shows page images) uses the JSON protocol as before; `--protocol json|tools` picks
one by hand. `mw rag ask` prints `N searches (tools)` and the trace shows each call.

## 3. Exact-text search for the agent (Q-38)

**Idea.** Coding agents search code with `grep`, and a 2026 study,
["Is Grep All You Need?"](https://arxiv.org/abs/2605.15184), found that an agent with a
literal text search beat one with vector search in every harness and model it tried on
long-memory questions, though the margin depended heavily on the agent's setup. BM25
already finds exact words, but it ranks them among many partial matches; an error
code, a part number or a person's full name is better looked up literally.

**What happens.** `find_text("E1042")` returns the chunks that contain the text,
ignoring case and extra spaces, the ones with the most occurrences first, skipping
passages the agent has already seen. The agent gets it as a second tool (on by default;
`--no-exact-search` removes it). You can call it yourself:

```bash
mw rag search "E1042" --exact
```

**Cost.** One pass over the chunk texts (no model), well under a second for tens of
thousands of chunks.

## 4. Splitting a question, but only for reranking (Q-37)

**Idea.** "Which warehouse opens at 9 AM and handles returns?" has two conditions. The
obvious move is to split it into sub-questions and search each, but a
[2026 study](https://arxiv.org/abs/2606.08577) found that splitting *before* the first
search made results worse for every retriever it tried (nDCG@10 down 1.6 to 4.3 points):
each sub-question matches many passages that satisfy only that part. Splitting *at the
reranking stage* helped instead: the whole question gathers candidates, and the
reranker scores each candidate against each part (73.9 -> 79.8 with an 8B reranker;
64.1 -> 71.7 with a 0.6B one).

**What happens.** With `--decompose`, the LLM writes 2-3 sub-questions (or keeps the
question when it asks one thing). Search still uses the whole question. The cross-encoder
scores every candidate against every sub-question and a candidate's score is the mean,
so a passage that satisfies all parts beats one that matches only the most prominent
words. The split is cached per query, so the agent's repeated searches do not repeat
the LLM call.

**Cost.** One short LLM call per new question, and the reranker runs once per part
(2-3x its time).

**Measured** (HotpotQA, 60 questions, 600 paragraphs, hybrid search + bge-reranker-base,
Qwen3.5-2B writing the parts; "both" = both supporting paragraphs in the top 5):

| setup | both in top 5 | bridge questions | comparison questions | support recall@2 | questions split | s / question |
|---|---|---|---|---|---|---|
| whole question (default) | **88.3%** | 86.7% | 93.3% | 85.0% | 0% | 7.1 |
| split for reranking | 86.7% | 84.4% | 93.3% | 82.5% | 12% | 13.6 |

No gain here, so it stays opt-in. Two reasons: the 2B model split only 7 of the 60
questions (HotpotQA questions are multi-*hop*, "the director of the film that...", more
than multi-*condition*, which is where the study saw its gains), and the default search
already found both paragraphs for 88% of them. Try it with a stronger LLM on questions
that list several conditions ("a red jacket, waterproof, under $100"); measure with
`mw rag eval --decompose` before keeping it.

## 5. Do you need RAG at all? (Q-39)

**Idea.** RAG exists because a collection does not fit in a model's context. When it
does, giving the model everything avoids retrieval misses. Studies disagree on which is
better ([LaRA](https://arxiv.org/abs/2502.09977): it depends on model size, context
length and task), and a [2026 routing study](https://arxiv.org/abs/2605.10235) found
that deciding *up front* which to use beat trying RAG first and falling back (accuracy
0.56 -> 0.74). The cheapest up-front signal is size.

**What happens.** `mw rag info` now says how many LLM tokens the whole collection is
(estimated as index tokens x 1.3) and whether it fits the answering model's limit:

```
  whole collection: about 41,200 LLM tokens; fits the anthropic limit of 150,000: try mw rag ask --mode full, ...
```

`--mode full` skips search and gives the LLM every chunk as numbered sources; with Claude
the sources are a cached prompt prefix, so follow-up questions read them at a tenth of
the price. `--long-context auto` makes auto mode do this whenever the collection fits.
It is off by default: every question pays for the whole collection, and the limits are
a judgement call (150,000 tokens for Claude, 100,000 for OpenAI, 8,000 for Ollama or a
local model on a GPU, never for a local model on a CPU, which reads about 100 tokens a
second). Compare both on your own data with `mw rag eval --mode full`.

**Measured** (SQuAD 2.0, the Amazon rainforest article, about 3,400 LLM tokens, 15
questions, Qwen3.5-2B on a CPU):

| setup | correct | s / question |
|---|---|---|
| RAG, fast (top 3 passages of 200 tokens) | 14 / 15 | 18 |
| whole article (mode full) | 14 / 15 | 44 |

Same accuracy at 2.5 times the time: on one short article the reranker already finds
the right passage, and a CPU model pays for every extra token it reads. That is why
local models on a CPU never switch to full mode by themselves. The case for full mode is
a strong long-context model (Claude, GPT) on a collection small enough to fit, where
questions need facts spread over many passages; measure it there before turning it on.

## 6. Sufficient context: knowing when to say "not found" (Q-40)

**Idea.** Google's ["sufficient context"](https://research.google/blog/deeper-insights-into-retrieval-augmented-generation-the-role-of-sufficient-context/)
study found that giving a model passages that *almost* answer a question makes it
hallucinate more than giving it nothing (66% wrong answers with insufficient context
against 10% with none, for one open model), and that an LLM can judge whether context
is sufficient about 93% of the time. Abstaining when the judge says no raised accuracy on
the questions that were answered by up to 10 points.

**What happens.** With `--abstain`, after a fast answer the LLM is asked whether the
sources contain enough to answer the question. If not, auto mode lets the agent search
more; if the agent's sources are still not enough, the reply becomes "I couldn't find
this in the documents. Missing: ..." and the result keeps the `draft_answer`. The
agent's own "I have enough, stop" decision is *not* trusted for this: a
[2025 study](https://arxiv.org/abs/2510.14337) found an LLM deciding when to stop searching
did no better than a fixed number of searches.

**Cost.** One extra LLM call per answer (two when the agent runs), and some questions
that were answered before now get "not found".

**Measured** (SQuAD 2.0, Normans and Amazon rainforest articles, 15 answerable and 15
unanswerable questions; the unanswerable ones were written to look answerable;
Qwen3.5-2B, fast mode):

| setup | said "not found" on unanswerable | said "not found" on answerable | right on answerable | right overall | answers given that were right | s / question |
|---|---|---|---|---|---|---|
| no check (default) | 0 / 15 | 0 / 15 | 10 / 15 | 10 / 30 | 10 / 30 (33%) | 23 |
| sufficient-context check | **12 / 15** | 9 / 15 | 4 / 15 | **16 / 30** | 4 / 9 (44%) | 35 |

Without the check the 2B model answered *every* unanswerable question, confidently and
wrongly. With it, it caught 12 of 15, but as a judge it was far too strict and refused 9
answerable questions as well (the passage held the answer in different words). Overall
right answers went from 10 to 16 of 30; for a user who wants to trust every answer that
is a gain, for one who wants answers it is a loss. So it stays opt-in, and works best
with a stronger judge: the Google study's judge was a large model (93% agreement with
people). With Ollama 7-8B or an API model, measure it on your data with
`mw rag eval --abstain`.

## 7. Newer small search models (Q-41)

`--reranker Qwen/Qwen3-Reranker-0.6B` and `--embedder Qwen/Qwen3-Embedding-0.6B` now work
(the reranker scores P("yes") from the model's answer to "does this passage meet the
query?", as its model card describes; the embedder gets its query instruction). Measured
on BEIR SciFact against the defaults (`benchmarks/rag_models.py`, first 50 test queries):

| setup | nDCG@10 | recall@1 | recall@10 | MRR@10 | s / query (CPU) |
|---|---|---|---|---|---|
| dense bge-small | 0.782 | 0.659 | 0.906 | 0.751 | 0.04 |
| hybrid BM25 + bge-small, no reranker | 0.847 | 0.749 | 0.921 | 0.834 | 0.02 |
| hybrid + bge-reranker-base (default until 0.25) | 0.796 | 0.665 | 0.894 | 0.770 | 8.2 |
| hybrid + Qwen3-Reranker-0.6B | not finished | | | | over 70 |

Two findings. First, Qwen3-Reranker-0.6B is impractical on a CPU: it reads every
candidate as a 0.6B-parameter language model, and 50 queries had not finished after an
hour (over 70 s per query, against 8 s for bge-reranker-base). It needs a GPU; the
[independent comparison](https://arxiv.org/abs/2610.32318) that put it at 56.1 average
nDCG@10 over ten collections is the number to check there. Second, on these 50 SciFact
queries the default cross-encoder *lowered* nDCG@10 (0.847 -> 0.796); on the full 300
queries in the ColBERT work it was also below the ColBERT reranker (0.717 vs 0.739).
SciFact is scientific claims, far from the web questions bge-reranker was trained on, so
this is one data set, not a verdict; but it is a reason to run `mw rag eval
--reranker none` on your own documents.

Qwen3-Embedding-0.6B was not measured on this CPU: indexing the 5,183 abstracts was on
course for about 75 minutes (bge-small: about 4). On a GPU it is a reasonable
`--embedder` to try (it beat bge for new-item text in the recommendation work, see
`docs/recommend-advanced-how-it-works.md`).

Since version 0.26 the default reranker is
[ettin-reranker-17m](rag-study-how-it-works.md#5-what-we-found-in-mw-itself): smaller, better on our tests and
about 25 times as fast on a CPU.

## What we chose not to build, and why

| idea | evidence |
|---|---|
| Multi-query (several rewrites, fused) | a [298-question test](https://towardsdatascience.com/does-agentic-rag-actually-retrieve-better-evidence-i-tested-it-on-298-questions/) found recall@5 93.6% vs 95.6% for plain search; an [industry deployment](https://arxiv.org/abs/2603.02153) found the recall gain vanished after reranking (Hit@10 down 3-6 points, +0.9 s) |
| RL-trained search agents (Search-R1) | big gains, but [only against a weak prompting baseline](https://openreview.net/notes/edits/attachment?id=FFBVkwz8ru&name=pdf) (3B: 0.055 -> 0.289); at 0.8B the gain was [within reproduction error](https://arxiv.org/abs/2609.28765); needs GPU training |
| Late chunking | [+2.8 to +6.4% on average, but -4% to -53%](https://arxiv.org/abs/2602.16974) when searching inside one long document; needs a long-context embedder. Contextual retrieval (Q-21) covers the same need |
| A trained stopping model (Stop-RAG) | [+1.4 to +3.3 EM](https://arxiv.org/abs/2510.14337), but needs training trajectories for each pipeline |
| Reasoning query rewrites (BRIGHT) | [+11.7 nDCG for BM25](https://arxiv.org/abs/2504.20595) on reasoning-heavy questions with GPT-4 rewrites; close to HyDE, which was dropped; a possible opt-in later |
| HyDE, Graph-RAG | dropped on 2026-12-07; nothing new changed that |

The same 298-question test found an always-on agent no better than one search on
simple lookups (+1.2 points, not significant), which is why auto mode keeps starting
with one search and calls the agent only when that looks weak.

## Reproduce the numbers

```bash
pip install -e ".[rag]"
python -c "from huggingface_hub import hf_hub_download as d; \
  d('hotpotqa/hotpot_qa', 'distractor/validation-00000-of-00001.parquet', repo_type='dataset', local_dir='data/hotpot'); \
  d('rajpurkar/squad_v2', 'squad_v2/validation-00000-of-00001.parquet', repo_type='dataset', local_dir='data/squad2')"
python benchmarks/agentic_rag.py agent --data data --work work --questions 12 \
    --llm hf:Qwen/Qwen2.5-1.5B-Instruct:json --llm hf:Qwen/Qwen3.5-2B:auto
python benchmarks/agentic_rag.py decompose --data data --work work --questions 60
python benchmarks/agentic_rag.py abstain --data data --work work --questions 15
python benchmarks/agentic_rag.py fullcontext --articles Amazon_rainforest --data data --work work --questions 15
python benchmarks/rag_models.py --data data/scifact --work work/scifact --queries 50
```

With a GPU, or `--llm ollama:qwen3.5:4b` / `--llm anthropic`, the same scripts measure a
stronger model; the CPU numbers above are a floor.
