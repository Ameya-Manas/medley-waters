# How ColBERT (late interaction) works

This page explains what `mw rag index --colbert` adds, why it can find passages that
one-vector search misses, what it costs, and how to watch it work on your own
documents. The rules are in [SPEC.md](../SPEC.md) Q-25 to Q-29 and Q-34; the code is
[`rag/late_interaction.py`](../src/medley_waters/rag/late_interaction.py), written to be
read.

- [1. Three ways to compare a question with a passage](#1-three-ways-to-compare-a-question-with-a-passage)
- [2. MaxSim, step by step](#2-maxsim-step-by-step)
- [3. The details that matter](#3-the-details-that-matter)
- [4. Searching millions of token vectors (PLAID)](#4-searching-millions-of-token-vectors-plaid)
- [5. Using it](#5-using-it) (in short: `mw rag index --colbert`, then `--reranker colbert`)
- [6. Measured](#6-measured)
- [7. Things to try](#7-things-to-try)

---

## 1. Three ways to compare a question with a passage

| | when the model runs | what is stored | how it compares | speed | quality |
|---|---|---|---|---|---|
| **bi-encoder** (dense, `bge-small`) | once per chunk at indexing, once per query | 1 vector per chunk | one dot product | fastest | good |
| **cross-encoder** (reranker, `ettin-reranker-17m`) | for every (question, chunk) pair at query time | nothing | the model reads both texts together | slow: only for ~30 candidates | best |
| **late interaction** (ColBERT) | once per chunk at indexing, once per query | 1 vector per **token** | MaxSim over token vectors | fast | between the two, often close to the cross-encoder |

A bi-encoder must squeeze a 300-word chunk into one vector *before it has seen the
question*. Everything the chunk says is averaged together; a detail the question asks
about can be drowned by the rest. A cross-encoder avoids that, because it reads the
question and the chunk at the same time and attends from every question word to every
chunk word, but that means running the whole model for each pair at query time.

ColBERT keeps the chunk "unsqueezed": every token keeps its own vector. The question is
compared with the chunk token by token, *after* both were encoded separately, which is
why it is called **late** interaction. The expensive part (running the model over the
chunk) still happens once, at indexing time.

## 2. MaxSim, step by step

Indexing, for each chunk:

1. Tokenise the chunk: `[CLS] [D] refunds are issued within 14 days ... [SEP]`. `[D]`
   is a marker token that tells the model "this is a document".
2. Run the model (a BERT- or ModernBERT-style encoder). Every token gets a contextual
   vector: "bank" in "river bank" and in "bank loan" come out different.
3. Project each vector down to 96 or 128 numbers with a small linear layer (that layer
   is the "ColBERT" part of the checkpoint), and normalise it to length 1.
4. Drop punctuation tokens (they carry little meaning and cost space).
5. Append the vectors to one big float16 matrix; remember where this chunk starts.

Asking:

1. Tokenise the question with a `[Q]` marker and **pad it with `[MASK]` tokens to 32**.
   The model was trained to turn those masks into extra, "expanded" query terms:
   words related to the question that it did not literally contain. This is
   ColBERT's built-in query expansion; the mask vectors are kept and scored like the
   others. (Some newer checkpoints, such as GTE-ModernColBERT, switch this off.)
2. Run the model once: 32 query vectors.
3. For every chunk: compute the similarity of every query vector with every chunk token
   vector, keep **the best chunk token for each query vector**, and add those 32 best
   scores up:

```
score(question, chunk) = sum over query tokens i of  max over chunk tokens j of  q_i · d_j
```

```python
# the whole idea in three lines (rag/late_interaction.py, maxsim)
sims = chunk_tokens @ query_tokens.T     # (chunk tokens) x (query tokens)
best = sims.max(axis=0)                  # best chunk token for each query token
score = best.sum()
```

Each query term has to find a partner *somewhere* in the chunk. A chunk that matches
every part of the question beats one that matches one part very strongly, which is
exactly where one-vector search goes wrong. And the score is explainable: for each
query token you can see which chunk token it matched.

The same index answers all chunks at once: `MultiVectorStore.score` multiplies the
query with all stored token vectors in blocks and takes the per-chunk maximum with
`np.maximum.reduceat`.

## 3. The details that matter

- **Two checkpoint formats.** Original Stanford checkpoints (`colbert-ir/colbertv2.0`,
  `answerdotai/answerai-colbert-small-v1`) keep the projection as `linear.weight` next to
  the BERT weights and their settings in `artifact.metadata`. PyLate checkpoints
  (`lightonai/GTE-ModernColBERT-v1`, `lightonai/LateOn`) are sentence-transformers folders
  with `modules.json` and one or more `N_Dense` layers (LateOn's have residual
  connections). medley-waters reads both and gives the same vectors as PyLate (checked to
  0.0 difference on both formats). It does not import PyLate itself, because PyLate pins
  exact versions of torch and sentence-transformers, which would fight with the CUDA or
  CPU torch you installed.
- **Long chunks are not cut.** A ColBERT model has a document length (180 or 300
  tokens); the default chunk is 500 words, about 600 subword tokens. Instead of
  truncating, medley-waters encodes the chunk in consecutive windows and keeps the token
  vectors of all of them. MaxSim does not care how many tokens a chunk has, so this is
  free in quality and costs only space.
- **Incremental.** A chunk whose text was encoded before with the same model reuses its
  token vectors, as dense vectors do.
- **Ray.** Large corpora (from `indexing.min_chunks_for_ray` chunks) are encoded by a Ray
  Data actor pool, one model per actor, one GPU per actor when the cluster has GPUs.
- **Space.** One chunk of 500 words is about 600 token vectors of 96 numbers in float16:
  about 115 KB, against 1.5 KB for one bge-small vector. `mw rag info` shows the count.
  (Production systems compress the vectors to 2 bits per dimension around their
  centroid, PLAID's residual compression; that is not built here.)

## 4. Searching millions of token vectors (PLAID)

Exact search multiplies the query with every stored token vector. That is fine up to a
few million vectors (a few thousand pages of text): 0.7 s per question for 1.5 million
vectors on a 4-core CPU in the benchmark below. Beyond that, ColBERTv2's PLAID engine does it in two stages, and
`colbert.search: centroid` does the same in simplified form:

1. At indexing, cluster all token vectors with k-means into about 16 x sqrt(n)
   centroids (rounded down to a power of two) and remember each vector's centroid.
2. At query time, find the `nprobe` (4) nearest centroids of each query vector; every
   chunk that owns a vector in one of them is a candidate.
3. Score the candidates cheaply, with each token replaced by its centroid, and keep the
   best `centroid_candidates` (256).
4. Score only those exactly.

`colbert.search: auto` switches to this once the store passes `exact_max_tokens`
(2,000,000 vectors). The benchmark below shows how much it loses.

## 5. Using it

```bash
mw rag index ./docs --colbert                 # BM25 + dense + ColBERT, fused with RRF
mw rag ask "..."                              # uses all three, then the cross-encoder
mw rag ask "..." --no-colbert                 # leave ColBERT out for one question
mw rag ask "..." --reranker colbert           # MaxSim reranks the fused candidates
mw rag index ./docs --colbert-model lightonai/GTE-ModernColBERT-v1   # a bigger model
mw rag trace --full                           # the "colbert" span lists its top chunks and scores
```

`--reranker colbert` uses the stored token vectors when the index has them, so it costs
one query encoding; on an index without them it encodes the candidates at query time.
It gives no `confidence` (a MaxSim sum is not a probability), so `--mode auto` then
relies on the LLM saying "INSUFFICIENT" to escalate.

In Python:

```python
from medley_waters import rag

r = rag.index("./docs", **{"colbert.enabled": True})
r.search("why does the scanner lose connection")   # each hit has scores.colbert
```

## 6. Measured

Measured with `benchmarks/late_interaction.py beir` on **BEIR SciFact**: 5,183 scientific
abstracts, 300 test claims, relevance labelled by experts. Every setup runs through the
real `mw rag` code (one chunk per abstract). Machine: 4-core cloud CPU, no GPU.

| setup | nDCG@10 | recall@1 | recall@10 | MRR@10 | seconds per query | index size |
|---|---|---|---|---|---|---|
| BM25 | 0.665 | 0.525 | 0.785 | 0.633 | <0.01 | 4 MB |
| dense (`bge-small-en-v1.5`) | 0.704 | 0.564 | 0.833 | 0.670 | 0.02 | 8 MB |
| hybrid BM25 + dense (RRF) | 0.713 | 0.568 | 0.845 | 0.676 | 0.02 | 12 MB |
| hybrid + cross-encoder (**current default**) | 0.717 | 0.569 | 0.854 | 0.682 | **11-13** | 12 MB |
| ColBERT alone (`answerai-colbert-small-v1`, exact) | 0.726 | 0.586 | 0.840 | 0.697 | 0.74 | 297 MB |
| ColBERT alone, centroid search (PLAID-style) | 0.725 | 0.586 | 0.836 | 0.696 | 0.46 | 297 MB |
| hybrid + ColBERT (3-way RRF) | 0.717 | 0.567 | 0.839 | 0.683 | 0.80 | 309 MB |
| **hybrid, ColBERT reranker** (`--reranker colbert`) | **0.739** | **0.592** | **0.857** | **0.708** | 0.14 | 309 MB |

What this says:

- **ColBERT is the best reranker here, and about 80 times faster than the cross-encoder
  on a CPU.** Reranking the 30 fused hybrid candidates by MaxSim with the stored token
  vectors (`--reranker colbert`) gives the best scores of all setups: nDCG@10 0.739
  against 0.717 for the default cross-encoder, at 0.14 s per question against 11-13 s.
  The cross-encoder reads 30 (question, abstract) pairs of up to 512 tokens through a
  278M-parameter model for every question; ColBERT encodes only the question (33M
  parameters, 32 tokens) and does a few matrix products.
- **ColBERT alone beats hybrid search with a cross-encoder** (0.726 against 0.717), but
  adding it as a third list in the fusion does *not* help (0.717): RRF gives BM25's
  weaker list the same vote, which pulls ColBERT's better order back. Late interaction
  is most useful at the top of the ranking, which is the reranker's job.
- **The cross-encoder adds little on this data** (0.713 to 0.717). SciFact claims are
  short and precise; the dense and keyword lists already find the abstract. On
  conversational questions over messier documents a cross-encoder usually helps more,
  and on the PDF reports of the [ColPali benchmark](colpali-how-it-works.md#6-measured)
  it beat the ColBERT reranker (nDCG@10 0.719 against 0.671). Measure on your own corpus
  with `mw rag eval` and `mw rag compare`.
- **The price is space.** 1.55 million token vectors (about 300 per abstract) take 297
  MB, 37 times the dense vectors. A few thousand pages of text are fine on a laptop;
  millions of pages need PLAID's compression (not built).
- **Centroid search loses almost nothing** (0.725 against 0.726) and is 40% faster with
  16,384 centroids; it matters more as the store grows, since exact search reads every
  vector for every question.

For reference, the BEIR paper reports nDCG@10 0.665 for BM25 on SciFact, the number the
pipeline reproduces here. Not measured here (it would take
an hour on this CPU): the cross-encoder on top of hybrid + ColBERT, and larger ColBERT
checkpoints (`lightonai/LateOn` could not be downloaded from this machine).

Reproduce:

```bash
python -c "from huggingface_hub import snapshot_download as s; s('mteb/scifact', repo_type='dataset', local_dir='data/scifact')"
python benchmarks/late_interaction.py beir --data data/scifact --work work/scifact --out scifact.json
```

## 7. Things to try

- Look at a trace (`mw rag trace --full`) of a question where ColBERT and dense disagree:
  which chunk does each put first, and which query words matched in it?
- Compare `--reranker colbert` with the cross-encoder on your own documents with
  `mw rag eval --name ce` and `mw rag eval --name colbert --reranker colbert`, then
  `mw rag compare ce colbert`.
- Try a bigger checkpoint (`lightonai/GTE-ModernColBERT-v1`, `lightonai/LateOn`) and see
  whether the gain is worth four to five times the encoding time.
- Build the centroids with `mw rag index ./docs --colbert --set colbert.search=centroid`,
  then lower `--set colbert.nprobe=1` on `mw rag eval` until the scores drop: that is the
  speed/recall trade-off of PLAID.
