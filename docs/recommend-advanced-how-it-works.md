# Recommendation, part 3: repeats, big catalogues, a second stage, variety

This page explains the parts of `mw recommend` that came after the classic models
([recommend-how-it-works.md](recommend-how-it-works.md)) and the neural ones
([recommend-neural-how-it-works.md](recommend-neural-how-it-works.md)), and what each
measured. The rules are SPEC U-22 to U-30.

- [1. Using it](#1-using-it)
- [2. Repeats: shops and music](#2-repeats-shops-and-music)
- [3. Big catalogues: sparse EASE](#3-big-catalogues-sparse-ease)
- [4. A second stage: blend and ranker](#4-a-second-stage-blend-and-ranker)
- [5. Variety and genre balance](#5-variety-and-genre-balance)
- [6. eSASRec and HSTU](#6-esasrec-and-hstu)
- [7. LLM item embeddings](#7-llm-item-embeddings)
- [8. Measured](#8-measured)
- [9. Things to try](#9-things-to-try)

---

## 1. Using it

Everything except HSTU and the LLM embedder is on in auto mode and kept only when it
measures better, so the commands do not change:

```bash
mw recommend train purchases.csv --items products.csv          # repeats detected, second stage tried
mw recommend train purchases.csv --repeats off                 # never recommend what they already bought
mw recommend train ratings.csv --stage2 off                    # first stage only (faster)
mw recommend predict MODEL --user 42 --diversity 0.3           # more varied list
mw recommend predict MODEL --user 42 --calibrate 0.5           # genres in proportion to the history
mw recommend train ratings.csv --algorithm hstu                # opt-in, for a GPU
mw recommend train ratings.csv --items movies.csv --item-text-model qwen3   # LLM embeddings of item texts
```

## 2. Repeats: shops and music

Films are watched once; groceries are bought every week. Until now every model left out
items the user already had, which is right for films and wrong for a shop: the best
guess for next week's basket is mostly last week's basket.

**Detecting it.** With implicit feedback every event is kept. If at least 20% of events
repeat a user-item pair the user already had, repeats are on (`--repeats auto`, the
default; `on`/`off` to decide yourself). Ratings never are.

**Evaluating it honestly.** With repeats on, the split cuts *events*, not pairs: the
latest 20% of events are the test (or each user's last basket with `--split last`), the
training pairs are counted from the earlier events only, and a test purchase of an item
bought before counts as a hit. The report says what share of test pairs were repeats.

**The repeat model (`repeat_knn`)**, after TIFU-KNN (Hu et al., SIGIR 2020):

1. A user's own vector: each item they had, weighted by `log2(1 + times)` and by how
   recently they last had it (half-life = 10% of the data's time span).
2. Neighbours: the 300 users whose vectors are most similar (cosine).
3. Score = 0.8 x own vector + 0.2 x the neighbours' average vector.

It joins auto mode only when repeats are on. A model trained with repeats on recommends
already-had items by default; `--exclude-seen` turns that off for one request.

## 3. Big catalogues: sparse EASE

EASE was the strongest classic model on MovieLens but it inverts an items x items
matrix: 20,000 items is already 1.6 GB, 50,000 is 10 GB. Each EASE column is in fact a
ridge regression of one item on all the others, so `sparse_ease` regresses each item
only on its 200 most co-occurring items. Items are solved in batches that share one Gram
matrix of at most 6,000 items. Memory grows with items x 200, and the weights are a
sparse matrix. With every item as a neighbour it gives EASE exactly (a test checks this).
Auto mode uses it instead of EASE above 20,000 items.

## 4. A second stage: blend and ranker

Production recommenders work in two stages: cheap models each propose a few hundred
candidates, then a ranker orders the shortlist with everything known about the user and
the item. Here every first-stage model returns its best 100 items per evaluation user,
and the 3 best algorithms (popularity excluded) are pooled.

- **Scores on one scale.** An ALS dot product and an EASE weight are not comparable. Each
  model's score becomes `(score - user mean) / user spread`, over all recommendable items.
- **Blend** (`--stage2 blend`): a weighted sum of those scores, weights on a 0.1 grid.
- **Ranker** (`--stage2 ranker`, needs LightGBM): LambdaMART re-orders the shortlist using
  each model's score and rank, item popularity (all time and in the latest 10% of time),
  the user's history length, and the item and user file columns (numbers, and text
  columns with up to 200 values as categories).

**Kept only if it earns it.** With a time split, the weights (or the ranker) are learned on
the period before the test: the three models are fitted on older events, the second stage
learns to order their lists by what came next, and is then scored on the test period. Auto
mode keeps it only when it beats the best single model there by at least 1%; then its models
are refitted on all data. Without times, or with `--split last`, the evaluation users are cut
in two halves: learned on one, scored on the other, and the other way round. The report's
`stage2` section has every estimate and the choice; the leaderboard gets `blend` and `ranker`
rows.

Until version 0.24 the two halves of users were used for time splits as well. Both halves lived in
the same weeks, so the ranker learned what was in fashion in the very weeks it was scored on.
[How we found that, and by how much the score was too good](recommend-study-how-it-works.md#4-what-we-found-in-mw-itself).

## 5. Variety and genre balance

Two dials, 0 by default, re-order each user's best 100 items in `predict`, `serve`, the
MCP tool and the Python API:

- `--diversity d` (MMR): each next item maximises
  `(1 - d) x relevance - d x (its highest similarity to an item already in the list)`.
  Similarity comes from the item file's text vectors, else the model's item vectors,
  else co-occurrence.
- `--calibrate c` (Steck, RecSys 2018): the list's genres should match the user's
  history in proportion; each next item maximises
  `(1 - c) x relevance - c x KL(history genres || list genres)`. Genres come from an item
  file column called genre(s), category, tags... (`--genre-col` otherwise), values
  separated by `|`, `,` or `;`.

They trade accuracy for something users notice but NDCG does not, so training reports
the trade-off (`rerank_tradeoff`) for dial values 0 to 0.7 and you pick.

## 6. eSASRec and HSTU

**eSASRec** (Tikhonov et al., RecSys 2025) is SASRec with two changes that their study
found to matter most, and is now the default `sasrec`:

- *LiGR blocks*: the attention and feed-forward outputs are added back through a learned
  sigmoid gate, `h + F(norm(h)) x sigmoid(h W)`, and the feed-forward is SwiGLU.
- *Mixed negatives*: for catalogues above 50,000 items (where a full softmax is too
  big), a sampled softmax over 256 negatives shared by the batch, half random items and
  half other users' targets (which are popular items, the hard negatives). Up to 50,000
  items the full softmax stays.

`--params '{"layers": "classic"}'` gives the previous SASRec.

**HSTU** (Zhai et al., ICML 2024, Meta's generative recommender) replaces softmax
attention with `silu(QK' + relative position bias) / n` and gates the output. It is
built for very long histories and huge data on GPUs, so it is opt-in
(`--algorithm hstu`) and never in auto mode. Only a relative-position bias is used (the
paper also buckets time gaps).

## 7. LLM item embeddings

`--item-text-model qwen3` embeds each item's columns with Qwen3-Embedding-0.6B (`qwen3-4b`,
`qwen3-8b`, or any sentence-transformers name) instead of bge-small. These vectors feed
the new-item cold start (U-12), the two-tower item tower and the diversity dial.

## 8. Measured

All on a 4-core CPU without a GPU. NDCG@10 unless stated.

**Repeats, Online Retail II** (UCI; 803k purchase lines, 5,853 customers, 4,619
products; 40% of events are repeats, so repeats were on; time split, 2,285 customers):

| model | repeats on | repeats off |
|---|---|---|
| repeat_knn | **0.355** | (not used) |
| als | 0.276 | 0.093 |
| ease | 0.264 | 0.092 |
| bpr | 0.191 | 0.065 |
| item_knn | 0.169 | 0.067 |
| popularity | 0.113 | 0.045 |

29% of test purchases were items bought before. The user's own history alone
(`alpha` 1) scored 0.329, more than any model that ignores it; neighbours add the rest.
With `--tune 12` the best setting (alpha 0.5, 600 neighbours, half-life 0.3) reached 0.365.

**Next basket, Instacart** (20,000 random shoppers, 3.2M purchases, 49,688 products,
59% repeats; `--split last` = each shopper's last order, 10,000 evaluated):

| model | NDCG@10 | fit |
|---|---|---|
| ranker (repeat_knn + als + sparse_ease) | 0.414 (cross-fitted) | |
| blend (weights 0.9 / 0 / 0.1) | 0.411 (cross-fitted) | |
| repeat_knn | **0.410** (chosen) | 0 s |
| als | 0.193 | 70 s |
| sparse_ease | 0.121 | 294 s (one core) |
| item_knn | 0.101 | 24 s |
| popularity | 0.097 | |

Sparse EASE handled 50k products where EASE could not (it would need about 10 GB). The
ranker gained 1.0% and the blend 0.1%, under the 1% bar, so the repeat model was kept
on its own: here the first stage already knows most of what there is to know.

**Sparse EASE vs EASE, MovieLens-1M** (time split): EASE 0.2547 (1.1 s);
sparse with 100 neighbours 0.2495 (2.5 s), 200: 0.2523 (4.6 s), 400: 0.2548 (14.9 s).

**Second stage, MovieLens-1M** (time split, item and user files, neural off,
1,120 users):

| | NDCG@10 | recall@10 | coverage@10 |
|---|---|---|---|
| blend (0.1 item_knn, 0.9 bpr) | **0.259** (chosen) | 0.248 | 0.064 |
| ease (best single) | 0.254 | 0.245 | 0.165 |
| item_knn | 0.253 | 0.242 | 0.060 |
| bpr | 0.252 | 0.246 | 0.237 |
| ranker (ease + item_knn + bpr) | 0.246 | 0.246 | 0.158 |
| popularity | 0.227 | 0.219 | 0.033 |

Measured again for version 0.25, with the second stage learned on the period before the test: the
blend adds 2%, the ranker nothing. Earlier versions of this page said that the ranker added 15%. That
came from learning on the same weeks ([more](recommend-study-how-it-works.md#4-what-we-found-in-mw-itself)).
On Online Retail II the ranker still wins, by 1% (0.360 against 0.355).

**Dials, MovieLens-1M** (1,000 users, on item_knn's candidates):

| dial value | diversity: NDCG / variety | calibrate: NDCG / genre mismatch (KL) |
|---|---|---|
| 0 | 0.252 / 0.216 | 0.252 / 0.906 |
| 0.1 | 0.252 / 0.217 | 0.252 / 0.823 |
| 0.3 | 0.253 / 0.219 | 0.247 / 0.689 |
| 0.5 | 0.252 / 0.223 | 0.231 / 0.530 |
| 0.7 | 0.248 / 0.232 | 0.219 / 0.371 |

Calibration at 0.1 to 0.3 cuts the genre mismatch by 10 to 25% for almost no accuracy;
diversity up to 0.5 is free on this data.

**eSASRec, MovieLens-1M** (next film, `--split last`, 10 minutes of CPU training each):

Each model trained once on the training part for 10 minutes with all 4 cores, then
scored on the same 6,040 users:

| model | NDCG@10 | recall@10 | epochs in 10 min |
|---|---|---|---|
| SASRec, classic blocks (v0.12 default) | 0.122 | 0.219 | 17 |
| **eSASRec** (LiGR blocks, full softmax; new default) | **0.124** | 0.224 | 20 |
| eSASRec with mixed-negative sampled softmax | 0.087 | 0.166 | 28 |
| eSASRec with gBCE (v0.12 default above 50k items) | 0.023 | 0.047 | 14 |
| HSTU (opt-in) | **0.136** | 0.244 | 23 |

The gated blocks are a little better and a little faster. A full softmax beats any
sampled loss when the catalogue is small enough to afford it (3,700 films), which is why
it stays the default up to 50,000 items; above that, mixed negatives learned about 4
times faster than gBCE in the same time, so they replace gBCE as the large-catalogue
loss. HSTU was the best sequential model even on a CPU. It stays opt-in for now because
this is one dataset and one budget.

**LLM item embeddings** (MovieLens-1M, films hidden from training, two-tower item tower):

The cold-start study of [recommend-how-it-works.md](recommend-how-it-works.md): 370
films (10%) hidden from training; for each user who liked one in the test part, the
hidden films are ranked and we count how many liked ones reach the top 10.

| ranking of the hidden films | bge-small (default) | Qwen3-Embedding-0.6B |
|---|---|---|
| item_knn + borrowed scores | | 0.211 |
| EASE + borrowed scores | 0.184 | **0.228** |
| ALS + borrowed scores | | 0.217 |
| two-tower, own item tower | 0.208 | **0.279** |
| random order | 0.025 | 0.025 |
| true popularity of the hidden films (oracle) | 0.338 | 0.338 |

The bigger embedding model gained a third for brand-new films, even though a film here is
described by a title and genres only. It runs on a CPU (3,900 short texts took a few
minutes), but it is 18 times bigger than bge-small, so it stays a choice, not the default.

## 9. Things to try

- HSTU and Qwen3-Embedding-4B on an NVIDIA GPU, where they are meant to run; if HSTU
  keeps winning there, it can join auto mode.
- `--tune` on the repeat model (Online Retail gained 3%).
- A ranker with more data per user (e.g. the user's genre shares) on catalogues with rich
  item files.
