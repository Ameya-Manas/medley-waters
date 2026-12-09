# How the neural recommenders work (two-tower and SASRec)

`mw recommend` has two neural models next to the classic ones of
[recommend-how-it-works.md](recommend-how-it-works.md): a **two-tower** network that
reads your item and user columns, and **SASRec**, a transformer that reads each user's
history in time order. This page explains both, how they are trained, and what they
measured on MovieLens-1M. The rules are SPEC U-17 to U-21; the code is
[`recommend/neural.py`](../src/medley_waters/recommend/neural.py).

> Since v0.13 `sasrec` uses eSASRec blocks (gated, SwiGLU) and, above 50,000 items, a
> sampled softmax with mixed negatives instead of gBCE; `layers: classic` gives the model
> described here. See [recommend-advanced-how-it-works.md](recommend-advanced-how-it-works.md#6-esasrec-and-hstu).

- [1. Using them](#1-using-them)
- [2. Two-tower](#2-two-tower)
- [3. SASRec and the gSASRec loss](#3-sasrec-and-the-gsasrec-loss)
- [4. Two questions, two tests](#4-two-questions-two-tests)
- [5. Measured on MovieLens-1M](#5-measured-on-movielens-1m)
- [6. Things to try](#6-things-to-try)

---

## 1. Using them

Nothing to switch on: auto mode trains both next to the other six algorithms and keeps
whichever scores best.

```bash
mw recommend train ratings.csv --items movies.csv --users users.csv        # all 8 compared
mw recommend train ratings.csv --split last                                # "what comes next"
mw recommend train ratings.csv --algorithm sasrec --params '{"max_minutes": 30}'
mw recommend train ratings.csv --neural off                                # classic models only
mw recommend predict MODEL --items 2571,1196,260                           # in this order, for SASRec
```

On a CPU each neural model trains for at most 10 minutes (`max_minutes`; 60 on a GPU),
using half the CPUs as its Ray task. With an NVIDIA GPU the task takes the GPU and
SASRec gets through many more epochs. The saved model holds a CPU copy of the network,
so it serves anywhere.

## 2. Two-tower

Two small networks, one per side, each ending in 64 numbers of length 1:

```
item tower:  item id embedding  +  Linear(item file text vector)  ->  MLP  ->  v_item
user tower:  [ user id embedding | Linear(user file features) | mean of history item vectors ]  ->  MLP  ->  v_user
score = cosine(v_user, v_item) / 0.05
```

- **Item file text vector**: the same `bge-small` sentence embedding of the item's
  columns that cold start uses (U-12), or TF-IDF reduced to 64 columns by SVD. An item
  nobody has interacted with still gets a real vector from its text, so new items are
  scored by the model itself rather than by borrowing neighbours' scores.
- **History mean**: the user tower also averages separate embeddings of the items in
  the user's history. In training, the target item is left out of that average, or the
  model would learn to find the item in its own input.
- **Dropout of identity**: half the time the user id *and* the user-file features are
  zeroed, so the history path learns to carry the score alone. That is what makes a
  brand-new user, or `--items A,B,C`, work.

**Training: in-batch sampled softmax.** A batch holds 1,024 liked (user, item) pairs.
For each user, the softmax must pick their own item among the 1,024 items of the batch.
The other users' items are free negatives, but popular items show up as negatives far
more often than rare ones, which would teach the model to dislike popular items. The
**logQ correction** subtracts each item's log-frequency from its logit to undo that
(Yi et al. 2019). Two rows with the same item are not counted as each other's negatives.

Three epochs is the default: on MovieLens the time-split score peaked at epoch 3 (0.245)
and fell after (0.229 at epoch 6) as the ids overfit.

## 3. SASRec and the gSASRec loss

SASRec (Kang & McAuley 2018) reads a user's liked items in time order, at most the last
200, like words in a sentence:

```
input:   Alien      Aliens     Terminator   Predator     ...
target:  Aliens     Terminator Predator     (next one)
```

Each position sees only earlier ones (a causal mask, as in GPT), passes through 2
transformer blocks of 64 dimensions, and predicts the next item by a dot product with
every item's embedding (the same embeddings as the input). Positions count back from
the latest item, so "the last thing watched" always has the same position. To
recommend, mw runs the user's history and takes the prediction after its last item.

**The loss (gSASRec).** The original SASRec trained each step with one random negative
and binary cross-entropy. Petrov & Macdonald (RecSys 2023) showed this makes the model
over-confident about popular items and that a full softmax, or many negatives with a
calibrated loss, fixes it. mw does exactly that:

| loss | what it does | when |
|---|---|---|
| `softmax` | cross-entropy over the whole catalogue: the true next item against all others | default up to 50,000 items |
| `gbce` | 256 random negatives with *generalised* BCE: the positive's term is raised to a power `beta = alpha (t (1 - 1/alpha) + 1/alpha)`, `alpha = 256 / (items - 1)`, `t = 0.75`, which corrects the over-confidence that sampling causes | default above 50,000 items |
| `sampled` | softmax over the positive and 256 negatives | on request |

One-negative BCE is not offered. On a small test (each user walks the catalogue `i, i+1,
i+2, ...`) softmax learns the rule in 60 passes; gBCE needs about 200, as expected from a
loss that sees a sample of the catalogue.

**Cost.** On MovieLens-1M a CPU epoch takes ~45 s with 4 threads, so the 10-minute budget
gives 12-13 epochs; published SASRec runs use hundreds of epochs on a GPU. The numbers
below are therefore what a laptop gets, not the model's ceiling.

## 4. Two questions, two tests

A recommender can be asked two different things:

- **"What will this user like over the coming weeks?"** The default time split: train on
  everything before a date, test on everything after (the latest 20%). The order of a
  user's last few items matters little; their overall taste matters a lot.
- **"What will this user pick next?"** `--split last`: each user's latest liked item is
  held out, everything before it is training. Sessions, playlists, "watch next" and
  shopping baskets ask this. Order matters a lot.

SASRec is built for the second. The tables below show both, and why auto mode reports
which test it used.

## 5. Measured on MovieLens-1M

Same data as [the first page](recommend-how-it-works.md#6-measured-on-movielens-1m)
(1M ratings, 6,040 users, liked = 4-5 stars), item file with titles and genres, user file
with gender, age, occupation and zip prefix. 4-core CPU, no GPU, defaults, every model in
one auto run. Reproduce with `benchmarks/recommend_movielens.py auto --work WORK [--split last]`.

**Time split** (latest 20%, 1,120 users):

| algorithm | ndcg@10 | recall@10 | coverage@10 | fit |
|---|---|---|---|---|
| **item_knn** (chosen) | **0.253** | 0.242 | 0.06 | 0.7 s |
| ease | 0.253 | 0.245 | 0.16 | 2 s |
| bpr | 0.252 | 0.246 | 0.24 | 21 s |
| two_tower | 0.239 | 0.233 | 0.25 | 61 s (3 epochs) |
| als | 0.232 | 0.225 | 0.19 | 26 s |
| popularity | 0.227 | 0.219 | 0.03 | - |
| sasrec | 0.151 | 0.150 | 0.25 | 610 s (13 epochs) |

**Next-item split** (`--split last`, 6,037 users):

| algorithm | ndcg@10 | recall@10 (= hit rate) | coverage@10 | fit |
|---|---|---|---|---|
| **sasrec** (chosen) | **0.108** | **0.194** | 0.33 | 604 s (12 epochs) |
| ease | 0.066 | 0.128 | 0.25 | 2 s |
| als | 0.060 | 0.121 | 0.24 | 33 s |
| two_tower | 0.049 | 0.097 | 0.42 | 85 s |
| bpr | 0.039 | 0.078 | 0.36 | 28 s |
| item_knn | 0.036 | 0.069 | 0.09 | 1 s |
| popularity | 0.023 | 0.046 | 0.05 | - |

What this says:

- **SASRec wins "what next" by a wide margin.** It finds the held-out next film in its
  top 10 for 19.4% of users, against 12.8% for the best classic model (EASE), a 52% gain,
  and NDCG@10 is 65% higher. It was still improving when the 10-minute budget stopped
  it (an earlier run measured 0.056, 0.077, 0.089 at epochs 6, 8, 9), so a GPU or a
  larger `max_minutes` should add more.
- **SASRec loses "what over the coming weeks".** On the time split it scores below plain
  popularity (0.151 vs 0.227). It predicts the *next* item from the
  latest few; the test asks for many films over months, which overall taste (EASE,
  item-kNN) predicts better. This is not a bug: the same model wins the other test.
  Pick the split that matches your application, and auto mode then picks the model.
- **Two-tower is in the pack on the time split** (0.239, between ALS and BPR) with the
  widest coverage of any model that beats popularity. Its strength is elsewhere:
- **New items: the two-tower model is the best.** In the cold-start study of the first
  page (10% of films hidden from training; rank the hidden films for users who liked
  one):

  | ranking of hidden films | recall@10 among them |
  |---|---|
  | random | 0.025 |
  | EASE + borrowed scores (bge text) | 0.184 |
  | **two-tower, own item tower (bge text)** | **0.208** |
  | two-tower with TF-IDF text | 0.162 |
  | true popularity of the hidden films (oracle) | 0.338 |

  Because its item tower was trained to place items by their text and their users at
  the same time, the text is used better than by borrowing neighbours' scores.

## 6. Things to try

- `mw recommend train ratings.csv --split last` on your data: does order matter there?
- `--algorithm sasrec --params '{"max_minutes": 60}'` (or a GPU): how far does it climb?
- `--params '{"loss": "gbce"}'` vs the default softmax on a small catalogue.
- `mw recommend predict MODEL --items A,B,C` and then `--items C,B,A` with a SASRec model:
  the order changes the answer.
- A two-tower model with and without `--items movies.csv`, to see what the item text
  adds.

Not included (SPEC section 10): HSTU-style long-sequence models, semantic-id generative
retrieval (TIGER) and LLM reranking, planned as opt-in GPU options later.
