# How `mw recommend` works

This page explains what `mw recommend` does with an interactions file, how each algorithm
scores items, how the evaluation stays honest, and what it measured on MovieLens-1M. The
rules are in [SPEC.md](../SPEC.md) section U; the code is in
[`src/medley_waters/recommend/`](../src/medley_waters/recommend/).

- [1. Quick start](#1-quick-start)
- [2. From a log file to a matrix](#2-from-a-log-file-to-a-matrix)
- [3. The algorithms](#3-the-algorithms)
- [4. Honest evaluation](#4-honest-evaluation)
- [5. New items and new users (cold start)](#5-new-items-and-new-users-cold-start)
- [6. Measured on MovieLens-1M](#6-measured-on-movielens-1m)
- [7. Things to try](#7-things-to-try)

---

## 1. Quick start

```bash
mw recommend train ratings.csv --items movies.csv --users users.csv   # compare, pick, refit
mw recommend predict mw-models/ratings-recommender-... --user 42        # top 10 for a user
mw recommend predict MODEL --items 1193,661                             # for an anonymous history
mw recommend predict MODEL --all-users -o recommendations.csv           # everyone, one file
mw recommend similar MODEL 1193                                         # items like this one
mw recommend serve MODEL                                                # HTTP endpoint (Ray Serve)
```

Only the interactions file is required. `--items` and `--users` are optional; they help
with new items and new users and make the output readable (titles next to ids).

From Python:

```python
from medley_waters import recommend

rec = recommend.train("ratings.csv", items="movies.csv")
rec.recommend(user="42", k=10)            # DataFrame: user_id, rank, movie_id, score
rec.recommend(items=["1193", "661"])      # someone who liked these two
rec.similar("1193")
rec.save("mw-models/movies"); rec = recommend.load("mw-models/movies")
```

From an AI agent: `mw mcp` exposes `recommend_train` and `recommend_study` (background jobs) and `recommend`.
For a score on events that nothing was chosen on: [`mw recommend study`](recommend-study-how-it-works.md).

## 2. From a log file to a matrix

**Columns (U-1).** Names are compared without case or punctuation, so `user_id`,
`UserId` and `customer ID` are all found; the same for items (`movieId`, `asin`,
`product_id`...), values (`rating`, `clicks`, `plays`) and time (`timestamp`, `date`, or
any datetime column). Without matching names, the first two columns are user and item.

**Explicit or implicit (U-2).** This decides what "the user liked it" means.

| the value column | read as | liked |
|---|---|---|
| none | implicit: each row is one event | every pair |
| 0/1, true/false | implicit: clicked or not | value 1 (0 = shown, not clicked) |
| named like a rating, or a small scale (≤ 21 values within -10..10) | explicit ratings | from 70% up the scale (4 of 5) |
| counts, amounts (plays, quantity, minutes) | implicit, with strength | every positive pair |

Explicit ratings carry a twist: a 1-star rating means the user watched the film *and
disliked it*. mw lets models learn only from liked pairs, and marks every rated item as
seen so it is never recommended again. Section 6 shows why.

**Pairs (U-3).** Repeated events of the same user and item become one pair with strength
`log2(1 + count)`: 1 event = 1, 3 events = 2, 7 events = 3. Diminishing returns stop one
obsessive replay from dominating.

The result is a sparse **user x item matrix** `X`: a row per user, a column per item, a
number where the user liked the item.

## 3. The algorithms

Every model scores a *history* (a row of `X`) against every item, so a known user, a
new user and "someone who liked these three items" are all scored the same way.

| algorithm | idea | cost |
|---|---|---|
| `popularity` | count of users per item. Not personal; the baseline every model must beat | instant |
| `recent_popularity` | same, recent events weigh more (half-life = 10% of the time span) | instant |
| `item_knn` | cosine similarity between item columns of `X` ("people who liked X also liked Y"), 100 neighbours per item; score = sum of similarities to the user's items | seconds |
| `ease` | learns an item x item weight matrix `B` in closed form: `B = I - P / diag(P)`, `P = (X'X + λI)⁻¹`, diagonal forced to 0 so an item cannot predict itself | one matrix inverse: up to ~20k items |
| `als` | each user and item gets 64 hidden "taste" numbers; alternating least squares fits `user · item ≈ 1` for liked pairs and `≈ 0` elsewhere, with liked pairs weighted more | ~25 s on MovieLens-1M (1 CPU) |
| `bpr` | same 64-number factors, trained to rank a liked item above a random other one (pairwise) | ~25 s (1 CPU) |

**ALS without big matrices.** The textbook ALS update solves, for each user, a 64 x 64
system that mixes every item the user liked. mw instead runs 3 steps of conjugate
gradient for all users at once (as the `implicit` library does): each step needs only a
dot product per liked pair, so memory grows with the number of pairs, not with users x
64 x 64. The same code folds in a brand-new history at serving time.

**Hardware.** EASE, ALS and BPR run on PyTorch: on a GPU when the Ray task has one,
otherwise the CPU. Saved models hold plain NumPy arrays, so a model trained on a GPU box
serves on a laptop.

## 4. Honest evaluation

**Time split (U-6).** When there is a time column, mw sorts all pairs by time, trains on
the oldest 80% and tests on the newest 20%. A random split would let a model learn from
a user's *later* ratings to predict their *earlier* ones, and would hide that tastes and
catalogues drift. Without a time column, 20% of each user's pairs are held out at random.

**Who is evaluated.** Users with a training history and at least one liked test pair (up
to 10,000). Their training items are never recommended. Items that first appear in the
test period stay in the denominator: a model that cannot recommend them simply misses
them (unless cold start helps, section 5).

**Metrics at K = 10 (U-8).**

- `ndcg@10` (default selection metric): hits near the top count more (1, 0.63, 0.5...),
  divided by the best possible score for that user.
- `recall@10`: hits / min(10, liked test items).
- `precision@10`, `hit_rate@10`: share of the 10 that were hits; share of users with any hit.
- `coverage@10`: share of the catalogue that appears in anyone's top 10. Popularity
  scores ~3%: everyone gets the same blockbusters. Higher coverage means more of the
  catalogue gets a chance.

**Auto mode (U-9).** Each algorithm trains and evaluates as a separate Ray task on the
same split; the best by the metric is refitted on all data. `--tune N` adds N random
settings per algorithm.

## 5. New items and new users (cold start)

**New items (U-12).** A collaborative model knows an item only from who liked it. With an
item file, each item's columns become one text (`title: Toy Story (1995). genres:
Animation, Children's, Comedy`), embedded with the same `bge-small` model as text
features (TF-IDF without the `text` extra). A new item takes the similarity-weighted
average of the scores the model gives its 20 nearest known items. Because it only needs
those scores, it works with every algorithm.

**New users (U-13).** No history means no personal signal: they get the most popular
items. With a user file (age, country, plan...), mw also tries "popular among the 50 most
similar users" and keeps it only if it beat plain popularity on the test period's new
users. The report shows both numbers.

## 6. Measured on MovieLens-1M

1,000,209 ratings (1-5 stars) by 6,040 users on 3,706 films, with timestamps; 3,883 films
in the item file, user file with gender, age, occupation and zip prefix. 4-core CPU, no
GPU. Reproduce with [`benchmarks/recommend_movielens.py`](../benchmarks/recommend_movielens.py).
Detected: `user_id`, `movie_id`, `rating` (explicit, liked = 4+), `timestamp`.

**Auto mode, time split** (latest 20%; 1,120 users evaluated, 56k liked test pairs):

| algorithm | ndcg@10 | recall@10 | coverage@10 | fit (s) |
|---|---|---|---|---|
| **item_knn** (chosen) | **0.253** | 0.242 | 0.06 | 0.6 |
| ease | 0.253 | 0.245 | 0.16 | 2.0 |
| bpr | 0.252 | 0.246 | 0.24 | 27 |
| als | 0.232 | 0.225 | 0.19 | 27 |
| popularity | 0.227 | 0.219 | 0.03 | 0.01 |
| recent_popularity | 0.223 | 0.219 | 0.03 | 0.02 |

**Auto mode, random split** (6,014 users):

| algorithm | ndcg@10 | recall@10 | coverage@10 |
|---|---|---|---|
| **ease** (chosen) | **0.375** | 0.359 | 0.20 |
| als | 0.339 | 0.329 | 0.19 |
| bpr | 0.287 | 0.279 | 0.29 |
| item_knn | 0.270 | 0.256 | 0.09 |
| popularity | 0.174 | 0.171 | 0.02 |

What this says:

- **The split changes the story.** On a random split every personalised model beats
  popularity by a lot (EASE 0.375 vs 0.174). Tested on the future, the gap shrinks to
  about +0.025: MovieLens users rate many films on their first day, and the users still
  active in the last 20% of time mostly rate what is popular then. Numbers from random
  splits overstate what a recommender will do in production; that is why mw splits by
  time whenever it can.
- **The top three are within 0.002** on the time split; with 1,120 users that is noise.
  Coverage differs a lot though: item-kNN shows 6% of the catalogue, BPR 24%. If variety
  matters, select with `--metric coverage@10` or look at the leaderboard.
- **Liked pairs only (U-2).** Training on every rating vs only 4-5 stars, NDCG@10:

  | | popularity | item_knn | ease | als | bpr |
  |---|---|---|---|---|---|
  | time split, all ratings | 0.215 | 0.233 | 0.205 | 0.203 | 0.189 |
  | time split, liked only | 0.227 | 0.253 | 0.254 | 0.232 | 0.250 |
  | random split, all ratings | 0.170 | 0.277 | 0.365 | 0.342 | 0.268 |
  | random split, liked only | 0.174 | 0.270 | 0.375 | 0.339 | 0.287 |

  On the time split every model gains (BPR +0.06); on the random split it is mixed and
  small. Liked-only is the default.
- **New users** (642 users who appear only in the test period): popular items NDCG@10
  0.406, popular among similar users (user file) 0.394. The user file did not help here,
  so mw keeps plain popularity for new users of this dataset.
- **New items.** In the time split only 112 liked test pairs fall on films released into
  the catalogue after the cut, too few to measure. So a separate study hides 10% of the
  films (370) from training entirely; for each user who liked a hidden film in the test
  part, the hidden films are ranked by their borrowed scores:

  | ranking of the hidden films | recall@10 among them |
  |---|---|
  | random order | 0.025 |
  | TF-IDF of title + genres, borrowed from EASE | 0.154 |
  | bge-small embeddings, borrowed from EASE | **0.184** |
  | bge-small, from item_knn / ALS | 0.177 / 0.176 |
  | their true popularity (an oracle mw cannot know) | 0.338 |

  Title and genres alone get a new film to the right users 7x better than chance;
  embeddings beat TF-IDF by 20%. Boosting new items into the main list
  (`--cold-weight 2`) cost more overall NDCG than it gained, so the default weight is 1.
- **Tuning** (`--tune 8`, time split: 42 settings in 193 s on 4 cores). The best per
  algorithm:

  | algorithm | best setting | ndcg@10 | default setting | coverage@10 (best) |
  |---|---|---|---|---|
  | als | factors 64, reg 100, alpha 2 | **0.272** | 0.232 | 0.08 |
  | ease | reg 8000 | 0.268 | 0.253 | 0.08 |
  | bpr | factors 64, lr 0.003, reg 0.01 | 0.262 | 0.252 | 0.17 |
  | item_knn | 400 neighbours, shrink 50 | 0.258 | 0.253 | 0.05 |
  | recent_popularity | half-life 2% of the span | 0.227 | 0.223 | 0.03 |

  Tuning gained +0.02 NDCG@10, mostly by regularising hard, which pulls every list
  toward popular films (coverage 0.19 -> 0.08). Two cautions: the settings are chosen and
  scored on the same test period, so with 42 tries the winner's number is a bit
  optimistic; and the strong-regularisation preference is specific to this time split
  (on the random split, lighter settings win). The defaults stay middle-of-the-road.

## 7. Things to try

- `mw recommend train ratings.csv --split random` and compare with the default: how much
  of the random-split score survives a time split on your data?
- `--metric coverage@10` or `--metric recall@20`: different goals pick different models.
- `--feedback implicit` on a ratings file: every rating counts as "watched".
- `mw recommend predict MODEL --items A,B,C`: what does the model think of someone who
  liked exactly these?
- `mw recommend similar MODEL ITEM` for an item with no events but a description.
- `--item-text tfidf` vs the default embeddings for your catalogue.

The neural two-tower and SASRec models have their own page:
[recommend-neural-how-it-works.md](recommend-neural-how-it-works.md).
