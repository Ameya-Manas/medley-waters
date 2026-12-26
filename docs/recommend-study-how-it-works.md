# How `mw recommend study` works

`mw recommend train` compares several methods, picks the best and gives you a score. `mw recommend study` answers two
more questions: **what is that recommender really worth on events that nobody looked at**, and **can other settings do
better?** It needs a time column, no language model and no GPU.

- [1. Using it](#1-using-it)
- [2. Why a score can be too good](#2-why-a-score-can-be-too-good)
- [3. What the study does](#3-what-the-study-does)
- [4. What we found in mw itself](#4-what-we-found-in-mw-itself)
- [5. Measured](#5-measured)
- [6. Alternatives, and why they are not the default](#6-alternatives-and-why-they-are-not-the-default)
- [7. What it cannot tell you](#7-what-it-cannot-tell-you)
- [8. Things to try](#8-things-to-try)

## 1. Using it

```bash
mw recommend study purchases.csv                        # report, and the better recommender in a new folder
mw recommend study purchases.csv --max-hours 0.25       # less time for trying settings
mw recommend study purchases.csv --try '[["ease", {"reg": 2000}], ["als", {"recent": 0.5}]]'   # your own ideas too
mw recommend predict mw-models/<study> --user 42        # use it like any recommender
```

`mw agent purchases.csv` offers it too, and an assistant connected through `mw mcp` has the tool `recommend_study`, where it
can bring its own ideas. From Python: `medley_waters.recommend.run_study("purchases.csv", folder="mw-models/shop-study")`.

The folder holds `report.md` (to read), `report.json`, `log.jsonl` (every step) and `model/`. The report ends with two ordinary
`mw recommend train` commands, one for the plain recommender and one for the result, so you can run either again without
the study.

## 2. Why a score can be too good

Think of an exam. If you may try ten answer sheets and hand in the one with the most points, your grade says a little about you and
a little about luck. The same happens when ten methods are scored on the same events and the best score is reported: part
of the lead of the winner is luck on just these events.

With recommendations there is a second reason, and it is the larger one: **time**. What people buy in March tells a lot
about what others buy in March. A method that may look at some of the March customers to predict the others has an advantage that
it will not have in April, when all it knows is March.

So there are two rules for an honest score:

1. Nothing may be learned **or chosen** on the events that give the score.
2. Those events must come after all the others, for everybody.

## 3. What the study does

```
oldest events                                                        latest events
|------------- learn --------------|---- compare (16%) ----|---- locked (20%) ----|
```

1. **Lock.** The latest 20% of the events are put aside. Even the questions "from which rating on is something liked?" and "may
   things be recommended again?" are answered without them.
2. **Plain.** `mw recommend train` runs on the rest, as always. This is the rival that has to be beaten.
3. **Try.** Each usual method gets up to six other settings and a version that learns only from the latest quarter of the
   events. "Popular lately" is tried with four speeds of forgetting. Your ideas come first.
4. **Keep only what is sure.** For every user we look at how much better or worse the list became. A setting is kept if the average
   gain is more than two standard errors above zero, *and* if it was also better on the period before. With thirty tries, one
   is always lucky somewhere; two periods in a row is much harder to get by luck.
5. **Mix.** The usual and the kept settings are mixed: start with the best one, then add a little of whichever helps the
   mix most, and stop when nothing helps. (This is *greedy ensemble selection*,
   [Caruana et al. 2004](https://icml.cc/Conferences/2004/proceedings/abstracts/345.htm).)
6. **Open, once.** The mix, the plain recommender and "everybody gets what is popular" are scored on the locked events, for the
   same users. The report gives the difference with a 95% interval, found by drawing the users again and again.
7. **Deliver.** The better of the two is trained on *all* events, so that it knows the latest ones as well, and saved.

If you run a second study on the same events, its report says so: the locked part is no longer unseen once you have acted
on it.

## 4. What we found in mw itself

Before building the study we checked how far off the score of plain `mw recommend train` was. We had expected a little
luck. We found a mistake in how the *second stage* (the blend and the learned ranker,
[explained here](recommend-advanced-how-it-works.md#4-a-second-stage-blend-and-ranker)) was judged.

It was learned on half of the test users and scored on the other half, and the other way round. That is a common recipe, and it
does keep the users apart. But both halves lived in the same weeks. The ranker saw what one half was buying, and that is a
very good hint of what the other half was buying. It had learned the fashion of those weeks.

RANKER_TABLE

Now the second stage learns on the period *before* the test: the cheap models are fitted on older events, the ranker learns to order
their lists by what came next, and only then it is scored on the test period. It is kept only if it is at least 1% better
than the best single model there. That is slower, because the models are fitted once more, and it is what the ranker will face in
use: learn on yesterday, predict tomorrow.

## 5. Measured

MEASURED

## 6. Alternatives, and why they are not the default

| Alternative | What it is | Why not here |
|---|---|---|
| **Leave the last one out** | each user's last event is the test, wherever it lies in time | Popular in papers and good for "what comes next right now". But the last event of one user is older than the training events of another, so the model [knows the future](https://arxiv.org/pdf/2010.11060). `--split sequence` offers it for the next step |
| **Random split** | any 20% of the events | Easy and stable, and far too good for something that will be used next week. `--split random` is there to see the difference |
| **Several cuts in time** (backtesting) | repeat "learn, then predict the next weeks" at five points in time | Less luck, five times the work. The study uses the idea cheaply: two periods for the settings, a third for the score. [This comparison of ways to split](https://arxiv.org/abs/2507.16289v1) is a good read |
| **Choosing how much history to use** | tune the start of the training period like any other setting | [Helps a lot for news and little for shops](https://ceur-ws.org/Vol-3228/paper1.pdf). Tried as `recent`, see section 5 |
| **Score against 100 random items** | rank the right item among 100 others and not the whole catalogue | Fast, but it [can turn the order of the methods around](https://research.google/pubs/on-sampled-metrics-for-item-recommendation/). mw always ranks the whole catalogue |
| **Smarter search** (Bayesian, successive halving) | later tries learn from earlier ones | More tries on the same users find more luck, and the comparison period is the limit here, not the search. For tables, `mw train --tune` has it |
| **A learned ranker over everything** | LightGBM orders the pooled lists | Still in `mw recommend train`, where it has to win on later events. The mix has a handful of weights to learn instead of thousands of splits, so there is less to get wrong when tastes change |
| **Correcting for what people were shown** ([off-policy evaluation](https://arxiv.org/pdf/1801.07030)) | weigh each event by how likely the old system was to show it | Needs a log of what was shown and how likely that was. Few people have one |
| **An A/B test** | half of the visitors get the new list | The real answer. Everything on this page is a way to choose what deserves one |

## 7. What it cannot tell you

- **What people would have liked but never saw.** The log knows only what was bought or watched. A recommender that shows
  something good and unknown gets no points for it. This is true for every score that comes from a log.
- **New users and new items.** The locked part scores people with a history. Newcomers get what is popular, or what fits
  their description if you give `--users`; the report says how many there were.
- **The next season.** The locked part is one stretch of time. If it is December, the score is one for December.
- **Small data.** Below 100 users with events on both sides of the cut the study does not start, and with a few hundred the interval
  is wide. Then the honest result is often "no difference that one can see".

## 8. Things to try

- Compare the score of `mw recommend train` with "plain" in the study's report. The first was used for choosing; the second was not.
- Look at `experiments` in `report.json`: which settings looked better in the comparison period, and were gone in the period before?
  That is what luck looks like.
- `--metric recall@20` if your page shows 20 items: the best mix can be another one.
