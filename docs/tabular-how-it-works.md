# How the tree models train (SPEC B, T-7, V-6, F-11..F-14, M-6)

This page explains the changes to how medley-waters trains gradient-boosted trees
(LightGBM, XGBoost, CatBoost) and what they did on two real datasets. They came out of a
research check in December 2026 that compared medley-waters with TabArena (a public
benchmark that is kept up to date) and AutoGluon, the strongest open AutoML tool.

## 1. Early stopping: let the data choose the number of trees

A boosted model adds small trees one at a time, each one correcting the errors left by
the trees before it. The learning rate scales how much each tree may change the
prediction. Too few trees underfit; too many start fitting noise. The best count depends
on the data *and* on the learning rate: halve the learning rate and you need roughly
twice the trees.

Before this change every model built a fixed 400 trees. That was a guess, and it made
tuning the learning rate misleading: a small learning rate with 400 trees simply
underfits, so the search learned to avoid small learning rates for the wrong reason.

Now every fit:

1. holds out a slice of the rows it was given (10%, or 20% below 2,000 rows; split by
   class so every class appears on both sides),
2. keeps adding trees, up to 5,000, until the loss on that slice has not improved for a
   while. The patience is 2.5 / learning_rate rounds (50 at the default 0.05),
3. trains again on all its rows with the best count, scaled up a little because it now
   sees more rows (above 50,000 rows it keeps the first model to save time).

The slice comes from the fit's own rows. When cross-validation trains a fold model, the
fold's validation rows never pick the number of trees, so the cross-validated score
stays honest. `mw info` shows the chosen rounds under `early_stopping`.

**Effect at default settings:** about neutral on both datasets below (each library won
on some splits and lost on others by a fraction of a point). The point is that
learning-rate tuning now works and no dataset gets a wrong fixed count.

## 2. CatBoost, in auto mode, with its own category handling

Most tree libraries need categories turned into numbers first. medley-waters gives
LightGBM and XGBoost ordinal codes (A=0, B=1, ...), which carry no meaning. CatBoost
can do better on its own: it replaces each category with the average target of the
*earlier* rows of that category, in a random order ("ordered target statistics"), so a
row's own label never leaks into its feature. It also builds combinations of categories
as it grows trees.

Before, CatBoost received ordinal codes like the others, ran on one thread, and was not
in auto mode at all. Now it receives the categories as text (missing values become the
category `__missing__`), uses every CPU when it trains alone, and competes in auto mode.
On TabArena, CatBoost is the best tree model without ensembling.

**Effect:** CatBoost had the best single-model cross-validated score on all six
benchmark splits below.

## 3. Threads

Ray runs each training job as a task that holds some CPUs. Before, every boosted model
was told to use one thread, even when it was the only job running. Now a model uses as
many threads as CPUs its task holds, and a single fit (or the final refit) asks Ray for
every free CPU of a machine. A hyperparameter search still gives each trial one CPU, so
several trials run side by side.

## 4. Smarter tuning: start from the defaults, then learn from the scores

`--tune N` tries N settings. Before, all N were drawn at random. Two things changed:

- **The default settings are always tried first.** The defaults are already good, and
  a search that starts from them can never end worse than them.
- **Optuna's TPE (Tree-structured Parzen Estimator) picks the next settings.** After a
  few trials, TPE splits the trials so far into the good ones and the rest, fits a
  probability distribution to each group, and proposes settings that are likely under
  the good one and unlikely under the rest. Random search never uses earlier results.
  `--search random` brings back random sampling (still starting from the defaults).

## 5. Fold-model averaging: `--final bag`

5-fold cross-validation trains 5 models, each on 80% of the rows, to measure the
score. Before, they were thrown away and the best settings were trained once more on
all rows ("refit"). With `--final bag` the 5 fold models are kept and their predictions
averaged instead. Averaging several models that saw different rows smooths out their
individual errors, much as a random forest averages trees. AutoGluon and TabArena work
this way by default. The cost: predictions take 5 models instead of 1. No refit runs,
so training is a little faster. The default stays `refit`, because the measured
difference was small and went both ways (below).

## Measured results

Datasets: Kaggle House Prices (1,460 rows, log-RMSE, lower is better) and Spaceship
Titanic (8,693 rows, accuracy, higher is better). Each was split 80/20 three times; auto
mode trained on the 80% (with its own 5-fold CV) and was scored on the unseen 20%. Neural
models were off, so the comparison isolates the tree changes. CPU only, 4 cores.

| | House Prices test log-RMSE (mean of 3) | Spaceship test accuracy (mean of 3) | Time per run (HP / ST) |
|---|---|---|---|
| Before (v0.14) | 0.1246 | 0.8037 | 61 s / 31 s |
| After, `refit` (default) | 0.1256 | 0.8095 | 160 s / 65 s |
| After, `--final bag` | 0.1246 | 0.8085 | 147 s / 56 s |

- **Spaceship:** +0.6 accuracy points with the default, from CatBoost joining the
  ensemble. Never worse on any split.
- **House Prices:** the cross-validated score improved (0.1258 to 0.1230), but on the
  held-out 20% the result was a tie within noise (292 test houses; one split includes
  the two famous outlier houses).
- **Bag vs refit:** bag won 1 of 3 splits on House Prices (by enough that its average
  was better) and 2 of 3 on Spaceship (but its average was worse). Try it on your own
  data; the cross-validated score is the same for both, so only a held-out test or a
  leaderboard tells them apart.
- **Time:** about 2.5x longer, mostly CatBoost (each fit early-stops, then refits).
  `--candidates` leaves it out if speed matters more.

**TPE vs random search** (LightGBM, `--tune 30`, both starting from the defaults, the
same folds for both, three fold seeds per dataset; cross-validated score of the best
trial):

| | House Prices log-RMSE | Spaceship accuracy | Time |
|---|---|---|---|
| random | 0.1291 | 0.8085 | 77 s |
| TPE | 0.1282 | 0.8113 | 92 s |

TPE won 5 of 6 runs. It tends to try smaller learning rates once it sees they score
well, and those need more trees, so its runs took a little longer.

## 6. Target-aware features (`arithmetic`, `target_encoding`, `group_stats`)

TabPrep (NeurIPS 2026) found that three generic kinds of engineered features close much
of the gap between a plain model and a Kaggle solution with hand-made features. All
three look at the target, so they are built inside each model's preprocessing from the
rows that fit receives. In cross-validation that means each fold builds them from its own
training rows only, and the score stays honest.

- **Arithmetic pairs.** For the 10 numeric columns most related to the target, try a + b,
  a − b, a × b and a / b. Keep a new column only if it tracks the target better (rank
  correlation) than both of the columns it came from, at most 20. Trees split on one
  column at a time, so a ratio such as "living area per room" is hard for them to build
  from its parts, and a linear model cannot build it at all.
- **Target encoding.** Replace each category, and each pair of categories, with the
  average target of its rows. The catch is leakage: a row's own label would sit inside its
  own feature. So during training each row's value comes from the other folds' rows only
  (cross-fitting); new data uses all training rows.
- **Group deviations.** A number minus the average of its category, e.g. a house's size
  compared with the average size in its neighbourhood.

They are off by default. Auto mode's feature check (F-10) tries each one with a tree
reference model (LightGBM) and a linear one (ridge or logistic regression) on the same
folds, and decides **per kind of model**: a group can be on for trees, for scaled models
(linear, kernel and neural), for both or for neither. That matters: on Spaceship, the
arithmetic and group features together lifted logistic regression from 0.778 to 0.795
accuracy while slightly hurting LightGBM, so a single on/off decision would have been
wrong for one of them. `mw info` and `mw train` show the decision. `--features arithmetic,target_encoding`
forces groups on for every model.

**Measured** (same three splits as above, compared with section 1-5's default):

| | House Prices test log-RMSE | Spaceship test accuracy | Time (HP / ST) |
|---|---|---|---|
| Before (v0.14) | 0.1246 | 0.8037 | 61 s / 31 s |
| Sections 1-5 | 0.1256 | 0.8095 | 160 s / 65 s |
| + target-aware features | 0.1251 | 0.8133 | 207 s / 150 s |

Spaceship gained another 0.4 points (1.0 over v0.14). House Prices stayed within noise,
though its cross-validated score improved again (0.1230 to 0.1212). The extra time is
the feature check itself: three more groups, each scored with two reference models.

## 7. TabICL: cache the context once, predict fast after

TabICL has no training step: it reads the training rows as context every time it
predicts. That makes each prediction expensive, even for one row. TabICL can keep a cache
of what it computed from the context. medley-waters now builds that cache at the first
prediction (which costs about the same as one uncached prediction) and reuses it after.
On a CPU with 3,000 rows, predicting 10 rows went from 30 seconds to 0.15 seconds. That
matters for `mw serve` and for scoring a file in batches. The cache can be large (about
800 MB at 3,000 rows), so it is never saved: a loaded model rebuilds it at its first
prediction. Above about 5,000 rows a smaller cache is used, and above 20,000 none.

On a CPU, TabICL now runs its 4 ensemble views one at a time, which is a little faster
and needs far less memory. The 3,000-row limit for TabICL on a CPU in auto mode stays:
5,000 rows ran out of 15 GB of memory with all views at once, and 7,000 rows still
peaked at 11 GB one at a time and took about 3 minutes to score 1,500 rows. TabICL's
held-out accuracy on Spaceship did keep rising with more rows (0.794 at 3,000, 0.808 at
5,000, 0.813 at 7,000), so on a machine with plenty of memory,
`MW_NEURAL_MAX_ROWS="tabicl=7000"` is worth trying. A GPU removes the problem (limit
100,000).

## 8. Extreme values in new rows

A linear or neural model multiplies its inputs. If one new row holds a height of 1.13
instead of 0.113, the prediction moves ten times as far as it should, or much further. A
tree model does not have this problem: every value beyond its last split ends in the same
leaf.

We met this in a real table. The [abalone](https://archive.ics.uci.edu/dataset/1/abalone)
data has one animal with a height of 1.13, while all others but one are at most 0.25. It has 8
rings, and no animal has more than 29. Trained on all other rows, `ridge` predicted 30.5
rings for it.

So models that need scaled numbers (`ridge`, `elastic_net`, `logistic_regression`, `svr`,
`svc`, `mlp`, `tabm`, `tabicl`) now have two limits (SPEC D-3b, D-3c):

1. **Inputs.** Take the range that holds the middle 98% of the training values and add its
   own width on both sides. If most ages lie between 20 and 80, the limits are -40 and 140. A
   value outside is moved to the limit. This also applies to the training rows, so one
   wrong value there cannot bend the whole model.
2. **Predictions.** A predicted number may pass the smallest and largest training target by
   at most half of the target's range.

For the abalone, `ridge` now predicts 14.0 rings. That is still wrong, since the row is
wrong, but it is no longer absurd.

**Why there is room beyond the training data.** Limits exactly at the training minimum and
maximum stop wild predictions a little better. They also stop a model from following a
trend: on a made-up series that grows steadily, `ridge` made 2.5 times the error on the
latest 20% of the days. With the wide limits it made the same error as without any.

**What we measured.** The rule was chosen on 17 public tables. This is the check of the
finished code on 12 tables, 9 of them not used for the choice, with 3 random splits each.
"Wrong values" means that one number in each of 100 test rows was multiplied by 100. Error
is relative to the same model without limits, so 0.80 means 20% lower. Regression models ran
on the 6 regression tables, classifiers on the other 6.

| Model | Ordinary rows, average | Ordinary rows, worst split | Rows with a wrong value, average |
|---|---|---|---|
| `ridge` | 0.997 | 1.002 | 0.034 |
| `elastic_net` | 0.997 | 1.000 | 0.223 |
| `logistic_regression` | 1.000 | 1.004 | 0.195 |
| `mlp` (10 tables) | 0.997 | 1.004 | 0.153 |
| `svr` | 1.000 | 1.001 | 0.934 |
| `svc` | 1.001 | 1.014 | 0.540 |

For `mlp`, two tables are left out (`Ailerons`, `elevators`): their targets are so small
that it is useless there, with or without limits.

We also trained `tabm` on 900 rows of three tables, 14 runs in all, with short training. On
ordinary rows nothing changed (at most 0.3%). On rows with a wrong value its typical error
without limits was 5 to 3,000 times the target's spread, and 0.9 to 3 times with them.
`tabicl` handles outliers itself: the limits changed nothing on ordinary rows and gave 3%
more error on rows with a wrong value (three tables, one run each).

**What it does not do.** It does not find or repair the wrong value, and `mw predict` does
not report it. Dates are not limited, because time always moves beyond the training data;
there the second limit is the only one. If your new rows really are far outside the
training data and a straight line should continue, use `--no-limits`.

| Alternative | Why it is not used |
|---|---|
| Limits at the training minimum and maximum | slightly safer, but cannot follow a trend (see above) |
| Robust scaling with a smooth limit near 3, as in [RealMLP](https://arxiv.org/abs/2407.04491) | equally safe and good for `mlp` when training rows hold wrong values, but on ordinary rows 2% to 7% more error for `ridge`, `elastic_net` and the `mlp` classifier in our test. RealMLP is tuned around it, our models are not |
| Limit only the predictions | does not help classification, and any wrong value still pushes the prediction to the limit |
| Replace each value by its rank (quantile transform) | removes outliers completely, and with them the distances between large values. Not measured |
| Remove the outlying rows | a new row still needs an answer, and rare values are often real |
