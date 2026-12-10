# How the tree models train (SPEC B, T-7, V-6)

This page explains four changes to how medley-waters trains gradient-boosted trees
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
