# Medley-Waters Specification

Status: v0.10 draft · Scope: Regression and Classification (Clustering and RAG must
follow the same contracts when they arrive).

Each rule is numbered so tests and pull requests can cite it ("implements D-3").
**MUST** is a hard rule, checked by tests. **SHOULD** is the default behaviour,
which a user can override.

---

## 0. Product goal

Medley-Waters is a **tool**: a user points it at a dataset, says what to predict, and
gets a trained, servable model. The first interface is the command-line tool `mw`
(section L). A UI may follow later. Both are thin layers over the Python API
(section A), which stays the single engine, so every CLI feature is also available
from Python.

## 1. Public API (A)

- **A-1** The package exposes `list_algorithms`, `get_algorithm`, `train`,
  `auto_train`, `compare`, `serve`, `load`, `shutdown`, `hardware`. Nothing else is needed for the
  common path.
- **A-2** `train(paradigm, algorithm, X, y=None, **options) -> TrainedModel`.
  `y` may be omitted when `X` is a table and `target="col"` is given.
- **A-3** Every option has a default. A call with only paradigm, algorithm and
  data MUST work.
- **A-4** Everything returned for display (`list_algorithms`, `TrainedModel.info`,
  `hardware()`) MUST be JSON-serialisable, so a no-code UI can render it as is.

## 2. Data (D): any size, any type

- **D-1 Accepted inputs.** `X` MAY be a NumPy array, a SciPy sparse matrix, a pandas
  DataFrame, a list of rows, a list of dicts, a list of strings (one text column),
  a `ray.data.Dataset`, or a path or glob to Parquet/CSV/JSON files.
- **D-2 Column typing.** When `X` is tabular, each column is inferred as
  `numeric`, `boolean`, `categorical`, `text` or `datetime`:
  - numeric and boolean dtypes stay as they are;
  - datetime dtypes, or strings that parse as dates in ≥95% of a sample, are `datetime`;
  - string or object columns are `text` when their average length is ≥ 4 words or they are
    mostly unique (≥ 50% unique and ≥ 20 distinct values) and contain whitespace;
    otherwise they are `categorical`.
  The user MAY override this with `column_types={"col": "text", ...}`. The inferred
  schema is stored on the model and shown in `info()`.
- **D-3 Automatic preprocessing.** Every algorithm receives a preprocessing pipeline
  that is fitted on training data only and saved with the model:
  | Type | Transform |
  |---|---|
  | numeric | median imputation (+ missing indicator); standard scaling if the algorithm declares `needs_scaling` |
  | boolean | cast to 0/1 |
  | categorical | most-frequent imputation; one-hot (rare levels grouped) for `needs_scaling` algorithms, ordinal codes otherwise |
  | text | TF-IDF (word 1–2-grams, capped vocabulary); reduced to dense SVD components when the algorithm does not accept sparse input |
  | datetime | year, month, day, day-of-week, hour, plus epoch seconds |
- **D-3a Skewed numbers.** For algorithms that declare `needs_scaling` (linear, kernel,
  neural), a numeric column with no negative values, more than 10 distinct values and
  skewness above 0.75 in the training data is replaced by log(1 + x) before imputation and
  scaling (values below 0 at prediction time count as 0). Tree models are unaffected: a
  monotone transform does not change their splits. `--no-skew-fix` turns it off.
- **D-4 Labels.** Classification labels MAY be any hashable type (strings, ints,
  bools). They are encoded internally and decoded on output, so `predict` returns the
  original labels. Multi-label targets follow section C. When training data comes from a
  text file (CSV/TSV), classification labels keep their exact spelling from the file
  (`TRUE`, `true`, `Yes`, `1` stay as written); the tool imposes no convention of its own.
- **D-5 Serving input.** Serving MUST accept the same raw format the model was
  trained on (records with the original column names, or rows in the original column
  order). Preprocessing runs inside the deployment. Clients never preprocess.
- **D-8 Row identifiers.** A column named like an id (`id`, `*_id`, `*Id`, `*ID`,
  `uuid`, `key`, ...) whose values are ≥ 95% unique is a row identifier. It is not used
  as a feature (it carries no signal and invites overfitting), it is recorded on the
  model, and predictions copy it into the output. `id_columns=[...]` (`--id-columns`)
  overrides the detection, and `[]` (`none`) disables it.
- **D-6 Scale tiers.** The training path is picked from the data size:
  | Tier | When | Path |
  |---|---|---|
  | in-memory | fits on the driver (default limit: 2 GB in memory, configurable) | data shared through the Ray object store; trials run in parallel with Ray Tune |
  | distributed | a `ray.data.Dataset`, a file path, or larger than the limit | preprocessing fitted on a sample, applied with `map_batches`; data-parallel training with Ray Train (XGBoost now, LightGBM next) |
  An algorithm declares `distributed=True` to support the distributed tier. Asking
  for the distributed tier with an algorithm that does not support it MUST raise an
  error that names the algorithms that do.

## 2a. Automatic feature engineering (F)

Runs inside every model before column typing (D-2) and preprocessing (D-3), so
training, prediction, ensembles and serving share it. `feature_engineering=False`
(`--no-feature-engineering`) turns it off.

- **F-1 Combined columns.** A text column whose values are built from parts joined by a
  delimiter (`/ | : ; _ -` or a single space) is split when ≥ 95% of values have the same
  number of parts (2 to 6), every part is non-empty, and the column has ≥ 10 distinct
  values. Dates, free text (more than 3 words), numbers and small vocabularies are
  left alone. Example: `Cabin = "B/0/P"` gives `Cabin__0 = "B"`, `Cabin__1 = 0`,
  `Cabin__2 = "P"`.
- **F-2 Parts.** A part that parses as a number in ≥ 95% of rows becomes numeric.
  Other parts are categories. The original column is kept as well only when its values
  repeat (≤ 50% distinct). Otherwise the parts replace it.
- **F-3 Id groups.** For an id column (D-8) whose values have the form
  `<group><delimiter><member>` and where some ids share a group, two features are
  added: `<id>__group_size` (rows sharing the group within the data being scored) and
  `<id>__member`. The id itself is still not a feature. At prediction time id columns
  are optional: without them the derived features are missing and imputed. Group size
  counts rows in the data passed to `predict`, so batch scoring of a whole file gives
  the true size and a single served record counts as a group of one.
- **F-4 Visibility.** What was split and derived is recorded in
  `info()["engineered_features"]` and printed by `mw train`.
- **F-5 Distributed tier.** Splitting applies. Id-group features do not, for now.
- **F-6 Ordered scales.** A text column is *ordered* only when every one of its values
  (ignoring case, spaces, `_` and `-`) belongs to one known rating scale and it has at least
  3 distinct values. Known scales, lowest first: quality codes `Po Fa TA Gd Ex`; ratings
  `very poor, poor, fair, average/typical, good, very good, excellent`; levels `very low,
  low, medium, high, very high`; frequencies `never ... always`; agreement `strongly
  disagree ... strongly agree`; sizes `XXS ... XXXL`; tiers `bronze ... diamond`. An ordered
  column gets `<col>__ord` (rank 1, 2, ...) **alongside** the original category, which
  stays. A column with any value outside the scale is never ordered. Missing values stay
  missing (imputed, with a missing indicator, D-3), so "no pool" is still told apart.
  `ordinal_skip=[...]` (`--ordinal-skip`) leaves named columns alone; `--no-ordinal` turns
  the group off.
- **F-7 Years.** A numeric column named with `year`/`yr` whose values are ≥ 95% whole
  numbers in 1800-2100 is a year column. With two or more, the one with the highest median
  is the reference (e.g. the sale year), and every other year column that is at or before
  it in ≥ 95% of rows gets `<col>__years_to_<ref>` = ref − col (e.g. the age of a house
  when sold). A single year column gets nothing: "years since a fixed date" is only a
  shifted copy of the year, which no model needs.
- **F-8 Name-based sums.** Numeric, non-negative columns whose names end in the same word
  (`...SF`, `...Area`, `...Bath`, `..._amount`; trailing digits ignored) are summed into
  `sum_<word>` when 2 to 20 columns share it. Columns named as totals (`total`, `tot`,
  `sum`, `all`, `overall`) are left out so nothing is counted twice; year columns too. Off
  by default: a candidate for F-10.
- **F-9 Groups and options.** `feature_engineering` is `True` (defaults), `False` (all of
  section F and D-3a off) or a dict of overrides with the keys `split`, `id_groups`,
  `ordinal`, `years`, `sums`, `skew` (booleans) and `ordinal_skip` (columns). Defaults: all on
  except `sums`. A group given explicitly in the dict is never changed by F-10.
- **F-10 Feature check.** `auto_train` (`--algorithm auto`) first finds which of the groups
  `ordinal`, `years` and `sums` produce features on the data. Each one is switched away from
  its default, one at a time, and scored on the same validation folds with a tree reference
  model (`lightgbm`, else `xgboost`, `hist_gradient_boosting`, `random_forest`) and a linear
  one (`ridge` / `logistic_regression`) at default settings. The switch is kept when the
  average relative change of the two scores is an improvement. Every later fit (comparison,
  tuning, ensemble, refit) uses the result, recorded in `info()["feature_check"]` and
  printed by `mw train`. Data where no group applies costs nothing extra.
  `feature_check=False` (`--no-feature-check`) uses the defaults.

## 3. Hardware (H): GPU when present, CPU otherwise

- **H-1 Detection.** `hardware()` reports the GPUs visible to the driver and to the
  Ray cluster (count, names, memory where known), plus which GPU backends are installed
  (CUDA-enabled XGBoost, CatBoost, LightGBM, cuML, PyTorch).
- **H-2 Device policy.** `device="auto" | "gpu" | "cpu"` on `train` (default `auto`),
  overridable globally with the env var `MW_DEVICE`.
  - `auto`: use the GPU when the trial has one assigned and the algorithm has a GPU
    implementation installed; otherwise use the CPU.
  - `gpu`: like `auto`, but MUST raise an error when no GPU is available.
  - `cpu`: never use a GPU.
- **H-3 Ray resources.** Under `auto` or `gpu`, when the cluster has GPUs and the
  algorithm supports them, each trial or worker requests `gpus_per_trial` (default 1,
  fractions allowed). Otherwise it requests none, so CPU-only clusters work unchanged.
- **H-4 Fallback.** If a GPU fit fails (driver, out of memory, or an unsupported build),
  the fit MUST retry on the CPU and record `device_used="cpu"` together with the
  reason. A run never fails only because of the GPU under `auto`.
- **H-5 Declared per algorithm.** Each `AlgorithmSpec` declares how it uses a GPU:
  extra params (e.g. XGBoost `device="cuda"`, CatBoost `task_type="GPU"`) and/or an
  alternative GPU implementation (e.g. cuML for scikit-learn models). The device used
  is recorded on the model.

## 4. Installation (I)

- **I-1** `pip install medley-waters` installs a CPU-complete core: Ray (Train, Tune,
  Serve, Data), scikit-learn, pandas, NumPy, SciPy.
- **I-2** Extras:
  | Extra | Adds |
  |---|---|
  | `boosting` | xgboost, lightgbm, catboost (the Linux wheels of xgboost and catboost already contain CUDA support) |
  | `gpu` | `boosting`, plus `cuml-cu12` (GPU scikit-learn equivalents) and `torch` |
  | `neural` | `torch` (CPU or CUDA build, chosen by pip/index) |
  | `all` | everything |
- **I-3** `python -m medley_waters doctor` prints the detected hardware, the
  installed backends, and the exact `pip install` command that would enable the
  missing GPU backends for this machine.
- **I-4** A missing optional dependency MUST never break `import medley_waters`.
  The algorithm shows `available: false`, and training it raises an error that
  contains the install command.

## 5. Registry and plugins (R)

- **R-1** An algorithm is one `AlgorithmSpec`: `name`, `paradigm`, `family`,
  `description`, `builder`, `default_params`, `search_space`, `requires`, `tags`,
  plus the capability flags `needs_scaling`, `accepts_sparse`, `distributed`,
  `native_multilabel`, `gpu`.
- **R-2** `(paradigm, name)` is unique.
- **R-3** External packs register through the entry-point group
  `medley_waters.algorithms`, whose hook receives the registry. Clustering and RAG
  ship this way.
- **R-4** A new paradigm adds its metrics, its default metric, and (if needed) its
  serving payload. No other module changes.

## 6. Classification tasks (C)

- **C-1 Detection.** The task is inferred from the labels, never declared:
  | Labels | Task |
  |---|---|
  | one label per row, 2 distinct values | `binary` |
  | one label per row, 3+ distinct values | `multiclass` |
  | a list of labels per row (`[["news", "tech"], [], ...]`) | `multilabel`, *label sets* |
  | a 0/1 matrix, a DataFrame with several columns, or `target=[col, ...]` | `multilabel`, *indicators* |
  The task is recorded on the model and shown as `info()["task"]`.
- **C-2 Every classifier supports every task.** Algorithms that handle multi-label
  natively (random forest, XGBoost, MLP) declare `native_multilabel=True`. All others
  are wrapped automatically with one model per label. `list_algorithms()` shows which.
- **C-3 Outputs.** `predict` returns labels in the format used for training: label
  lists for label sets, a 0/1 matrix for indicators. `predict_proba` returns one column
  per class (binary and multi-class) or one probability per label (multi-label), in
  `classes` order. Serving returns the same shapes as JSON.
- **C-4 Metrics.** Binary and multi-class: accuracy, balanced accuracy, F1 macro, log
  loss, ROC AUC. Multi-label: subset accuracy (reported as `accuracy`), Hamming loss,
  F1 micro, F1 macro, F1 samples, ROC AUC macro. The default tuning metric is F1 macro
  for all three.
- **C-5 Distributed tier.** Binary and multi-class only for now. Multi-label on the
  distributed tier MUST raise an error that says so.
- Labels unseen in training: at prediction time they cannot occur. In multi-label
  *evaluation* data they are ignored, and in single-label evaluation data they raise
  an error naming them.

## 7. Training (T)

- **T-1** Every in-memory fit is a Ray Tune trial. A plain fit is one trial.
- **T-2** Metrics are always computed on data the model did not train on. How that
  data is chosen is section V.
- **T-3** `tune_options` turns on hyperparameter search. Fixed `params` always win
  over the search space.
- **T-4** `refit=True` (default) refits the best configuration on all data as a Ray
  task. On the distributed tier the model is trained once on the train split, and the
  validation split drives early stopping and metrics.
- **T-5** The model records: algorithm, params, metrics, all trial results, schema,
  device used, library versions.

## 7a. Validation (V)

- **V-1 Scheme.** `cv="auto"` (default) uses 5-fold cross-validation up to 50,000 rows
  and a single 20% holdout above that. `cv=N` forces N folds, `cv=0` forces the holdout.
  The distributed tier always uses a holdout. `validation_data` replaces both.
- **V-2 Folds.** Folds are stratified for binary and multi-class labels (when every
  class has at least N rows). `groups` (`--group-col`) keeps all rows sharing a value
  in the same fold, stratified where possible. One Ray Tune trial runs all folds of
  one configuration, so searches compare configurations on identical folds.
- **V-3 Reported metrics.** With CV, each metric is the mean over folds and
  `<metric>_std` is its spread (sample standard deviation). The CLI prints the primary
  metric as `mean ± spread`. The model records the scheme in `info()["validation"]`.
- **V-4 Out-of-fold predictions.** Each CV trial keeps the predictions every row got
  from the fold that did not train on it (probabilities for classification). The best
  trial's are stored on the model (`oof.npy`) and drive ensembling (E).
- **V-5 Final model.** After validation, the chosen configuration is refit on all rows.

## 7b. Ensembling (E)

- **E-1 When.** `auto_train(..., ensemble=True)` (default, CLI `--algorithm auto`)
  considers the top `ensemble_size` (default 3) models of the comparison. It needs
  out-of-fold predictions, so it runs only with cross-validation. `--no-ensemble` turns it off.
- **E-2 Combiners.** `average` (equal weights), `weighted` (greedy forward selection
  with replacement on out-of-fold predictions), and `stack` (a logistic regression, or
  non-negative linear regression, trained on the members' out-of-fold outputs and
  scored with an inner 5-fold cross-validation). Multi-label uses average and weighted only.
- **E-3 Selection.** The combiner with the best out-of-fold score is compared with the
  best single model's out-of-fold score. The ensemble is kept only if it is strictly
  better. Otherwise the single model is returned. Both outcomes appear in the leaderboard.
- **E-4 Final ensemble.** Members are refit on all rows in parallel Ray tasks. The
  ensemble is a regular model: it saves, loads, predicts, serves and reports
  `info()["ensemble"]` (method, members, weights).
- **E-6 A linear member.** The best linear model of the comparison (`ridge`,
  `logistic_regression`, ...) always joins the ensemble candidates, even when it is not in
  the top `ensemble_size`, because its errors differ most from the trees'. With `--tune N`
  it is tuned too (min(N, 20) trials). It is only a candidate: the combiners decide its
  weight, and E-3 still keeps the ensemble only when it beats the best single model.
- **E-5 Honesty.** Ensemble metrics are computed from out-of-fold predictions, never
  from data a member trained on.

## 7c. Explanations (X)

- **X-1 Opt-in.** SHAP explanations are off by default. `train(..., explain=True)` /
  `mw train --explain` compute global importance; `TrainedModel.explain(X)` /
  `mw predict --explain` add per-row values. They need the optional `explain` extra
  (`shap`, `matplotlib`); without it the error names the install command. Nothing else
  changes when explanations are off: no extra files, columns or time.
- **X-2 Units and additivity.** Values are in the units of the model's output, the same
  for every algorithm: target units for regression, probability for classification (per
  class, or per label for multi-label). For every row, base value + the sum of the
  contributions MUST equal the model's prediction or probability (tolerance 1e-6).
- **X-3 The user's columns.** Values are computed on the model's internal features
  (one-hot columns, TF-IDF terms, missing-value flags, split parts, id-group features)
  and summed back to the input columns, in the input order. A text column gets one value.
  Global importance also lists the engineered features (e.g. `Cabin__2`).
- **X-4 Which output.** Regression explains the prediction. Binary classification
  explains the probability of the second class (e.g. True). Multi-class explains each
  row's predicted class. Multi-label explains every label. `explain_class` /
  `--explain-class LABEL` picks a class instead; an unknown class is an error.
  `mw predict --explain` appends `shap_class` (classifiers), `shap_base_value` and one
  `shap_<column>` per input column after the prediction (and probability) columns.
  Multi-label uses `shap_<label>__base_value` and `shap_<label>__<column>`.
- **X-5 Global importance.** Mean |SHAP| per input column and per engineered feature,
  on up to 2,000 training rows (200 for permutation SHAP). Saved in the model folder
  under `explanations/` (`importance.json`, CSVs and bar charts), in `report.json`, and
  summarised in `info()["explanation"]`. A sample of 100 training rows is kept as the
  reference (background) data for later explanations; a model trained without
  `--explain` uses a sample of the data being explained instead.
- **X-6 Methods.** Tree models use exact TreeSHAP and linear models exact LinearSHAP.
  Their log-odds values are moved to probability units with a per-row scaling that keeps
  X-2. Log-link regression losses (Tweedie, G-2) are moved from log units to target
  units the same way. Other models (SVM, MLP, native multi-label models) use permutation SHAP over the
  input features against 25 reference rows: slower and sampled, but still exactly
  additive. Ensembles are explained as the weighted sum of their members' values;
  stacked ensembles pass the members' values through the linear meta-model.
- **X-7 Serving.** `POST /<name>` with `"explain": true` (and optional `"explain_class"`)
  adds `"explanations"`: one record of X-4 columns per row.
- **X-8 Distributed tier.** Models from the distributed tier are explained with
  XGBoost's own TreeSHAP; importance uses a sample of the training data.

## 7d. Decision thresholds (K)

- **K-1 Opt-in, classification only.** Off by default. `train(..., tune_threshold=True)` /
  `auto_train(..., tune_threshold=True)` / `mw train --tune-threshold` turns it on. On a
  regression target it MUST fail with a clear error, before any training.
- **K-2 Rule per task.** Binary: one cutoff on the probability of the second class
  (`label = second class if P >= t`). Multi-label: one cutoff per label. Multi-class: one
  weight per class (`label = argmax_k P_k * w_k`). The defaults these replace are a cutoff
  of 0.5, 0.5 per label, and equal weights (plain argmax).
- **K-3 Metric and data.** The rule maximises one label-based metric: the training metric
  when it depends on labels (accuracy, balanced accuracy, F1 macro; for multi-label also
  F1 micro, F1 samples, Hamming loss), otherwise F1 macro, or the metric the user names
  (`tune_threshold="accuracy"`, `--tune-threshold accuracy`). A metric that does not
  apply to the task MUST be refused before training. The search runs on out-of-fold
  predictions only, never on data a model trained on.
- **K-4 Honesty.** The tuned rule's score is estimated by tuning on 4/5 of the out-of-fold
  rows and scoring the other 1/5, five times. The rule is applied only if that estimate
  strictly beats the default rule's out-of-fold score; otherwise the default stays and the
  reason is recorded. Both scores are reported (`info()["threshold"]`, the leaderboard,
  and the `mw train` summary).
- **K-5 Persistence and use.** The rule is saved with the model and used by
  `TrainedModel.predict`, `predict_frame`, `mw predict` and serving. Probabilities
  (`predict_proba`, `--proba`, `return_proba`) are unchanged.
- **K-6 Ensembles.** With `auto_train`, the rule is tuned once, for the final model, on its
  out-of-fold predictions: the best single model's, or the ensemble's combined ones
  (stacking: its inner cross-validation predictions).
- **K-7 Without cross-validation.** Holdout training and the distributed tier keep no
  out-of-fold predictions, so the default rule is used and `info()["threshold"]` says why.

## 7e. Regression losses for awkward targets (G)

- **G-1 Target shape.** Every in-memory regression fit profiles its target
  (`core.targets.profile_regression_target`). *Zero-heavy*: no negative values and at
  least 25% exact zeros (claims, clicks, sales). *Heavy tails*: the top 1% of rows hold
  at least 35% of the total squared deviation from the mean (about 9% for normal data,
  20-25% for exponential or gamma, 40%+ for lognormal, Student t(3) or a few gross
  outliers). On a zero-heavy target heavy tails are measured on the non-zero rows only,
  so the zeros never count as outliers. Fewer than 100 rows: neither flag is set.
- **G-2 Loss variants.** The registry has `lightgbm_tweedie`, `xgboost_tweedie` (Tweedie
  loss, log link, variance power 1.5, tuned in 1.1-1.9) and `lightgbm_huber`,
  `xgboost_huber` (Huber / pseudo-Huber). Every regression algorithm records its `loss`
  (`describe()["loss"]`). A Tweedie algorithm on a target with negative values MUST fail
  with a clear error before training.
- **G-3 Scale-free Huber.** Huber's switch point (`alpha` / `huber_slope`, default
  `"auto"`) is set at fit time to the 90th percentile of |y - median(y)| (the median of
  the non-zero deviations when that is 0), so it works in any target units.
- **G-4 Selection is unchanged.** `auto_train` adds the Tweedie variants for a zero-heavy
  target and the Huber variants for heavy tails, only when the user gave no candidate
  list. Squared error is always still tried. Every candidate competes on the same folds
  and the same selection metric (default `rmse`, which is minimised by the true mean
  whatever the training loss), and may join the ensemble. A target with neither shape
  MUST get exactly the old candidates and metrics. For a zero-heavy target the metrics
  also include `tweedie_deviance` (power 1.5; predictions below 1% of the mean target
  are raised to it), which `--metric tweedie_deviance` can select on; on a target with
  negative values that metric MUST be refused before training.
- **G-5 Recorded.** `info()["loss"]` (an ensemble joins its members' losses with "+")
  and `info()["target_profile"]` (the shape, `selection_metric`, `extra_candidates`,
  `losses_tried`) are saved with the model and shown by `mw info`.
- **G-6 CLI.** `mw train` prints the detected shape, the extra losses it will try and the
  selection metric before training, and the chosen loss after.

## 7f. Log targets and relative errors (Y)

- **Y-1 Target transform.** `target_transform="log"` (`--target-transform log`) makes every
  regression model train on log(1 + y) and turn its predictions back with exp(·) − 1, so
  `predict`, `mw predict`, serving, ensembles and metrics are all in the target's own units.
  It needs a target with no negative values (checked before training). `"none"` turns it
  off. `"auto"` (default) means `log` exactly when the selection metric is `rmsle`, since
  squared error on log(1 + y) is what minimises it. `auto_train` resolves it once, so every
  candidate, ensemble member and refit trains on the same scale.
- **Y-2 Recorded.** `info()["target_transform"]` and `target_profile["target_transform"]`;
  `mw train` prints it. Huber's switch point (G-3) is set in log units for a log target.
  SHAP values stay in target units and exactly additive (X-2), using the same per-row
  scaling as log-link losses (X-6).
- **Y-3 rmsle.** Root mean squared error of log(1 + y) (negative predictions count as 0):
  relative errors, so a 10% miss costs the same on a cheap row as on an expensive one.
  `--metric rmsle` selects on it; it MUST be refused for a target with negative values.
- **Y-4 Right-skewed targets.** The target profile (G-1) adds `skew`, `log_skew` and
  `right_skewed`: no negative values, not zero-heavy, skewness ≥ 1 (prices, incomes,
  sizes). For such a target `rmsle` is also reported and `mw train` suggests
  `--metric rmsle` when errors are judged relative to the value. Selection is unchanged
  unless the user asks.

## 8. Serving (S)

- **S-1** One Ray Serve deployment serves any `TrainedModel`.
- **S-2** `GET /<name>` returns `info()`. `POST /<name>` takes
  `{"instances": [...], "return_proba": bool, "explain": bool}` (X-7).
- **S-3** A replica requests a GPU only when the model was trained for GPU
  inference and the cluster has one. Otherwise it serves on the CPU.
- **S-4** Bad input returns a JSON error with the reason, not a stack trace.

## 9. Command-line interface (L)

- **L-1 Minimum input.** `mw train DATA --target COL` MUST work with nothing else.
  `--task regression|classification` states the problem type. Every other option has a
  default.
- **L-2 Dataset location.** `DATA` is a file, a folder, a glob, or a URI (`s3://`,
  `gs://`, `abfs://`, `https://`). Formats: CSV, TSV, Parquet, JSON, JSON Lines, Excel,
  Feather (compressed variants too). Local data under the memory limit is read into
  memory. Larger local data and all remote URIs use the distributed tier (D-6).
- **L-3 Task.** Without `--task`, the task is inferred from the target: non-numeric,
  boolean, multi-label, or integer-valued with ≤ 20 distinct values means
  classification, otherwise regression. The CLI prints what it inferred. Remote or
  large data MUST give `--task`.
- **L-4 Algorithm.** `--algorithm auto` (default) compares a shortlist with default
  hyperparameters on the same folds (V), optionally tunes the winner (`--tune N`),
  tries an ensemble of the top models (E), and refits the final model on all data.
  `--cv N`, `--group-col COL`, `--no-ensemble` and `--ensemble-size K` adjust this.
  `--algorithm NAME` trains one algorithm.
- **L-5 Targets.** Several comma-separated target columns, or `--label-sep SEP` on one
  column, mean multi-label classification (section C).
- **L-6 Outputs.** `mw train` writes a model folder (default
  `mw-models/<data>-<algorithm>-<time>`) holding the model, `report.json` and
  `leaderboard.csv`, and prints a summary with the next commands. `--json` prints one
  JSON object instead, for scripts and a future UI.
- **L-7 Errors.** User errors (missing file, unknown column or algorithm, bad option)
  print one `error:` line and exit with code 1. `--debug` shows the traceback.
- **L-8 Other commands.**
  `mw predict MODEL DATA [-o FILE] [--proba] [--explain]` writes every input column unchanged and
  in order, then one column named after the training target holding labels in their
  original type and spelling (see D-4). An input column with the target's name is
  replaced by the prediction. `--ids-only` writes only the id columns (D-8) and the
  prediction, e.g. for a submission file. `--keep-columns all|ids|none|COLS` gives
  finer control. Formats: CSV, Parquet, JSON, JSON Lines or
  stdout. Large or remote data is streamed
  through Ray Data into a Parquet folder.
  `mw serve MODEL [--port] [--replicas N|auto]` serves the model with Ray Serve (S).
  `mw info MODEL`, `mw algorithms [--task]` and `mw doctor` describe models,
  algorithms and hardware. Each accepts `--json`.
- **L-9 Clusters.** `--ray-address` connects `train`, `predict` and `serve` to an
  existing Ray cluster. Without it, a local Ray instance is started.

## 10. Out of scope for v0.7

A graphical UI (planned after the CLI), neural tabular models (FT-Transformer, TabM, TabPFN v2), text embeddings from
transformer models (the planned upgrade to TF-IDF for D-3), Optuna search and ASHA,
experiment tracking, multi-output regression, multi-label on the distributed tier.
Each will be added as a numbered rule before it is built.
