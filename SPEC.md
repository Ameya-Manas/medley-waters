# Medley-Waters Specification

Status: v0.21 draft · Scope: Regression, Classification, RAG (section Q), recommendation (section U), LLM fine-tuning (section FT) and an MCP server (section P). Clustering
must follow the same contracts when it arrives.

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
  | text | TF-IDF (word 1–2-grams, capped vocabulary); reduced to dense SVD components when the algorithm does not accept sparse input. Sentence embeddings instead or as well: section N |
  | datetime | year, month, day, day-of-week, hour, plus epoch seconds |
- **D-3a Skewed numbers.** For algorithms that declare `needs_scaling` (linear, kernel,
  neural), a numeric column with no negative values, more than 10 distinct values and
  skewness above 0.75 in the training data is replaced by log(1 + x) before imputation and
  scaling (values below 0 at prediction time count as 0). Tree models are unaffected: a
  monotone transform does not change their splits. `--no-skew-fix` turns it off.
- **D-3b Limits on inputs.** For algorithms that declare `needs_scaling`, a numeric value
  MUST stay within the 1st to 99th percentile of the training column, extended on both
  sides by that range's own width; a value outside is moved to the limit, in training rows
  too. A column whose 1st and 99th percentile are equal is limited to its training minimum
  and maximum. The limits apply after D-3a and imputation and before scaling, and to the
  columns of F-11 and F-13. Dates are not limited. Tree models are unaffected.
- **D-3c Limits on predictions.** A regression prediction of the same algorithms MUST stay
  within the training target's range, extended on both sides by half of it, in the
  target's own units (after a log target is undone, section Y). `--no-limits`, or
  `{"limits": False}` in `feature_engineering`, turns D-3b and D-3c off. Models saved
  before these rules keep predicting as they did.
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
  section F and D-3a to D-3c off) or a dict of overrides with the keys `split`, `id_groups`,
  `ordinal`, `years`, `sums`, `skew`, `limits`, `arithmetic`, `target_encoding`, `group_stats`
  (booleans; the last three also `"trees"` / `"scaled"`, F-14) and `ordinal_skip` (columns). Defaults: all on
  except `sums` and F-11..F-13. A group given explicitly in the dict is never changed by F-10.
- **F-10 Feature check.** `auto_train` (`--algorithm auto`) first finds which of the groups
  `ordinal`, `years`, `sums` and those of F-11..F-13 produce features on the data. Each one is switched away from
  its default, one at a time, and scored on the same validation folds with a tree reference
  model (`lightgbm`, else `xgboost`, `hist_gradient_boosting`, `random_forest`) and a linear
  one (`ridge` / `logistic_regression`) at default settings. The switch is kept when the
  average relative change of the two scores is an improvement. Every later fit (comparison,
  tuning, ensemble, refit) uses the result, recorded in `info()["feature_check"]` and
  printed by `mw train`. Data where no group applies costs nothing extra.
  `feature_check=False` (`--no-feature-check`) uses the defaults.
- **F-11 Arithmetic pairs** (`arithmetic`, after TabPrep). Among the numeric columns with
  more than 2 distinct values, the 10 with the strongest rank correlation to the target
  are paired; a + b, a − b, b − a, a × b, a / b and b / a are scored the same way (on at
  most 20,000 sampled training rows; multi-class uses one-vs-rest columns), and a new
  column is kept only if it beats both parents. At most 20 are kept, best gain first.
  Division by zero and gaps give missing values, filled with the training median.
- **F-12 Target encoding** (`target_encoding`). Each category column, and each pair among
  the 5 with the most levels (2 to 1,000 levels), is replaced by the average target of its
  rows (one column per class for multi-class), with scikit-learn's TargetEncoder. During
  fitting every row's value comes from the other 4 of 5 internal folds (cross-fitting), so
  a row's own label never leaks into its feature; prediction uses all training rows.
  Unseen categories get the overall average. Not for multi-label targets.
- **F-13 Group deviations** (`group_stats`). For the 3 category columns with the fewest
  levels (2 to 100) and the 5 numeric columns most related to the target: value minus the
  training mean of its category (overall mean for an unseen category).
- **F-14 Scope and check.** F-11..F-13 are built in preprocessing (D-3), from the labels of
  the rows a fit receives, so cross-validation folds stay honest. Off by default; `True`,
  `False`, `"trees"` (models without scaling) or `"scaled"` (linear, kernel and neural
  models). Linear models get a signed log and standardisation of the new columns. F-10
  tries each group that can apply (two numeric columns; a category column; both) and
  decides **per kind of model**: a group is kept for trees if the tree reference improved
  and for scaled models if the linear reference improved. `--features GROUPS` forces
  groups on for every model.
- **F-15 Columns by formula** (`formulas`, `mw train --formula "NAME = EXPRESSION"`, repeatable). Column names
  (in backticks if they hold other signs), numbers, `+ - * /`, `**` with a number up to 4, comparisons (also with a
  quoted text), `and`, `or`, `not`, `log`, `sqrt`, `abs`, `min`, `max`; the difference of two dates is in days.
  Parsed against this list, never run as code. Division by zero, logs of negative numbers and gaps give missing
  values. The formula is part of the model, so prediction data needs only the original columns.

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
  Serve, Data), scikit-learn, pandas, NumPy, SciPy, and the neural tabular models of
  section M (PyTorch, `tabicl`, `tabm`). pip's default PyTorch on Linux is the CUDA
  build; a CPU-only machine can install it from the PyTorch CPU index first.
- **I-2** Extras:
  | Extra | Adds |
  |---|---|
  | `boosting` | xgboost, lightgbm, catboost (the Linux wheels of xgboost and catboost already contain CUDA support) |
  | `gpu` | `boosting`, plus `cuml-cu12>=25.10` on Linux x86_64/aarch64 (GPU scikit-learn equivalents); see I-6 |
  | `neural` | nothing since section M put PyTorch in the core; kept so old commands work |
  | `text` | `sentence-transformers`, `transformers`, `torch` (section N). pip's default `torch` on Linux is the CUDA build; a CPU-only machine can install `torch` from the PyTorch CPU index first |
  | `rag` | section Q: `sentence-transformers`, `transformers`, `faiss-cpu`, `pypdf`, `python-docx`, `anthropic`, `openai` |
  | `mcp` | section P: the MCP Python SDK (`mcp` 2.x) |
  | `finetune` | section FT: `trl`, `peft`, `datasets`, `bitsandbytes` (Python 3.11+; installs nothing on 3.10) |
  | `visual` | Q-30: `rag`, plus `colpali-engine` (ColPali-family models) and `pypdfium2` (PDF page rendering). ColBERT (Q-25) needs only `rag` |
  | `all` | `boosting`, `explain`, `text`, `rag`, `tracing`, `mcp`, `finetune`: everything except `gpu` (I-6) and `visual` (slow without a GPU; install `".[all,visual]"`) |
- **I-3** `python -m medley_waters doctor` prints the detected hardware, the
  installed backends, and the exact `pip install` command that would enable the
  missing GPU backends for this machine.
  On Linux, when an NVIDIA card is on the PCI bus but no driver is loaded, the hint
  says to install the driver instead.
- **I-4** A missing optional dependency MUST never break `import medley_waters`.
  The algorithm shows `available: false`, and training it raises an error that
  contains the install command.
- **I-5** Every extra, `all` included, MUST install with plain `pip install` on every
  supported Python (3.10 to 3.13), with no extra package index and no GPU driver.
- **I-6** cuML. `cuml-cu12` releases before 25.10 are placeholder packages on PyPI
  that download the real wheel from pypi.nvidia.com at install time and have no
  Python 3.13 wheels, so a resolver that backtracks to them fails. The `gpu` extra
  therefore requires `cuml-cu12>=25.10` (real PyPI wheels for 3.10 to 3.13+) and only
  on Linux x86_64/aarch64. `all` leaves `gpu` out, because cuML pulls several GB of
  CUDA libraries that only help on an NVIDIA machine; such a machine installs
  `".[all,gpu]"`. Without cuML, the scikit-learn models run on the CPU (H-4, I-4).

## 4a. Continuous integration (CI)

- **CI-1** GitHub Actions (`.github/workflows/tests.yml`) runs the whole test suite on
  Windows and Linux, Python 3.13. It runs only when started by hand: the repository is
  private, so Actions minutes are metered (about $0.40 per run for both systems, measured
  2026-12-08). Start it before merging a pull request that touches training, Ray or file
  handling: Actions tab > "tests" > "Run workflow" (pick the branch), or
  `gh workflow run tests.yml --ref <branch>`. The runners have no GPU, so CI covers the
  CPU paths only; GPU paths (H-*, I-6) are still checked by hand. Each system runs three
  jobs side by side, with the test files a-e, f-l and m-z by first letter: together every file.
- **CI-2** Tests that download models from Hugging Face carry the pytest marker
  `network`. A run skips them (`pytest -m "not network"`) unless started with the
  `network` option, which also keeps the Hugging Face cache between runs. A test that
  needs a download MUST carry the marker; every other test MUST run offline.
- **CI-3** CI installs PyTorch from the PyTorch CPU index first, then
  `pip install -e ".[all,dev]"`, so it also checks that every CPU extra installs (I-5).
- **CI-4** Run the same subset locally with `pytest -m "not network"`.
- **CI-5** Each test module starts from a fresh Ray: `tests/conftest.py` shuts Ray down
  after every module, so Serve replicas, jobs or actors left by one module never hold the
  CPUs a later module needs (a Ray Data job waits for free CPUs forever).

## 5. Registry and plugins (R)

- **R-1** An algorithm is one `AlgorithmSpec`: `name`, `paradigm`, `family`,
  `description`, `builder`, `default_params`, `search_space`, `requires`, `tags`,
  plus the capability flags `needs_scaling`, `accepts_sparse`, `distributed`,
  `native_multilabel`, `gpu`.
- **R-2** `(paradigm, name)` is unique.
- **R-3** External packs register through the entry-point group
  `medley_waters.algorithms`, whose hook receives the registry. Clustering ships this
  way; RAG is a pipeline with its own module (section Q).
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
  for all three. Binary also reports `f1`: the F1 of the second class (e.g. `1`, `True`,
  `yes`), the "F1 score" of most competitions. `--metric f1` (and `--tune-threshold f1`)
  select on it; on a multi-class or multi-label target it MUST be refused before training.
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
- **T-6** Training works the same on Windows, Linux and macOS. Ray Tune's own
  experiment-state snapshot must not fail because a file is still held open by Ray's
  background copy or a virus scanner (seen on Windows as `PermissionError [Errno 13]`
  in `driver_artifacts`): the snapshot waits for the previous copy and retries on a
  transient lock. Ray's temp folder can be moved with the `RAY_TMPDIR` environment
  variable.
- **T-7 Search.** `TuneOptions.search` (CLI `--search`) picks how `--tune N` chooses
  settings: `tpe` (Optuna's Tree-structured Parzen Estimator, which models which regions
  of the space scored well in the finished trials) or `random` (independent samples).
  `auto` (default) is `tpe` when Optuna is installed (it is a core dependency), else
  `random`. Both MUST evaluate a seed configuration first: each searched setting at the
  algorithm's default when the default lies in the searched range, else the middle of
  the range (geometric middle on a log scale) or the first choice. So a search never
  ends worse than the defaults it started from.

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
- **V-5 Final model.** After validation, the chosen configuration is refit on all rows
  (`final="refit"`, the default), unless `final="bag"` (V-6).
- **V-6 Fold-model averaging.** `final="bag"` (CLI `--final bag`) keeps the k models
  cross-validation trained, one per fold, and averages their predictions (probabilities
  for classification) instead of refitting. No refit runs; prediction costs k models.
  In `auto_train` every candidate keeps its fold models and an ensemble combines them
  without refitting. It needs cross-validation: with a holdout the model is refit and
  `info()["validation"]` says why. `info()["validation"]["final"]` records which was used.
- **V-7 Validation by time.** `times` (`--time-col COL`; a column name or an array of dates or
  numbers) orders the rows. They are cut into N + 1 blocks of about equal size; test i trains
  on blocks 1..i and scores block i + 1, so no model sees rows later than, or from the same
  moment as, those it is tested on. With a holdout the latest `validation_size` rows
  validate. A date that is missing or unreadable, too few different moments, or a part with
  one class only is an error that says what to do. The first block is never tested: its
  out-of-fold rows are NaN and count nowhere (metrics, ensembling, thresholds). `info()
  ["validation"]` holds `ordered_by` and `latest`, the scores of the last test alone, which
  the CLI prints. A class that first appears in a tested block counts as an error of that
  model. The time column stays a feature unless dropped; `--drop` with the same column still
  orders by it. `times` with `groups` or `validation_data`, or on the distributed tier, is
  an error. `final="bag"` falls back to a refit, because the first fold models saw few rows.
  Splits a model makes inside its own training rows (early stopping, F-12) stay random.

## 7a-2. Data check (DC)

A table can make a model look better than it will be in use. The check looks for the
reasons that leave a measurable trace. Code: `medley_waters.data.checks`; guide:
`docs/data-check-how-it-works.md`.

- **DC-1 Interface.** `mw.check_data(df, target, task="auto", new_data=None, ...)` returns
  `rows`, `columns`, `target`, `task`, `findings` and `options`. A finding has a `kind`, a
  `level` (`warning` or `note`), `columns`, a `message`, a `question` for the user, the
  `mw train` `option` that deals with it, and its `evidence`. `options` joins the options of
  all warnings (the careful choice). The check never changes data, and needs neither Ray nor
  a language model. Tables above 10,000 rows are sampled for the tests that train models.
- **DC-2 Leaks.** Each column alone predicts the target out of fold (R2 on ranks, or the
  Gini score 2 x AUC - 1). A warning: a strength of at least 0.98; or at least 0.70 with a
  step down of 0.30 to the other columns; or values that are at least 99% pure and cover 40%
  of a class while the other columns have none. A note: the strongest column reaches 0.50 and
  leads by 0.35, or a quick model on all columns reaches 0.98. For free text, dates and
  columns with very many values only whether the cell is filled in counts.
- **DC-3 Formulas.** A numeric target that is an exact sum or product of other columns (95%
  of the rows) is a warning. With several columns no option is given: the user decides.
- **DC-4 Groups.** For columns that may name a person or thing, the same test rows are
  predicted twice with equally many training rows: by a model that saw other rows of their
  groups, and by one that did not. A warning needs a difference of at least 0.02 and 3
  standard errors, counted by group. Option: `group_col`.
- **DC-5 Time.** The same for date columns, with rows of the same period against earlier rows
  only. Option: `time_col`, which wins over `group_col` in `options`.
- **DC-6 Simple checks.** Columns that count the rows, constant columns, exact copies of rows
  beyond what chance explains, classes with fewer rows than folds, rows without an answer.
  With `new_data` (a sample of the rows to predict): columns that are absent or empty there
  are warnings, and groups or dates that are not new there turn DC-4 and DC-5 into notes.
- **DC-7 Command line.** `mw check DATA --target COL [--new-data FILE] [--json]` prints the
  findings and the careful `mw train` command. `mw train` runs the check on in-memory tables
  with one single-label target, prints the warnings, stores the result under `data_check` in
  `report.json`, and changes nothing else; if the check fails, training goes on. `--no-check`
  skips it. A way to validate that the user has chosen is not questioned.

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

## 7g. Text (N)

Free-text columns (D-2) get two optional upgrades over TF-IDF. Both need the `text` extra
(I-2). Without it, and on data with no free-text column, everything runs exactly as before.

- **N-1 Representations.** `text_features` (`--text-features`) is `tfidf` (D-3),
  `embeddings` (a pretrained sentence-embedding model turns each text into one dense,
  L2-normalised vector; standard-scaled for `needs_scaling` algorithms) or `both` (the
  two side by side). `embedding_model` (`--embedding-model`, env `MW_EMBEDDING_MODEL`)
  names any Hugging Face sentence-transformers model; default `BAAI/bge-small-en-v1.5`
  (384 dimensions, fast on a CPU). `auto` (default) means `tfidf` for `train` and the
  check of N-2 for `auto_train`. Asking for `embeddings` or `both` without the extra MUST
  fail with the install command.
- **N-2 Text check.** `auto_train` with `text_features="auto"`, a free-text column (id
  columns aside) and the extra installed scores `both` and `embeddings` against `tfidf`
  on the same folds with the reference models of F-10 (one tree model, one linear). The
  variant with the largest average relative gain is kept if that gain is positive;
  otherwise TF-IDF stays. Every later fit (comparison, tuning, ensemble, refit) uses the
  result. Without a text column nothing extra is trained. The report (scores, gains,
  choice) is `info()["text_check"]` and `mw train` prints one line about it.
- **N-3 Encode once.** The embedding model is pretrained and never fitted on the data, so
  a text's vector depends only on the text. The driver encodes every training text once,
  with all its threads, and ships the vectors to the Ray workers through the object
  store; folds, trials and refits reuse them. New texts (prediction, serving) are encoded
  when they arrive.
- **N-4 Persistence.** A saved model stores the embedding model's name, not its weights:
  they load from the Hugging Face cache (downloaded once) the first time the model
  transforms data, on a GPU when the process has one (H-2).
- **N-5 Visibility.** `info()["text_features"]` says how text became features
  (`{"features": "both", "model": ...}`, or the fine-tuned model of N-6); `None` when
  the data has no free-text column.
- **N-6 Fine-tuned language model.** `text_transformer` (classification and regression,
  every task of section C) fine-tunes a pretrained encoder (default `distilroberta-base`,
  any Hugging Face name via `model_name` / `MW_TEXT_MODEL`) end to end: linear warm-up
  and decay, AdamW, 2 epochs, sequences cut at 128 tokens. Each row becomes one string:
  a single input column as is, several as `col: value | col: value` with free-text
  columns first and missing values left out, so keywords and categories reach the model
  too. Id columns (D-8) are left out. It is **opt-in**: `auto_train(text_model=True or
  NAME)` / `mw train --text-model [NAME]` adds it to the candidates, where it competes on
  the same folds, may join the ensemble (E), and is kept only if it wins (E-3). Without
  that flag the shortlist is unchanged. `--algorithm text_transformer` trains it alone.
- **N-7 Hardware.** It uses a GPU when the trial has one (H-2, H-3), with bf16 or fp16
  mixed precision, and falls back to the CPU (H-4). Because it is heavy, its trials and
  refits ask Ray for every CPU of a node (`AlgorithmSpec.whole_node`) and use them all as
  threads. Refit tasks of every algorithm (single winner and ensemble members) request a
  GPU when the trials had one.
- **N-8 Persistence.** The fine-tuned weights and tokenizer are saved inside the model,
  so prediction and serving need no download; they load on a GPU only where one is
  available (S-3).
- **N-9 Distributed tier.** Neither embeddings nor the language model run on the
  distributed tier yet; text there stays TF-IDF.

## 7h. Neural tabular models (M)

Two neural models join every regression and classification task (every task of section
C). They are part of the core install (I-1) and compete in auto mode by default.

- **M-1 Algorithms.** `tabicl` and `tabm`, family `neural`, registered for both
  paradigms. Both take the dense, scaled features of D-3 (one-hot categories, TF-IDF
  reduced by SVD), use a GPU when the trial has one (H-2, H-3) and fall back to the CPU
  (H-4). Their trials and refits use every CPU of a node (`whole_node`, N-7).
- **M-2 TabICL.** TabICL v2 (Inria; code and weights BSD-3-Clause) is a pretrained
  tabular foundation model: `fit` keeps the training rows as context and prediction is
  one forward pass, with no training and nothing to tune (`tunable: false`). It uses 4
  ensemble views on a CPU and 8 on a GPU (`n_estimators` overrides). Above 10 classes it
  uses TabICL's many-class mode; multi-label is one model per label (C-2). The
  checkpoint downloads once from Hugging Face. Chosen over TabPFN, whose weights since
  v2.5 are non-commercial and gated.
- **M-3 TabM.** TabM (Apache-2.0) is one network holding `k = 32` MLPs that share most
  weights, all trained at once, each on its own loss; the prediction is their average.
  Defaults: 3 blocks, width 256 on a CPU and 512 on a GPU, dropout 0.1, AdamW (learning
  rate 2e-3, weight decay 3e-4), batch 256 (larger above 50k rows). 15% of the training
  rows are held out for early stopping (patience 16 epochs, at most 200) on the averaged
  prediction's loss, and the best epoch's weights are kept. Each fit stops after a time
  budget (`time_limit`, default 5 minutes on a CPU, 30 on a GPU) so a CPU run stays
  bounded. Multi-label is native. Learning rate, weight decay, dropout, depth and width
  are tunable (`--tune N`).
- **M-4 Auto mode.** `auto_train(neural=...)` / `mw train --neural auto|on|off`
  (default: env `MW_NEURAL`, else `auto`). `auto` adds each model when the data has at
  most its row limit: TabICL 3,000 rows on a CPU and 100,000 with a GPU; TabM 20,000 on
  a CPU and 1,000,000 with a GPU (`MW_NEURAL_MAX_ROWS="tabicl=N,tabm=N"` overrides). A
  model left out appears in the leaderboard with the reason. `on` adds both whatever the
  size; `off` never. They compete on the same folds as every candidate (V-2), can join
  the ensemble (E) and are kept only if they win (E-3), so on data where they do not
  help the result is unchanged. With `--candidates` only the named algorithms run.
  The distributed tier does not use them.
- **M-5 Persistence.** TabM saves its weights inside the model. TabICL saves its
  training context and reloads the pretrained weights from the local Hugging Face cache
  (downloaded once), so a saved model stays small. Both load on a GPU only where one is
  available (S-3).

- **M-6 TabICL context cache.** TabICL keeps a cache of its training context, built at
  the first prediction (about the cost of one prediction) and never saved (rebuilt after
  loading), so later predictions skip the training rows: measured on a CPU with 3,000
  rows, a 10-row prediction went from 30 s to 0.15 s. `kv_cache="auto"` (default) keeps
  the full key-value cache up to rows × views = 20,000, the smaller representation cache
  up to 80,000, and none above or with more than 10 classes, for which TabICL has none; `"kv"`, `"repr"` or `False` force a choice. With a cache,
  rows are scored in chunks of 500. On a CPU, ensemble views run one at a time
  (`batch_size=1`), which bounds memory: 5,000 rows ran out of 15 GB with all views at
  once, 7,000 rows peaked at 11 GB one at a time. The CPU row limit of M-4 stays 3,000.

## 7i. Retrieval-augmented generation (Q)

RAG answers questions from a user's documents: it finds the passages that matter and has
a language model write an answer that cites them. It is a pipeline, not a trained
estimator, so it lives in `medley_waters.rag` and `mw rag`, outside the algorithm
registry (R). Heavy dependencies are in the `rag` extra (I-2); without it, keyword
search, the `hashing` embedder and the extractive answerer still work.

- **Q-1 Configuration.** Every stage is configurable and every setting has a default
  (`RagConfig`: `documents`, `chunking`, `embedding`, `store`, `retrieval`, `llm`,
  `agent`, `cache`, `indexing`, `contextual`, `citations`, `tracing`). A `config.yaml`
  written before a section existed loads with that section's defaults. Three levels give the same settings: zero config
  (`mw rag index ./docs`, `mw rag ask "..."`), command-line flags, and a full `rag.yaml`
  (`mw rag init` writes one with every default). Flags override the file, which
  overrides the defaults. Unknown sections, settings or values MUST fail with the list
  of valid ones.
- **Q-2 Defaults only.** Auto mode uses the defaults; it does not search over pipeline
  setups. `mw rag eval` (Q-15) is how a user compares setups by hand, and `mw rag study`
  (Q-42 to Q-50) searches over them on request.
- **Q-3 Stored settings.** The index folder keeps the configuration it was built with
  (`config.yaml`) and the document paths as absolute paths, so `ask`, `serve` and a
  later `index` need no flags. Query-time settings (retrieval, LLM, agent, cache) MAY be
  overridden per run; settings that change chunks or vectors (chunking, embedding model)
  MUST NOT be, and say to re-index instead.
- **Q-4 Documents.** Inputs are files, folders (recursive) and globs. Formats: PDF
  (per page), DOCX (headings and tables kept), HTML (scripts and styles dropped),
  Markdown, text, CSV/TSV (one document per `csv_rows_per_doc` rows, as `column: value`
  lines), JSON and JSON Lines (one per record). Unknown extensions and the `exclude`
  patterns (`.git`, `node_modules`, the index itself...) are skipped. A file that fails
  to parse is reported (`failed`) and the rest are indexed. Each chunk keeps its source,
  title, heading, and page/row/item so citations can point at them.
- **Q-5 Chunking.** Sizes are counted in tokens estimated as words plus punctuation (no
  tokenizer download). `recursive` (default, 250 tokens, 25 overlap) splits on
  paragraphs, then lines, sentences, clauses and words, only as far as needed, and packs
  neighbours up to the size with overlap; `fixed` uses word windows; `page` keeps a page
  or row whole unless it is over the size; `none` never splits. No chunk crosses a page
  or row. A chunk MUST NOT exceed `chunk_size` unless a single word does.
- **Q-6 Dense retrieval.** `embedding.model` is any sentence-transformers model (default
  `BAAI/bge-small-en-v1.5`, with the query instruction that family expects),
  `openai:<model>`, or `hashing` (no model; lexical). Vectors are L2-normalised and
  searched exactly by inner product, with FAISS when installed and NumPy otherwise.
  Embedding, reranking and a local LLM use a GPU when the process has one, under the
  device policy of H-2 (`--device`, `MW_DEVICE`).
- **Q-7 Keyword retrieval.** BM25 (Okapi, k1 = 1.5, b = 0.75) on lower-cased word
  tokens, on by default (`--no-bm25`). At least one of BM25 and dense MUST be on.
- **Q-8 Ray indexing.** With `indexing.parallel` `on`, or `auto` once a corpus reaches
  `min_files_for_ray` files / `min_chunks_for_ray` chunks, parsing and chunking run as
  Ray tasks over batches of files and embedding runs as a Ray Data actor pool, one model
  per actor, with one GPU per actor when the cluster has GPUs. Results MUST be the same
  as the in-process path.
- **Q-9 Incremental indexing.** Re-indexing reads a file only when its size or
  modification time changed, and re-parses it only when its content hash changed.
  Unchanged documents keep their chunks, and any chunk whose text was embedded before
  (same model) reuses its vector. Deleted documents drop out. Changing a setting that
  affects chunks re-chunks everything but still reuses vectors of identical chunk texts.
  The index `fingerprint` (document hashes plus index settings) changes exactly when the
  content does. Every file is written atomically, the manifest last.
- **Q-10 Hybrid search.** Each retriever returns `candidates` (50) chunks; `rrf`
  (default; score = sum of 1/(60 + rank)) or `weighted` (min-max scaled, `dense_weight`)
  fusion merges them; a cross-encoder (`retrieval.reranker`, default
  `cross-encoder/ettin-reranker-17m-v1`, `none` to turn off) rescores the best `rerank_candidates`
  (30) in 0..1, and the best `top_k` (10) go to the LLM. A reranker reads up to 1,024 word pieces when it
  can. The default one was trained to order passages, not to say whether one is relevant; its raw scores
  are shifted by a measured constant, so that `agent.escalate_below` keeps its meaning. The best reranker score is the
  search's `confidence` (None without a reranker).
- **Q-11 Answering modes and LLMs.** `fast` runs one search and one LLM call. `agent` lets
  the LLM loop: it starts from a search on the question, then each turn replies with a
  JSON action, `search` (new query) or `answer`; new passages are numbered on from the
  earlier ones and passages already shown are not repeated. The loop is capped by
  `agent.max_steps` searches (4) and `agent.max_total_tokens` generated tokens (20,000);
  at a cap the LLM is told to answer from what it has. `auto` (default) runs `fast`, and
  escalates to `agent`, seeded with the first search, when the confidence is below
  `agent.escalate_below` (0.35), when the first search finds nothing, or when the LLM
  replies `INSUFFICIENT:`. Answers cite sources inline as `[n]`; the result lists every
  passage given to the LLM with `cited` true/false, plus `mode_used`, `escalated`,
  `escalation_reason`, `steps` (each search, its confidence and new passages) and
  `tokens`. When nothing relevant is found the answer says so instead of guessing.
  LLM providers: `ollama` and `hf` (local, no key), `anthropic` (Claude, default
  `claude-opus-5-5`) and `openai` (or any OpenAI-compatible `base_url`), and
  `extractive` (no LLM: the best matching sentences, with citations). `auto` picks a
  running Ollama server, else Claude or OpenAI when their key is set and `allow_api`
  (`--local-only` turns that off), else a local Hugging Face model
  (`Qwen/Qwen3.5-2B` on a CPU, `Qwen/Qwen3.5-4B` on a GPU, Q-35), else extractive. Agent
  mode needs a generative LLM; with `extractive` it answers from the best passages and
  says so. The agent's searches are native tool calls when the model supports them
  (Q-36).
- **Q-12 Answer cache.** On by default: the same question (normalised for case, spaces
  and end punctuation) with the same settings and LLM on the same index fingerprint
  returns the stored answer, marked `cached: "exact"`. Opt-in semantic cache
  (`--semantic-cache`) reuses the answer of a question whose embedding has cosine >=
  `semantic_threshold` (0.95). Answers cached for other fingerprints are dropped when an
  index opens, so changed documents MUST never return stale answers.
- **Q-13 Memory.** Short-term conversation memory is on by default: the last
  `memory_turns` (6) exchanges of a `session` are shown to the LLM, and a question that
  looks like a follow-up (a pronoun or reference, or four words or fewer) is first
  rewritten into a standalone question, which is what is searched and cached.
  `mw rag forget` clears a session. Opt-in long-term memory recalls the most similar
  exchanges of other sessions as background notes, never as citable sources. Memory and
  cache live in `cache.sqlite` in the index folder.
- **Q-14 Portability.** Paths, file writes (temporary file then `os.replace`, retried
  briefly when Windows holds a file) and SQLite storage MUST work the same on Windows,
  macOS and Linux.
- **Q-15 Evaluation.** `mw rag eval` generates test questions from a sample of chunks
  spread across documents (by the LLM; with `extractive`, a sentence of the chunk), saves
  them in `eval_questions.jsonl` and reuses them until the fingerprint changes. It
  reports `recall@1`, `recall@k`, MRR and document recall@k, and with a generative LLM
  `faithfulness` (share of the answer's claims that an LLM judge finds supported by its
  sources) and `answered`. `--min-recall` and `--min-faithfulness` make it a check: the
  command exits with code 2 when a score is below its bar.
- **Q-16 Serving.** `mw rag serve` deploys the index on Ray Serve. `GET /<name>` returns
  the index info; `POST /<name>` takes `{"question", "mode", "session", "top_k",
  "use_cache"}` and returns the result of Q-11, or `{"search": "..."}` for passages
  only. Bad input returns a JSON error (S-4). A replica requests a GPU only when the
  cluster has one.
- **Q-17 Not yet built.** Chroma as a vector store. It gets numbered rules before it is
  built. Out of scope: HyDE and Graph-RAG (decided 2026-12-07: the agent mode of Q-11
  covers multi-hop questions by searching again with names found in earlier results);
  multi-query expansion, RL-trained search agents (Search-R1 style), late chunking and
  trained stopping controllers (decided 2026-12-09 after a research check: independent
  re-tests found no gain after reranking, gains only against weak baselines, mixed
  results, or a training run per pipeline; see `docs/agentic-rag-how-it-works.md`). The
  README roadmap lists further options (parent-child chunks, SPLADE, metadata filters,
  deep research, a prompt-injection guard, per-user access control).
- **Q-18 Tracing.** On by default (`tracing.enabled`): every `ask` writes one trace,
  `<index>/traces/<id>.json` (id = time + random hex, no `:` so it is a valid Windows
  file name), and returns its `trace_id`. A trace is a tree of spans with a kind
  (`chain`, `retriever`, `generation`, `agent`, `evaluator`, `event`, `span`), start,
  seconds and attributes. It MUST record the cache lookup, the follow-up rewrite, every
  search (with child spans `dense`, `bm25`, `fuse` and `rerank`, each with its top
  candidates and scores), every LLM call (purpose, provider, model, system prompt,
  messages, reply, input and output tokens), the agent's decisions and escalations, and
  the checks of Q-22 and Q-23. Text longer than `tracing.max_text_chars` (4,000) is cut.
  Only the newest `tracing.keep` (200) traces are kept. Saving or exporting a trace MUST
  NOT make an answer fail. `mw rag trace [ID]` prints the tree (`--full` adds prompts,
  replies and score lists; `--list`; `--json`). `tracing.export` `otel` sends the spans to
  an OpenTelemetry collector configured by the standard `OTEL_EXPORTER_OTLP_*`
  variables, `langfuse` to Langfuse's OTLP endpoint (`LANGFUSE_HOST`,
  `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`); LLM spans carry the GenAI attributes
  (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`)
  and `langfuse.observation.type`. Export needs the `tracing` extra; local traces need
  nothing. Evaluation runs are not traced.
- **Q-19 Evaluation metrics.** Generated test questions carry a reference answer.
  Besides the retrieval metrics of Q-15, `mw rag eval` runs each question through the
  configured `ask` pipeline (no cache, no memory) and an LLM judge scores:
  `context_precision` (average precision of the judge's relevant/not labels over the
  passages, in rank order), `context_recall` (share of the reference answer's sentences
  supported by the passages), `faithfulness` (share of the answer's sentences supported
  by the passages), `answer_relevance` (mean cosine similarity between the question and
  three questions the judge writes for the answer; 0 for a refusal) and `correctness`
  (judge score 1-5 against the reference, scaled to 0..1). It also reports `answered`,
  `citation_support` (when Q-23 is on) and the pipeline's cost per answer (seconds, LLM
  calls, input and output tokens; judge calls apart). `--metrics` picks a subset,
  `--question-file` reuses another index's questions, and an unknown metric MUST fail
  with the list of valid ones.
- **Q-20 Comparing runs.** Every eval run is saved as `<index>/evals/<name>.json`
  (`--name`, default `run-<time>`) with its settings (retrieval, LLM, agent, citations
  and the index signature). `mw rag compare A B` shows each metric for A and B and the
  difference, the cost per answer, per-question wins/losses/ties (by question and source
  chunk), and every setting that differs between the runs.
- **Q-21 Contextual retrieval.** Off by default (`contextual.enabled`, `--contextual`): it
  costs one LLM call per chunk at indexing time. When on, an LLM (the `llm` section's,
  or `contextual.provider`/`model`, `--contextual-llm`) reads the document (a window of
  `max_doc_tokens`, 6,000, around the chunk that always keeps the opening) and the
  chunk, with the prompt published with the technique, and writes a context of at most
  `max_context_tokens` (120). The context is stored in the chunk's `meta.context` and
  put in front of the chunk for BM25, the embedder and the reranker; the answering LLM
  reads the bare chunk. CSV/TSV rows are skipped (`skip_rows`). Contexts are cached in
  `contexts.json`, keyed by LLM, document content and chunk, so re-indexing only writes
  contexts for new or changed chunks; vectors are reused by the exact embedded text. The
  contextual settings are part of the index signature (Q-3, Q-9) only when on, so older
  indexes keep theirs. With Claude the document is a cached prompt prefix.
- **Q-22 Corrective RAG.** Off by default (`agent.corrective`, `--corrective`). When on:
  the LLM grades the passages of each search and only those it judges relevant reach
  the answer (in fast mode) or the agent (in agent mode, with a note of how many were
  left out); when no passage of the first search is relevant it writes a new query and
  searches again, up to `agent.max_corrections` (1) times, and then auto mode escalates
  to the agent while fast mode answers that nothing was found; the reranker-confidence
  escalation of Q-11 is replaced by the grading. After answering, the answer is checked
  as in Q-23, and when sentences are flagged the LLM rewrites the answer keeping only
  what the sources support, up to `max_corrections` times; a rewrite with more flagged
  sentences than the original is rejected. The result carries `correction` (passages
  graded and dropped, new queries) and `repairs` (the answer before, the flagged
  sentences).
- **Q-23 Sentence-level citations.** Off by default (`citations.verify`, `--verify`; on
  whenever Q-22 is). The answer is split into sentences, each keeping the `[n]`
  citations that follow it (`[1, 2]` and `[1][2]` both count). Sentences of fewer than
  three words and "not found" replies are not checked. Each claim is checked against
  the sources it cites, or against all sources when it cites none, by the LLM
  (`citations.verifier: llm`, one call for up to 12 sentences) or a local NLI
  cross-encoder (`nli`, default `cross-encoder/nli-deberta-v3-xsmall`, entailment >=
  `nli_threshold` 0.5, the passage read in windows of three sentences). Status:
  `supported`, `unsupported` (also for a citation of a source that was not given) or
  `uncited` (with `supported_by_any`). The result carries `claims` and `verification`
  (counts and `supported_share`); `mw rag ask` prints unsupported sentences.
- **Q-24 LLM reranking.** `retrieval.reranker` may be `llm` (= `llm:listwise`) or
  `llm:pointwise`: the answering LLM reranks the best `llm_rerank_candidates` (20) fused
  passages, each shown up to `llm_rerank_chars` (1,000). Listwise ranks windows of
  `llm_rerank_window` (10) passages, sliding from the end of the list to the start by
  half a window, and a passage the reply leaves out keeps its place; its scores are
  positions, not probabilities, so the search's `confidence` is None. Pointwise asks for
  a 0-10 score per passage (one call each), which /10 is the score and the confidence.
  An invalid style MUST fail with the valid ones. An LLM reranker needs a generative LLM.

- **Q-25 Late interaction.** ColBERT (Q-26..Q-29) and ColPali (Q-30..Q-33) keep one
  vector per token or image patch instead of one per chunk, and score an item by MaxSim:
  for each query vector, the highest dot product with any of the item's vectors, summed
  over the query vectors. Both are off by default and store their vectors in a
  `MultiVectorStore`: all vectors of all items stacked in one float16 matrix plus an
  offsets array, files named `<kind>-<fingerprint>_tokens.npy` / `_offsets.npy` and
  listed in the manifest's `stores`, so a new content version gets new files and a
  reader that has the old ones memory-mapped (Windows locks them) never blocks a
  re-index; files of older versions are deleted when they are no longer locked. Exact
  MaxSim MUST equal the brute-force formula (within float16 rounding); an item with no
  vectors never ranks.
- **Q-26 ColBERT encoder.** `colbert.model` is any ColBERT checkpoint in the PyLate
  layout (`modules.json`, `config_sentence_transformers.json`, `N_Dense` projection
  layers, residual ones included) or the Stanford layout (`artifact.metadata`,
  `linear.weight`); the default is `answerdotai/answerai-colbert-small-v1` (33M
  parameters, 96 dimensions). The encoder runs on `transformers` alone and MUST give the
  same vectors as PyLate: the query or document marker right after `[CLS]`; queries
  padded with `[MASK]` to `query_length` (default the checkpoint's) and every padded
  vector kept when the checkpoint uses query expansion; punctuation tokens dropped from
  documents; vectors L2-normalised. A chunk longer than `document_length` is encoded in
  consecutive windows and all their vectors are kept (instead of being truncated). A
  model without a projection layer MUST fail with the names of ColBERT checkpoints.
- **Q-27 ColBERT indexing.** `colbert.enabled` (`mw rag index --colbert`,
  `--colbert-model`) stores the token vectors of every chunk (of `search_text`, so a
  contextual context is included). It is incremental like Q-9: a chunk whose text was
  encoded before with the same model and window reuses its vectors. Encoding follows the
  Ray rule of Q-8 (a Ray Data actor pool from `min_chunks_for_ray` chunks), with the same
  result as in process. The model and window are part of the index signature only when
  on. When the store has more than `exact_max_tokens` (2,000,000) vectors, or
  `colbert.search` is `centroid`, k-means centroids (2^floor(log2(16 sqrt(n))), as in
  PLAID) and each vector's nearest centroid are stored too.
- **Q-28 ColBERT search and reranking.** When the index has ColBERT vectors,
  `retrieval.colbert` (default true; `--no-colbert` per run) adds a third list of
  `candidates` chunks to the fusion of Q-10 (`colbert_weight` for weighted fusion).
  `colbert.search`: `exact` scores every chunk; `centroid` first takes the chunks owning
  a vector in the `nprobe` (4) nearest centroids of any query vector, ranks them by
  MaxSim on centroids, and scores the best `centroid_candidates` (256) exactly; `auto`
  uses centroid search when the centroids exist. `retrieval.reranker: colbert` (or
  `colbert:<model>`) rescores the fused candidates by MaxSim, with the stored vectors
  when the index has them for that model, else by encoding the candidates. MaxSim sums
  are not probabilities, so a ColBERT reranker gives no `confidence` (auto mode then
  relies on the LLM, as with `llm:listwise`). Each ColBERT search is a `colbert` span
  in the trace (Q-18).
- **Q-29 What ColBERT costs.** Index size grows by about (tokens per chunk) x
  (dimensions) x 2 bytes per chunk; `mw rag index` and `mw rag info` report the token
  count. The benchmark of Q-34 reports size and query time next to quality.
- **Q-30 ColPali pages.** `visual.enabled` (`mw rag index --visual`, `--visual-model`;
  the `visual` extra) renders every PDF page (pypdfium2, `dpi` 110) and takes every
  image file (`visual.extensions`: .pdf .png .jpg .jpeg .webp) as a page, scales it to
  at most `max_image_side` (1536) pixels, stores it as JPEG in `<index>/pages/`, keeps
  the PDF's text layer, and embeds the image with a ColPali-family model (one vector per
  patch). `visual.model` `auto` resolves when indexing to `vidore/colqwen2.5-v0.2` with a
  GPU and `ModernVBERT/colmodernvbert` without, and the resolved name is stored. The
  model class is chosen from the name (colqwen2.5, colqwen2, colqwen3, colqwen3.5,
  colpali, colsmol/colidefics, modernvbert, colgemma); another name MUST fail with that
  list. A file that cannot be rendered is reported in `failed`, like Q-4.
- **Q-31 Sources.** `retrieval.source` (`--source`): `text` (chunks, Q-10), `pages`
  (the `page_top_k` (3) best pages by MaxSim; with `pages` alone, `--top-k` and the MCP
  `top_k` set this number), or `both` (the text results followed by
  the page results); `auto` (default) is `both` when the index has pages and `text`
  otherwise. Asking for pages from an index without them MUST fail with a hint to
  index with `--visual`. Pages are not fused or reranked with chunks (different units).
  A page result has `kind: "page"`, its `page`, `image` (absolute path) and its text
  layer as `text`; page search is a `pages` span in the trace. In `mw rag eval`, a page
  result counts as finding a question's source chunk when it is that chunk's page.
- **Q-32 Answers from pages.** Message content may be a list of text and image blocks;
  each provider sends images in its own format (base64 for Claude and OpenAI, `images`
  for Ollama, PIL images for a local model). When the sources include pages, the answer
  (and the agent loop, when the source includes pages) is written by the vision model:
  `llm.vision_model` (`--vision-model`) for the provider when set; else the answering
  LLM when it can see images (Claude, OpenAI's own API, an Ollama model with the
  `vision` capability); else, for a local Hugging Face LLM, `Qwen/Qwen3-VL-2B-Instruct`
  on a CPU or `-4B-` on a GPU. Each page is shown as `[n] (file, page p)` followed by its
  image. Without a vision model the pages' text layer is used and the result says so in
  `note`; images MUST never be sent to a model that cannot see them. The result carries
  `pages_read_as` (`images` or `text`) and `vision_llm`. Grading, citation checks and
  the extractive answerer read the text layer.
- **Q-33 Incremental pages.** A file whose content hash is unchanged keeps its page
  images and vectors; new or changed files are rendered and embedded (in batches of 64
  pages, so rendered pages do not pile up in memory); images of removed files are
  deleted. Page files count in the index fingerprint (so cached answers are dropped when
  they change). The visual model and rendering settings are part of the index signature
  only when on.
- **Q-34 Benchmark.** `benchmarks/late_interaction.py` runs the real pipeline on public
  data with human relevance labels and reports nDCG@10, recall@1/5/10, MRR@10, seconds
  per query and index size for BM25, dense, hybrid, hybrid + cross-encoder (the default),
  ColBERT alone, in the fusion, as a reranker, and with centroid search, on BEIR SciFact;
  and for text retrieval on the PDFs' text layer against ColPali page images on ViDoRe v3
  (chunks mapped to their page, repeats dropped, so both are scored per page). The
  measured numbers are in `docs/colbert-how-it-works.md` and
  `docs/colpali-how-it-works.md`.

- **Q-35 Local LLM defaults.** The `hf` provider's default is `Qwen/Qwen3.5-2B` on a CPU
  and `Qwen/Qwen3.5-4B` on a GPU, Ollama's `qwen3.5:4b` (else the first model the server
  has). Thinking is turned off (the chat template's `enable_thinking=False`; Ollama
  `think: false`, dropped when the server rejects it), and a reasoning block that a model
  prints anyway (`<think>...</think>`) is removed from every reply. Generation stops at
  the chat template's end-of-turn token. The old defaults stay usable with `--llm
  hf:Qwen/Qwen2.5-1.5B-Instruct`.
- **Q-36 Native tool calls.** `LLM.generate` takes `tools` (name, description, a JSON
  schema of string parameters) and `tool_choice` (`auto` or `none`) and returns
  `Generation.tool_calls` (`id`, `name`, `arguments`). Each provider uses its own
  format: Claude `tools`/`tool_use`/`tool_result` (all results of a turn in one user
  message; Claude's own blocks, thinking included, are sent back unchanged), OpenAI
  `tools`/`tool_calls`/`role: tool`, Ollama `tools`/`tool_calls`/`role: tool` (a model
  that rejects tools falls back to text), and a local model's chat template, whose
  calls are read back from `<tool_call>` text (JSON as in Qwen2.5/Qwen3, or
  `<function=...><parameter=...>` as in Qwen3.5). A model that is not given tools sees
  earlier tool turns as plain text. `agent.protocol` (`--protocol`): `tools`, `json` (the
  JSON replies of Q-11) or `auto` (default: tools when the model supports them and the
  results carry no page images). The agent's tools are `search` and, with
  `agent.exact_search` (default on, `--no-exact-search`), `find_text` (Q-38); the
  answer is a reply without tool calls. Several calls in one turn are all run, each
  counting toward `max_steps`; at a cap the model is called with `tool_choice: none`
  and told to answer. Each step in `steps` names its `tool`; the result has `protocol`;
  tool calls are recorded on the LLM span (Q-18).
- **Q-37 Question splitting at the rerank stage.** Off by default
  (`retrieval.decompose`, `--decompose`). The LLM splits the question into 2 to
  `decompose_max_parts` (3) sub-questions, or keeps it whole when it asks one thing;
  the first-stage search (Q-10) always uses the whole question, and the reranker scores
  each candidate against every sub-question, the candidate's score being the mean.
  The split of a query is cached in the retriever, so the agent's repeated searches do
  not repeat the call. It applies to cross-encoder and ColBERT rerankers, not LLM
  rerankers. The split is a `decompose` span and the rerank span lists the `parts`.
- **Q-38 Exact text.** `Retriever.find_text(text)` (`Rag.find_text`, `mw rag search
  --exact`) returns the chunks whose text contains `text`, ignoring case and runs of
  spaces, ordered by number of occurrences and then by position in the index, excluding
  passages already shown; text shorter than 2 characters finds nothing. Each call is a
  `find-text` span.
- **Q-39 Do you need RAG?** `mode: full` (`--mode full`) skips search and gives the LLM
  every text chunk as numbered sources, before the question (a cached prompt prefix with
  Claude); the result lists only the cited sources and `sources_given`. `Rag.info()` and
  `mw rag info` report `long_context`: the collection's estimated LLM tokens (index
  tokens x 1.3, plus a label per chunk), the provider's limit and whether it `fits`.
  `agent.long_context: auto` (`--long-context auto`) makes auto mode use mode full when
  the collection fits; default `off`. `agent.long_context_tokens` sets the limit;
  without it the limit is 150,000 for Claude, 100,000 for OpenAI, 8,000 for Ollama and a
  local model on a GPU, and 0 (never) for a local model on a CPU. The routing decision is
  a `long-context-route` trace event.
- **Q-40 Sufficient context.** Off by default (`agent.abstain`, `--abstain`). After an
  answer in fast or agent mode, the LLM judges whether its sources contain enough to
  answer the question (`{"sufficient": bool, "missing": "..."}`). In auto mode a fast
  answer judged insufficient escalates to the agent, seeded with the first search, and
  the agent's sources are judged again (the fast judgement is reused, never repeated).
  An answer still judged insufficient is replaced by the not-found reply naming what is
  missing; the result has `abstained: true`, the `draft_answer`, and `sufficiency`. An
  unreadable judgement never causes an abstention. The check is a
  `sufficient-context` span and an abstention an `abstained` event.
- **Q-41 Newer small retrieval models.** `retrieval.reranker` may name a Qwen3-Reranker
  checkpoint (e.g. `Qwen/Qwen3-Reranker-0.6B`): the score is P("yes") from the model's
  last-token logits, with the prompt of its model card, calibrated in 0..1 like a
  cross-encoder. `embedding.model` may be a Qwen3-Embedding checkpoint; queries get the
  instruction prefix its model card gives, passages none. `benchmarks/rag_models.py`
  compares them with the defaults on BEIR SciFact; defaults change only when a model
  wins there by a margin worth its cost (results in `docs/agentic-rag-how-it-works.md`).
  `benchmarks/agentic_rag.py` measures Q-35..Q-40 on HotpotQA and SQuAD 2.0.

`mw rag study DOCUMENTS` finds the setup that finds the most in these documents
(`docs/rag-study-how-it-works.md`):

- **Q-42 Questions know their place.** A test question carries its *evidence*: the text of the
  documents that answers it. A question of a person comes with a `quote`, or with an `answer`, and
  optionally a `source` (the name of the document); code finds the place, ignoring case, spaces and punctuation.
  A short quote or answer is widened to its whole sentence. An answer that is not there word for word may
  stand where at least 60% of its words (rare ones count more) are together in three sentences. A
  place that is missing or not unique is never guessed: the question is left out and reported with the reason.
- **Q-43 Written questions.** With a language model, questions are written about places of about 350
  tokens, spread over the documents and cut at random sentences, so that they fit no passage size
  better than another. The model names the numbers of the sentences that answer its question; the evidence is
  copied by code. Questions that point at the text ("this passage"), copy it, or name no valid sentences are
  thrown away and counted.
- **Q-44 Two halves.** At least 20 questions are needed. With 60 or more from people, half of those are locked
  away; with 20 to 59, all of them are locked and written ones do the comparing; otherwise all questions are divided in halves. No
  document has questions on both sides, unless a third of all questions are about one document.
- **Q-45 Judged by reading.** The passages of a setup are read best first. A question is answered at the passage
  with which half of its evidence (runs of five words, passages of the right document only) has been seen. The
  score is 500 / max(500, tokens read so far), and 0 when that does not happen within the passages that
  the language model gets. Every setup gives it about the same amount of text (`--read`, by
  default what plain `mw rag` gives), so its `top_k` follows from the size of its passages.
- **Q-46 Titles.** `chunking.titles` (`mw rag index --titles`, off by default) puts the title of the document and the
  heading above a chunk in front of it for keyword search, vectors and the reranker. The LLM reads the
  bare chunk, and an index without it keeps its fingerprint.
- **Q-47 What is compared.** Plain `mw rag index`; passages of 125, 250, 500 and 1,000 tokens with keyword search, search by
  meaning and both, without a reranker (always both when most comparing questions are written ones, because their choice of
  words is a habit of the writer); other embedding models, the winner with two more sizes; titles; and rerankers on the best setups of
  the three best sizes. The models are for English or for many languages, after the texts (`--languages`), and `--embedder`
  and `--reranker` add more. In a collection of more than a million tokens, setups are compared on the documents with
  questions and random others up to that size. A setup that fails, or for which there is no time left
  (`--max-hours`), is reported as such.
- **Q-48 The verdict.** The best setup replaces plain only if its gain over plain on the comparing questions
  is more than two standard errors. Then the locked questions are opened once, for both, with 95% intervals from
  2,000 resamples. The one with the better score is delivered. The report says when all locked questions were
  written by a model, when they are fewer than 50, and when earlier studies in neighbouring folders opened some of them.
- **Q-49 The result** is an index over all documents in the folder of the study (`index/`), built with the vectors that the
  study has computed already, next to `report.md`, `report.json`, `questions.jsonl` and `log.jsonl`. The report ends
  with the two `mw rag index` commands that build the plain and the delivered index without a study. The index MUST rank
  passages as the study did.
- **Q-50 In the agent and the MCP server.** `mw agent` offers the study for collections of 50 kB or more
  (recommended answer: no, it takes long), with a file of questions, or with written ones when there is a language model
  that may see the texts. MCP: `rag_study_passages` shows places to write questions about, and `rag_study` runs the study as a
  job with questions of people and of the assistant. Unlike the command, the tool uses no language model of
  its own unless `llm` names one.

## 7j. MCP server (P)

`mw mcp` serves medley-waters over the Model Context Protocol, so an AI agent (Claude
Desktop, Claude Code, Cursor, VS Code...) can search and ask the user's documents and
train, use and explain tabular models. It is a thin layer over the CLI and the Python
API: it adds no modelling of its own. Code: `medley_waters.mcp_server`; the `mcp` extra
(MCP Python SDK 2.x).

- **P-1 Tools.** The server exposes `workspace_info`; the RAG tools `rag_search` (passages
  only, no LLM), `rag_ask` (the pipeline's own cited answer, with the options of
  Q-11..Q-24: mode, corrective, verify/verifier, reranker, LLM, local-only, session),
  `rag_index_info` and `rag_index` (with `colbert`, `visual` and their model options,
  Q-27, Q-30; `rag_search` and `rag_ask` take `source` and `colbert`, `rag_ask` also
  `vision_model`, mode `full`, `decompose` and `abstain` (Q-37..Q-40), and page results
  carry the path of their image); the tabular tools `list_algorithms`, `check_data` (DC-1, read-only), `train_model`,
  `predict`, `explain`, `list_models`, `model_info`; `inspect_data` (AG-19); the study tools of AG-13; the recommendation tools
  `recommend_train` and `recommend_study` (jobs, U-35) and `recommend` (in process, user / users / items /
  similar_to; `model_info` accepts a recommender too); the fine-tuning tools of FT-31; and
  the job tools `job_status`,
  `list_jobs`, `cancel_job`. Each has a description written for a model, a JSON schema
  from its type hints, and annotations (read-only, destructive). Results are JSON.
- **P-2 Transports.** stdio by default (the client starts `mw mcp` and talks over
  stdin/stdout; nothing else may write to stdout). `--http` serves Streamable HTTP on
  `127.0.0.1:8765/mcp`; another `--host` prints a warning, as there is no authentication.
- **P-3 RAG in process.** RAG tools run in the server process and keep up to three
  loaded indexes (with their embedder and reranker) between calls. A re-index (the
  index's manifest changes) is picked up on the next call. Settings that need
  re-indexing cannot be passed to `rag_ask` (Q-3).
- **P-4 Workspace.** The server reads and writes only inside its workspace roots
  (`--root DIR`, repeatable; default env `MW_MCP_ROOT`, else the current folder).
  Relative paths start at the first root. Every path a tool receives, including the
  values of path flags in `extra_args`, is resolved (`~`, `..`, symlinks) and MUST be
  refused when it lands outside every root. For globs the part before the first wildcard
  is checked and `..` after it is refused. A model may be given by its name in the models
  folder; the resulting path is checked the same way. Remote URIs are refused unless the server was
  started with `--allow-remote`. Models default to `ROOT/mw-models`, predictions to
  `ROOT/mw-predictions`, the index to `MW_RAG_INDEX` or `ROOT/mw-rag-index`.
- **P-5 Jobs.** `train_model`, `predict`, `explain` with data and `rag_index` run the
  matching `mw` command in a child process (`python -m medley_waters ...`, stdin closed,
  no console window on Windows) and return a job: id, status (`queued`, `running`,
  `succeeded`, `failed`, `cancelled`, `lost`), the command, the last log lines and, on
  success, a result read from the command's output (model report, prediction summary,
  SHAP ranking, index info). The tool waits up to `wait_seconds` (at most 300, sending
  progress notifications with the latest log line) and otherwise returns the id for
  `job_status`. A status of `succeeded` always comes with its result. Jobs run one at a
  time by default (`--max-jobs N`); the rest queue. `cancel_job` kills the job's whole
  process tree. Job state and logs are kept in `ROOT/.mw-mcp/jobs/`; a job that had not
  ended when its server stopped is listed as `lost`. Running jobs are stopped when the
  server exits, unless `--keep-jobs`.
- **P-6 Tabular results.** `train_model` returns the model folder, task, algorithm,
  metrics, validation scheme and leaderboard (from `report.json`, L-6), and the warnings of
  the data check when there are any. `predict` writes
  the file of L-8 and returns its path, row count, prediction columns, a summary
  (counts per class, or mean/quantiles) and a preview. `explain` without data returns
  the importance saved at training (X-5); with data it returns columns ranked by mean
  |SHAP| on those rows and, with `row`, that row's contributions, which add up to its
  prediction with the base value. A model may be named by folder path or by its name
  under the models folder.
- **P-7 Untrusted content.** Text from documents and data is data, not instructions.
  The server's instructions and the RAG tool descriptions say so, and every RAG result
  carries an `untrusted_content_note`. Tools never execute content they read.
- **P-8 Errors.** User errors (path outside the roots, missing file or index, unknown
  job, bad option) come back as a tool error with a one-line reason; other failures as a
  generic tool error, with the traceback only in the server log (stderr). A failed job
  reports the `error:` line of its command.
- **P-9 Local by default.** Nothing leaves the machine except what the user's own
  settings send: an API LLM for `rag_ask` (`local_only=true` prevents it) or named as `stronger_llm`, and remote
  datasets with `--allow-remote`.
- **P-10 No code from an agent.** `finetune_train`, `finetune_check` and `finetune_advise` refuse a `metric` or `reward`
  that runs a Python file, unless the server was started with `--allow-code`; so does resuming a run that uses
  one. The paths stored in a resumed run are checked like any other path (P-4).

## 7k. Recommendation (U)

A recommender learns from an interactions log (who interacted with what, how much, when)
and ranks items for a user. Like RAG it is not a row-wise estimator, so it lives in
`medley_waters.recommend` and `mw recommend`, outside the algorithm registry (R). It needs
no extra beyond the core (PyTorch, SciPy); cold start uses sentence embeddings when the
`text` extra is installed and TF-IDF otherwise.

- **U-1 Input.** An interactions table (any format of L-2 that fits in memory) with a user
  column and an item column, and optionally a value column (rating, click flag, count,
  amount or event label) and a time column (dates or numbers). Columns are found by name
  (`user_id`, `customerId`, `movieId`, `asin`, `rating`, `clicks`, `timestamp`... compared
  without case or punctuation), then by position (first two columns = user, item); a
  datetime-typed column is the time column whatever its name. `--user-col`, `--item-col`,
  `--rating-col`, `--time-col` override; `none` turns the value or time column off. Rows
  with a missing id, value or time are dropped and counted in the report.
- **U-2 Explicit or implicit.** Without `--feedback`, values are **explicit ratings** when
  the column is named like a rating, or holds at most 21 distinct values on a small scale
  (-10..10, steps of 0.5); otherwise **implicit**: no value column (each row is an event),
  0/1 or true/false (clicked or not), labels (each row is an event), or amounts (plays,
  quantity). For implicit data, rows with a value of 0 or less are not positives
  (shown but not clicked, returns). For ratings, a pair is *liked* from
  `--positive-threshold` (default 70% of the way up the observed scale, rounded to a
  half: 4 on 1..5 and 0.5..5, 8 on 1..10). Models learn from liked pairs only (measured on
  MovieLens-1M, time split: NDCG@10 rose for every model, e.g. EASE 0.205 -> 0.254, BPR
  0.189 -> 0.250; random split: mixed, within 0.01); every rated item, liked or not,
  counts as seen.
- **U-3 Aggregation.** Repeated (user, item) events become one pair: implicit strength
  `log2(1 + total value)` (1 for one event), the latest rating for explicit data, and the
  time of the first event.
- **U-4 Ids.** User and item ids keep their type and spelling (D-4): ids from text files are
  read as the exact text, so `007` stays `007`. Lookups (`--user 42`) compare text forms.
  Outputs use the input's column names: `<user column>, rank, <item column>, score`.
- **U-5 Item and user files.** `--items FILE` and `--users FILE` are optional. Their id
  column is the one named like the interactions' item/user column, else detected by
  name, else the first column (`--item-id-col`, `--user-id-col`). Items in the item file
  without any interaction join the catalogue (cold items, U-12).
- **U-6 Honest evaluation.** With a time column the split is by time: the latest
  `--test-size` (20%) of pairs are the test set, everything before is training, so no
  model sees the future. Without one, a random 20% of each user's pairs (users with 2+
  pairs) are held out. Evaluation users have a training history and at least one liked
  test pair (at most 10,000, sampled with the seed); their training items are never
  recommended. Test items that had no training events stay in the denominator. Users that
  only appear in the test period are scored separately (U-13). `--split last` instead
  holds out each user's latest liked pair (users with 2+ liked pairs): the "what next"
  task of sessions and playlists, where sequential models (U-18) are meant to shine. It
  needs a time column.
- **U-7 Algorithms.** `popularity`; `recent_popularity` (events weighted by
  `2^(-age / (half_life x time span))`, time data only); `item_knn` (cosine item-item
  similarity with shrinkage, top 100 neighbours); `ease` (closed form, catalogues up to
  20,000 items); `als` (implicit ALS, conjugate gradient); `bpr` (pairwise ranking MF,
  uniform negatives); `sparse_ease` (U-24); `repeat_knn` (U-23); the neural `two_tower`
  (U-17), `sasrec` (U-18, U-28) and the opt-in `hstu` (U-29). Every model scores *histories*, so a known user, a new user and an
  anonymous list of items (`--items A,B`) are scored the same way (fold-in).
- **U-8 Metrics.** At K (default 10): `ndcg`, `recall` (hits over min(K, relevant)),
  `precision`, `hit_rate`, `coverage` (share of recommendable items appearing in any
  top-K), and `cold_item_recall` when test pairs fall on items with no training events.
  `--metric` (default `ndcg@10`) selects the model; every metric is higher-is-better.
- **U-9 Auto mode.** `--algorithm auto` trains every applicable algorithm (U-7) with
  defaults, each as a Ray task on the training part, evaluates them on the same users,
  and picks the best by the metric (ties go to the simpler model, in the order of U-7).
  `--tune N` adds N random settings per algorithm from its search space. The neural
  models join auto mode unless `--neural off` (or env `MW_NEURAL=off`); see U-20. A failing
  candidate is reported in the leaderboard and does not stop the others. The winner is
  refitted on all interactions in a Ray task.
- **U-10 Hardware.** EASE, ALS and BPR run on PyTorch and use a GPU when the task has one
  (H-2: `--device`, `MW_DEVICE`); a Ray task asks for a GPU only when the cluster has
  one. Saved models hold NumPy arrays, so they load and score on any machine.
- **U-11 Scale.** Interactions are read into memory as four columns. Item-kNN, scoring and
  evaluation work in blocks sized to the catalogue, and ALS never builds a factors x
  factors matrix per row, so memory grows with the number of pairs, not users x items.
  EASE is replaced by sparse EASE (U-24) in auto mode above 20,000 items.
- **U-12 New items.** With an item file, every described item gets a content vector from
  its columns as text (`column: value`; sentence embeddings with the `text` extra, the
  default bge model of N-1, else TF-IDF; `--item-text`). An item with no training events
  is scored by the similarity-weighted mean of the scores of its 20 nearest known items
  (by content), times `--cold-weight` (default 1). This works with every algorithm.
  Without a description it is never recommended.
- **U-13 New users.** A user with no liked history gets popular items. With a user file
  (categories one-hot, numbers scaled), it gets items popular among the 50 most similar
  known users, but only if that measured better than popularity on the test period's new
  users; the report gives both scores and which one is used.
- **U-14 Outputs.** `mw recommend train` writes a model folder (`recommender.pkl`,
  `recommender.json`, `report.json` with data summary, detected columns, feedback and why,
  validation, metrics, popularity baseline, new-user scores and leaderboard;
  `leaderboard.csv`) and prints the leaderboard and next commands. `--json` prints the
  report.
- **U-15 Serving.** `mw recommend serve MODEL` deploys a Ray Serve endpoint: `GET` returns
  the info, `POST` takes `{"user": ...}`, `{"users": [...]}`, `{"items": [...]}` or
  `{"similar_to": ...}` with optional `k`, `include_seen`, `exclude_seen`, `columns`,
  `diversity`, `calibrate`. Bad input returns a
  JSON error (S-4).
- **U-16 Similar items.** `similar` ranks known items by the cosine of the model's item
  vectors (ALS, BPR, two-tower, SASRec), or by co-occurrence cosine (other models); an
  item without events but with a description, by content.
- **U-17 Two-tower.** An item tower (item id + the item file's content vector of U-12,
  TF-IDF reduced to 64 columns by SVD) and a user tower (user id + the user file's
  features + the mean of the user's history items, id and file features dropped together
  at random, 50%) each give a normalised 64-number vector; score = cosine / temperature
  (0.05). Training: in-batch sampled softmax over liked pairs with the log-popularity
  correction (logQ), the target left out of its own history mean, and duplicate items in
  a batch not counted as negatives; 3 epochs. Items without events are scored by their
  features alone (no borrowing, U-12), and new users or anonymous histories through the
  history mean.
- **U-18 SASRec.** A causal transformer (2 blocks, 2 heads, 64 dimensions, dropout 0.2)
  over each user's liked items in time order (last 200), with positions counted back from
  the latest item, predicts the next item at every position. The output layer shares the
  item embeddings. Scoring uses the state after the history's last item; a known user's
  order comes from training, an anonymous history (`--items A,B,C`) is taken in the order
  given. It needs a time column. Item ids only: no feature columns.
- **U-19 SASRec loss (gSASRec).** `loss`: `softmax` over the whole catalogue (default up
  to 50,000 items), `gbce` with 256 uniform negatives and the gSASRec calibration
  `beta = alpha (t (1 - 1/alpha) + 1/alpha)`, `alpha = negatives / (items - 1)`, `t = 0.75`
  (default above 50,000 items), or `sampled` (softmax over the positive and the
  negatives). Never BCE with a single negative.
- **U-20 Neural budget.** A neural candidate reserves half the CPUs (or one GPU) as a Ray
  task. Training stops after the epoch that passes `max_minutes` (default 10 on a CPU, 60
  on a GPU; 0 = no limit); the leaderboard reports the epochs run. `MW_NEURAL=off` or
  `--neural off` leaves them out of auto mode.
- **U-21 Portability.** Neural models are saved with their networks on the CPU, so a model
  trained on a GPU scores on any machine.
- **U-22 Repeats.** `--repeats auto|on|off` (default auto): may items the user already had
  be recommended again, and do they count as hits? Implicit feedback keeps every event;
  auto turns repeats on when at least 20% of events repeat an earlier user-item pair
  (shops, groceries, music), never for explicit ratings (`on` with ratings is an error).
  With repeats on, *events* are split (time: the latest 20% of events; last: each user's
  latest moment, i.e. their last basket; random: 20% of each user's events), training
  pairs are aggregated from training events only, every test pair counts (also one the user
  had before), and seen items are not left out. The report says whether repeats are on
  and why, and the share of test pairs that are repeats. A model trained with repeats on
  recommends already-had items by default (`--exclude-seen` / `exclude_seen=True` turns
  that off); one trained without leaves them out (`--include-seen` lets them in).
- **U-23 Repeat model.** `repeat_knn` (TIFU-KNN style), only in auto mode when repeats are
  on: a user's own vector holds their items weighted by log count and recency
  (`2^(-age / (half_life x time span))`, half_life 0.1, age from each pair's latest
  event); score = alpha (0.8) x own vector + (1 - alpha) x the similarity-weighted mean
  vector of the 300 most similar users (cosine of the vectors). A new user or anonymous
  history uses the history as its own vector.
- **U-24 Sparse EASE.** `sparse_ease`: EASE column j is the ridge regression of item j on
  every other item; here only on its `neighbors` (200) most co-occurring items, solved in
  batches that share one Gram matrix (at most 6,000 distinct items each). Weights are a
  sparse items x items matrix; with every other item as a neighbour it equals EASE.
  Auto mode uses it in place of `ease` above 20,000 items.
- **U-25 Second stage: blend.** `--stage2 auto|off|blend|ranker` (default auto; off when
  one algorithm is given). Each first-stage model returns its best 100 items per
  evaluation user, with the mean and standard deviation of its scores over all
  recommendable items. The best setting of the 3 best algorithms (popularity excluded) are
  pooled; each model's score is put on one scale (z = (score - mean) / sd; an item not in
  its top 100 gets its lowest z minus 0.5, rank 101). The blend is a weighted sum of z with
  weights on a 0.1 grid (summing to 1). With a split by time the weights are learned on the
  period before the test (the same three models, trained on the events before that period),
  and scored on the test, so nothing of the test period teaches them. Without one, they are
  learned on one half of the users and scored on the other, and back (cross-fitted). Kept in
  auto mode only when that score beats the best single model by 1% (relative); with a split
  by time and fewer than 100 users in the period before, auto mode has no second stage. Its
  models are then refitted on all interactions and the weights learned on the test period.
- **U-26 Second stage: ranker.** With LightGBM installed (`boosting` extra), a LambdaMART
  ranker (300 trees, learning rate 0.05) re-orders the pooled candidates from: each
  model's z and rank, the item's popularity (log share of events, all time and in the
  latest 10% of time), the user's history length, and the item and user file columns
  (numbers as they are, text columns with at most 200 values as categories). Learned and
  scored as in U-25 and kept only when it beats the best single model by 1% and is the better of
  blend and ranker. In use, each user's pooled candidates are ordered by the ranker, ahead
  of the other items in blend order. The report's `stage2` gives every estimate and the
  choice, and how they were learned; the leaderboard has `blend` / `ranker` rows.
- **U-27 Diversity and calibration.** Two dials (0..1, default 0) in `predict`, `serve`,
  the MCP `recommend` tool and the Python API re-rank each user's best 100 items greedily:
  `diversity` = MMR, `(1 - d) relevance - d x max similarity to the items already picked`
  (similarity: item content vectors, else the model's item vectors, else co-occurrence);
  `calibrate` = Steck's calibration, `(1 - c) relevance - c x KL(history genres || list
  genres)` with genres from an item file column named genre(s), category, tags...
  (`--genre-col`; values split on | , ;). Relevance = score scaled to 0..1 among the
  candidates. `calibrate` without genres is an error. The report's `rerank_tradeoff`
  gives, for dial values 0, 0.1, 0.3, 0.5, 0.7, the selection metric, intra-list diversity
  and miscalibration on up to 1,000 evaluation users.
- **U-28 eSASRec.** `sasrec` blocks are `ligr` by default (eSASRec, Tikhonov et al. 2025):
  pre-norm attention and a SwiGLU feed-forward, each added back through a learned sigmoid
  gate; `layers: classic` keeps the U-18 encoder. Loss `auto` = full softmax up to 50,000
  items, else `mixed`: sampled softmax over 256 negatives shared by the batch, half
  uniform, half other positions' targets (in-batch), accidental hits masked. `gbce` and
  `sampled` remain (U-19).
- **U-29 HSTU (opt-in).** `hstu` (Zhai et al. 2024): SASRec training with HSTU blocks
  (one projection to U, V, Q, K through SiLU; attention weights silu(QK' / sqrt(d) +
  relative-position bias) / length, no softmax; output norm(AV) x U). Never in auto mode;
  `--algorithm hstu` or `--candidates`. Meant for GPUs and long histories.
- **U-30 Item-text embedder.** `--item-text-model NAME` embeds item texts (U-12, U-17)
  with any sentence-transformers model; `qwen3` = Qwen/Qwen3-Embedding-0.6B (`qwen3-4b`,
  `qwen3-8b` larger). Default: the bge model of N-1.

- **U-31 Scoring on later events.** `score_later(recommender, events)` scores a trained
  recommender on events that came after its training, by the rules of the split inside
  training (U-6, U-8, U-22): users with a history and a new liked item, no hit for what they
  already had unless repeats are on, items it has never seen count as missed, at most 10,000
  users. It gives the metrics and one value per user. Trained on the training part and scored
  on the test part of a time split, it gives the metrics of the report.
- **U-32 Learning from recent events.** Every algorithm takes `recent` (0 to 1, default 1):
  it learns only from that share of the liked pairs, the latest ones. A user's whole history
  is still scored. Needs a time column. `--configs JSON` (`configs=` in Python) compares
  exactly the given settings, such as `[["ease", {"reg": 2000}], ["als", {"recent": 0.5}]]`.
- **U-33 Study.** `mw recommend study` (`run_study`) cuts the events by time. The latest 20%
  are locked. On the earlier ones it runs plain `mw recommend train`, and tries other
  settings: `recent` 0.25 and up to 6 random settings (U-9) for each algorithm (baselines and
  neural models excluded), four half-lives of recent popularity, and ideas given with
  `--try JSON`. Each is compared with the usual setting of its algorithm,
  user by user (at most 10,000), on the latest 20% of the earlier events. It is kept if the gain
  is above 2 standard errors there and above 0 on the period before that, one setting per
  algorithm (the largest sum of both gains). `--max-hours` (1) limits the trying; the user's ideas come first,
  then quick algorithms before slow ones. The usual and the kept settings (neural ones only if
  among the 3 best) are then mixed on that same period: start with the best, add one unit of
  weight at a time to the one that helps ndcg (or the chosen metric) most, up to 8 units, and
  keep the best mix (a step must gain 0.2%). Unless that is what the plain command chose,
  the mix is trained on the earlier events (U-36). Then the locked events are opened once: both
  recommenders and plain popularity are scored on the same users, with 95% intervals from 1,000
  resamples of the users. The better one is trained on all events and saved with the
  result in its report. The folder gets `report.md`, `report.json`, `log.jsonl` and `model/`.
  What counts as liked and whether repeats are on is decided without the locked events.
- **U-34 No study.** Without a time column, with fewer than 100 users who have events both
  before and in the locked part, with a metric that has no value per user (coverage), or
  with a folder that is not empty, the study says why and starts nothing. Finished studies
  of the same events in neighbouring folders are counted and named in the report.
- **U-36 A given blend.** With a weight as the third part of every entry of `--configs`,
  the result is the blend (U-25) of exactly these models with exactly these weights.
- **U-35 In the agent and the MCP server.** `mw agent` offers the study when the data allows
  it and the recommendations are for the coming days or weeks (recommended answer: yes). The
  MCP tool `recommend_study` runs it as a job, with `ideas` of the assistant.

## 7l. Gradient-boosted trees (B)

LightGBM, XGBoost and CatBoost, including the loss variants of section G.

- **B-1 Early stopping.** Every fit chooses its own number of boosting rounds. It holds
  out part of the rows it was given (10%; 20% below 2,000 rows; stratified by class with
  at least one row of each class kept for training), adds rounds up to `max_rounds`
  (default 5,000) until the held-out loss has not improved for a patience of
  2.5 / learning_rate rounds (between 20 and 300), then refits on all its rows with the
  best count scaled by rows / training rows. Above 50,000 rows the early-stopped model is
  kept instead. The held-out rows come from the fit's own rows, so a cross-validation
  fold's validation rows never choose the count. Skipped (fixed `n_estimators`) when
  fewer than 30 rows would be held out, for multi-label models trained one per label
  (C-2), and with `early_stopping=False`. `info()["early_stopping"]` reports the rounds
  (a list for fold averages and ensembles). The distributed tier keeps its fixed rounds.
- **B-2 Threads.** The model uses every CPU its Ray task holds (`n_jobs` /
  `thread_count`). A single fit or refit holds every free CPU of a node; a search keeps
  one CPU per trial so trials run side by side. A fixed thread param wins.
- **B-3 CatBoost categories.** Categorical columns reach CatBoost as strings (missing =
  `"__missing__"`), listed as `cat_features`, so it applies its own ordered target
  statistics. Other tree models keep ordinal codes (D-3).
- **B-4 Auto mode.** CatBoost is in the auto shortlist next to LightGBM and XGBoost
  when installed (`boosting` extra).

## 7m. LLM fine-tuning (FT)

`mw finetune` adapts a small open language model and reports whether the result beats the
original model. It learns from example answers (supervised fine-tuning, SFT), from scores
(GRPO) or from a stronger model (distillation), with LoRA, on GPUs or on the CPU. Code: `medley_waters.finetune`.

**Commands and outputs**

- **FT-1 Python.** Everything the commands do is available as `medley_waters.finetune`
  (`check`, `train`, `resume`, `load`, `describe_options`).
- **FT-2 Prediction.** `predict` writes every input column unchanged, then the answer under
  the training file's answer column name (replacing an input column of that name). A row
  with an empty question gets an empty answer.
- **FT-3 Run folder.** `adapter/` (the LoRA weights), `merged/` (an ordinary Hugging Face
  model; left out with `--adapter-only`), `report.json` with the exact settings,
  `test_answers.jsonl`, `progress.jsonl` and `questions.json` (FT-36); with distillation also
  `direct/` and `teacher_answers.jsonl` (FT-38, FT-40). The merge starts from the original weights in
  their own precision, also after 4-bit training, except that bf16 weights are stored as
  fp16: bf16 rounds away changes as small as LoRA's. `mw rag --llm hf:RUN/merged` MUST work
  and MUST NOT convert it to bf16. `predict`, `eval` and `serve` use the original model plus
  the adapter, as tested, and `merged/` only when the original cannot be loaded.
- **FT-4 Structure for an agent or UI.** Every command takes `--json`. `progress.jsonl` has
  one object per event (stage, seconds; in training also step, steps, loss or reward,
  its validation value, seconds left). Options are declared once (`Settings`): the flags, the saved
  settings and `mw finetune options --json` all come from it.
- **FT-5 Ray.** Training and `check` run as a Ray Train `TorchTrainer` job with one worker,
  which owns the GPU for the whole run.

**Data**

- **FT-6 Shapes.** Detected from column names: question + answer (`prompt`/`completion`,
  `question`/`answer`, `instruction`/`input`/`output` and similar) or conversations
  (`messages`, `conversations`; also as JSON text in a CSV). `--prompt-col` and
  `--answer-col` override. An unclear file is an error that lists its columns. Values
  keep the spelling of the file (D-4).
- **FT-7 Other methods' data.** Preference data (`chosen`/`rejected`) is recognised and MUST
  be refused by name (DPO: planned). Questions without answers are accepted by GRPO when no
  reward needs an answer (FT-32), and answered by the teacher in distillation (FT-37);
  otherwise the error names both. SFT leaves out rows without an answer.
- **FT-8 Loss.** Only the assistant's tokens count, including the end-of-turn token.
- **FT-9 Length.** An example longer than `--max-length` is left out and counted, never cut.
  Default: the longest example when it is at most 512 tokens or 1.5 times the 99th
  percentile, otherwise the 99th percentile; at most 2,048 and what the model can read.
- **FT-10 Leaks.** Exact duplicates are removed. Rows with the same first question (ignoring
  case and spacing) stay on one side of every split. Training rows whose question is in
  `--eval-data` are removed.
- **FT-11 Too little data.** Fewer than 20 usable examples is an error, fewer than 200 a
  warning.
- **FT-12 User code.** `--metric` and `--reward` with `FILE.py:FUNCTION` run the user's own Python. Tools for
  agents (P) MUST NOT accept it without an explicit start-up flag.

**Hardware**

- **FT-13 Fit test.** Before training, one real forward and backward pass on the longest
  examples, holding the optimizer's memory. Out of memory: half the batch, down to one
  example (the effective batch size stays the same through accumulation), then 4-bit
  (`--quantize auto`), then an error that names a smaller model. Without a GPU a full memory
  raises no error, it ends the process; so one example is measured and the batch is what fits into
  60% of the free memory.
- **FT-14 No silent CPU fallback** (an exception to H-4): a GPU failure stops the run, since
  the CPU could take days. The CPU is used when chosen or when there is no GPU, and the
  estimated time is printed first.
- **FT-15 Precision.** bf16 only where the GPU supports it natively; otherwise fp16, or
  fp32 when fp16 overflows on the first example. PyTorch's default check also accepts
  emulated bf16 (T4, V100) and MUST NOT be used. Adapter weights train in fp32, except
  with 4-bit on a bf16 GPU, where TRL uses bf16.
- **FT-16 Nothing is tied to one card.** Batch, precision and quantization come from the
  detected device and the fit test.
- **FT-17 Several GPUs.** `--gpus auto` (default) uses every GPU of the machine, `N` that
  many, `0` the CPU. One process per GPU holds the whole model and they split each update
  between them, so batch size, learning rate and number of updates MUST stay those of one
  GPU (only a batch that does not divide evenly is rounded, and mw says so). The fit test
  runs on each GPU and the smallest result counts; scoring is divided too. Processes on one
  machine load models in turn. One process
  writes files and progress. A problem in one process stops all of them with its message.
  Linux only: elsewhere `auto` means one GPU and a larger number is refused.
- **FT-18 One prompt format.** Training, evaluation and prediction build prompts with the
  model's own chat template, thinking off. Where a template rewrites earlier turns (Qwen3.5
  drops their thinking block), each assistant turn is its own training example, so every
  answer is trained behind the prompt it will see in use.
- **FT-19 Python 3.11.** TRL and PEFT need it. On 3.10 the command says so and the rest of
  medley-waters works.

**Comparison**

- **FT-20 Contestants and data.** The original model, the original model with a good prompt
  (FT-42), the model given with `--start`, and the fine-tuned model answer the same held-out
  examples. 80% of the data trains, 10% (at most 500) picks the best checkpoint and stops
  training early, 10% (at most 1,000) is the test. `--eval-data` replaces the test.
- **FT-21 Scores.** Loss per answer token on every test example; exact match and word
  overlap (F1) on greedy answers to up to `--generate` (200) of them. Exact match decides
  when the median answer has at most 5 words, word overlap otherwise, loss when nothing is
  generated, and with GRPO the reward (FT-35). Data without answers has no loss, exact match
  or word overlap.
- **FT-22 Uncertainty.** Each difference has a 95% interval from a paired bootstrap over
  questions. The verdict is `better` or `worse` only when the interval excludes zero and
  there are at least 10 questions, otherwise `no clear difference`. With fewer than 10 the
  command prints that there are too few to tell instead of an interval.
- **FT-23 Answers to read.** `test_answers.jsonl` holds every generated test answer of all
  contestants side by side.
- **FT-24 Own metric.** `function(answer, row) -> number`, higher is better; `row` holds all
  columns of the example. It decides the verdict. It is called once before training, so a
  mistake shows immediately.

**Running**

- **FT-25 Defaults (SFT; GRPO: FT-34).** Qwen3.5-2B on a GPU, Qwen3.5-0.8B without one. LoRA on every linear
  layer except the output layer, rank 16, alpha twice the rank; AdamW, learning rate 5e-4, warm-up then cosine;
  up to 3 epochs, 12 validation checks, stop after 3 without improvement, best checkpoint
  kept. Batch size 16; 8 below 800 and 4 below 200 training examples.
- **FT-26 Time budget.** `--max-hours` counts from the start of the command. Training stops
  early enough to score and save, using the time the original model's test took.
- **FT-27 Resume.** `--resume RUN` continues from the last checkpoint with the same settings
  and MUST end where an uninterrupted run would (exactly on the CPU; GPU runs do not repeat
  exactly, interrupted or not). Changed data is refused. Only the time
  budget and the number of GPUs may differ from the first session.

**Learning from scores (GRPO)**

- **FT-32 Reward.** `--method grpo` needs `--reward`: `exact_match`, `word_overlap`, `json`,
  or `FILE.py:FUNCTION`, called as `function(answer, row) -> number` like a metric (FT-24).
  Several are separated by commas and averaged; `NAME=2` counts double. `json` is 0 for an
  answer that is not a JSON object or list and nothing else; otherwise it is the average of
  1, the F1 of the fields and the F1 of the values against the reference answer (list order,
  letter case and spacing do not matter). Without a JSON reference it is 1. `exact_match` and
  `word_overlap` need an answer column, the others do not.
- **FT-33 Something to learn.** GRPO learns from differences between answers to the same
  question. Before training, and in `check`, the model writes `--samples` answers to 20
  training questions. When the scores differ for fewer than 10% of the questions, `check`
  says why, and `train` MUST stop without training. `check` shows the best and the worst
  answer to one question. The same answers give the time estimate.
- **FT-34 Training.** TRL's `GRPOTrainer` with the DAPO loss, no KL term, temperature 1. Each
  update uses 4 questions (`--batch-size`) with 8 answers each (`--samples`); every answer is
  used once. Up to 3 passes over the questions and at most 300 updates (`--epochs` lifts the
  limit; `--max-hours` plans only as many as fit), learning rate 5e-5, constant after a warm-up. Eight times per run the model answers
  up to 128 validation questions, greedily, and the checkpoint with the best average reward
  is kept. The model as it was before training counts as update 0: when no check beats it, the
  run MUST save it unchanged and say so. There is no early stopping, because this average is noisy. FT-13 to FT-18, FT-26 and
  FT-27 hold as for SFT. A question is left out when it leaves no room for the longest answer
  (`--max-new-tokens`; default from the answers in the data, 256 without answers).
- **FT-35 Honest result.** The reward on held-out questions decides the verdict, unless
  `--metric` is given. The usual scores and the average answer length stand next to it. The
  advice MUST warn when the reward rose while another score clearly fell, and when answers
  became 1.5 times as long or a third shorter.
- **FT-36 Starting from a run.** `--start RUN` (SFT or GRPO) continues training the adapter of a
  finished run, on the same base model with the same rank and, unless another is given, the
  same system prompt. `questions.json` holds fingerprints of the questions a run and its
  predecessors trained and validated on. Questions the starting model was trained on MUST
  NOT become test or validation questions, and its validation questions MUST NOT become test
  questions. With `--eval-data`, mw warns when the test has such questions.

**Learning from a stronger model (distillation)**

- **FT-37 Who answers what.** `--method distill` needs `--teacher`: a finished run, a Hugging
  Face model, or a `teacher_answers.jsonl` (FT-38). Rows with an answer are the user's and
  always count first; the teacher answers only questions without one. With at least 20
  answers of the user, validation and test questions are drawn from those alone, and a
  question in either MUST NOT be given to the teacher to write training answers for. FT-36
  holds for a teacher that is a run: nothing it learned from becomes a test question. The small
  model is Qwen3.5-0.8B unless `--model` names another, and MUST differ from the teacher.
- **FT-38 Writing.** A run answers as it was trained, and its system prompt is taken over. A
  model that was not tuned sees up to three of the user's examples in its prompt. Answers
  are greedy. `teacher_answers.jsonl` gets one line per question as it is written: `id`,
  `row`, `question`, `answer`, `problem`. Empty and cut-off answers and questions too long to
  read are marked there, left out of training and counted. The file can be corrected and
  given as `--teacher` to train again or to train another small model.
- **FT-39 Is the teacher better?** Before writing, the teacher and the small model tuned
  directly answer the user's validation questions. When the teacher is `worse` (FT-22) the
  run MUST stop, name both scores and point to the directly tuned model. When it is only not
  ahead, mw warns and goes on, because so few questions cannot settle it. `check`
  loads the teacher, scores up to 32 answers, shows one, and estimates the time of each step.
- **FT-40 Honest result.** The same small model tuned directly on the user's answers alone is
  an extra contestant, saved in `direct/` as a complete run, and the verdict and advice are
  about it first. The teacher's scores on the test are shown but are no part of the verdict. The report
  gives the part of the gap to the teacher that was closed, only when the teacher is
  clearly ahead, and the time per answer of both.
- **FT-41 Running.** Three jobs run one after the other, so one model is in memory at a time:
  tuning directly, writing, tuning on both kinds of answers. A tenth of the teacher's answers (at most
  200) joins the validation questions. A resumed run keeps finished jobs and written
  answers. With `--max-hours` direct tuning ends after 30% of the time and writing after 60%; questions
  without an answer by then are left out and counted. FT-13 to FT-18 hold for each job.
  With fewer than 20 answers of the user there is no direct tuning, and without
  `--eval-data` the test then uses the teacher's answers: the report MUST say that it shows only agreement
  with the teacher.

**Advice before training**

Measurements and alternatives: [docs/finetune-advice-how-it-works.md](docs/finetune-advice-how-it-works.md).

- **FT-42 The good prompt.** One instruction about the form of the answer, written by plain code (the classes, when at most
  100 and at most 30% of the answers differ and all are short; the fields of JSON answers; a number; otherwise "in
  the form and length of the examples"), after the user's own system prompt if there is one. Then the 8 most similar training
  examples as earlier turns, the most similar one last. Similar means by meaning (the embedding model of `text`, on the
  CPU) and by words (TF-IDF of words and letters), taking turns; by words alone when no embedding model is there. At most 3,000
  examples are searched. Examples that do not fit are left out, the least similar first. It is
  the rival of every tuned model (FT-20), and it MUST NOT see held-out questions. Each run saves it in `prompt/`, which `predict`, `info`
  and `serve` open like a tuned model; `--start` and `--teacher` refuse it. Without example answers there is no such rival.
- **FT-43 Held out.** `mw finetune advise DATA` splits as `train` does and MUST NOT look at the test questions of
  `train`. Of the rest, up to 100 questions (at most a quarter) decide and up to 30 stop the trial early; all rows of one
  question stay together. Everything else is there to learn from.
- **FT-44 Contestants.** Always the most common answer; the question itself, unchanged; the answer of the most similar example; a logistic regression on
  words and meaning, when the answers are classes; the model with the instruction alone and with the good prompt; the model
  after a trial training on up to 200 examples; with `--llm`, a stronger model with the same good prompt on up to 40 questions. All
  answer the same questions. Exact match decides as soon as one way (the stronger model aside) gets 20% exactly right. Otherwise
  scores are those of FT-21; for JSON answers the `json` score of FT-32 decides, and for answers
  that repeat most of the question (corrections) the overlap of the changes made with the changes wanted.
- **FT-45 Time.** `--max-hours` (1) holds for the whole comparison. The good prompt decides how many questions there is
  time for (at least 30), then the measured speed decides the size of the trial. With time for fewer than 50 examples there is no
  trial and the advice says so. `--no-trial` skips it.
- **FT-46 Verdict.** By plain rules, in this order:
  1. The best way scores below 0.5 and gets less than 15% of the way from the most common answer to a perfect score: `none`.
     Nothing learned the task; the advice names document search, a stronger model, steps in front of short answers and missing
     information as the things to look at.
  2. The answers are classes and the classifier or the most similar example is within 0.03 of the best: `classifier` (`mw train`).
  3. The answers are no classes and the answer of the most similar example, copied, is within 0.03 of the best: `prompt`. The
     examples hold the answers, and the good prompt looks them up.
  4. The good prompt is within 0.03 of the best: `prompt`. If the trial is as close and saw at most half of the examples, the
     advice says that a full training may get ahead, and how long it takes here.
  5. Otherwise: `finetune`, with the estimated time for all examples, the largest default model that the GPU can hold when that is a
     bigger one, and a hint to a free GPU when the CPU would need more than 2 hours. When answers have 20 words or more and are longer than the questions, and the
     trial has less than 20% of the names, numbers and rare words that they add to the question (words in at most 1% of the
     answers), the advice says that it learned the style and not the facts, and names `mw rag`.

  A cheaper way always wins a close race. `sure` is true only when the way taken is clearly better (FT-22) than all others,
  never for shared words on answers of 20 words or more (the advice then says to read them), and fewer than 30 deciding
  questions are called too few.
- **FT-47 Result.** The folder holds `advice.json`, `answers.jsonl` (all answers side by side), `progress.jsonl` and `prompt/`. The
  result names the exact `mw` command that goes on, or none when a person has to act first. A stronger
  model is used only when named; an online one receives the questions it answers and their similar examples, and the command says so
  first. MCP: `finetune_advise` (a job). `mw agent` offers the advice before training (AG-20).

**Serving and agents**

- **FT-28 Serve.** `mw finetune serve MODEL` (Python: `finetune.serve`) answers over HTTP
  with Ray Serve, on this machine only unless `--host` says otherwise. `GET /<name>`
  returns `info()`; `POST /<name>` takes exactly one of `question`, `questions`, `messages`
  or `instances` (rows with the training file's columns), and optionally `max_new_tokens`.
  Prompts are built as in training (FT-18), and requests that arrive together are answered
  together. Bad input returns status 400 with the reason.
- **FT-29 Replicas.** `--replicas N` runs N whole copies of the model, each on its own GPU;
  more replicas than GPUs is refused. Without a GPU they share the CPUs.
- **FT-30 OpenAI format.** `/<name>/v1/chat/completions` and `/<name>/v1/models` accept what
  OpenAI's chat clients send. Answers are always greedy (`temperature` is ignored) and
  streaming is refused.
- **FT-31 MCP tools.** `finetune_advise`, `finetune_check`, `finetune_train` and `finetune_predict` run the
  matching command as a job (P-5) and offer every training option. The result of training
  carries the verdict and the advice, not only scores. `model_info` and `list_models`
  include fine-tuned models.

## 7n. Agent (AG)

One front door for every kind of data (AG-15 to AG-21). For tables: a language model proposes, plain
code decides. The ideas are labelled experimental: on 10 public tables they improved a full `mw train` clearly on 2. Measurements and alternatives:
[docs/agent-how-it-works.md](docs/agent-how-it-works.md).

- **AG-1 Check first.** A study (`mw agent`, `medley_waters.agent.Study`) starts with the data
  check (DC) on all rows with an answer. At least 100 rows. One target column; regression or
  binary/multi-class classification; the table fits in memory.
- **AG-2 The user decides what a finding means.** Each warning with a question goes to `ask`;
  "do not know", or nobody to ask, means the careful choice (leave the column out; test on new
  people or on later rows) and the report lists it first, with the option that undoes it.
  `--keep COLS` answers in advance. Nobody but the user can dismiss a finding: columns that the
  language model finds suspicious are only listed in the report.
- **AG-3 Locked test.** `test_size` (0.2) of the rows is set aside before any idea: the latest
  rows with a time column, whole groups with a group column, copies of a row on one side,
  otherwise stratified at random. Descriptions, ideas, training and selection use the other rows
  only. The locked rows are scored once, at the end. A column that names the groups is not a feature.
- **AG-4 A menu, not code.** The only actions are `add_column` (a formula, F-15), `drop_columns`,
  `try_algorithm` (a registered one that `mw train` does not compare by itself; kernel models up to 5,000 rows)
  and `tune` (tune the final model for longer); a reply with nothing but `stop` ends the ideas. Anything else, a repeated idea, or a formula that uses the target is refused with a reason that the
  proposer sees. Text from a model is never executed.
- **AG-5 Batches.** Up to 8 ideas at a time, each compared with the table so far on the same 5
  folds (V-1, V-2 or V-7, as the locked test) of at most 20,000 working rows, with one tree
  reference model (as in F-10) at default settings.
- **AG-6 Keep rule.** The gain is the mean difference of the per-row loss (log loss, squared error, or
  absolute error for `mae`). An idea is kept only if it is larger than 2 standard errors and if it holds on
  a second set of folds (by time: on the latest fold alone). The standard error has two parts: the spread of the gain over rows (over groups,
  or 40 blocks of time, where rows belong together), and the spread of the gains of 8 shuffled copies of real
  columns, which mean nothing but change the model as any new column does. Further kept ideas of a batch are measured again
  on top of the first. Everything else is "no clear change" or "clearly worse". An algorithm joins the final
  comparison (`--also`) unless it is clearly worse.
- **AG-7 The rival.** Plain `mw train` on the same columns and working rows is tuned for as long as the
  ideas and the tuning of the study took together. Both are scored on the locked rows, with 95%
  intervals from resampling rows, groups or time blocks. The model that scored better there is trained on
  all rows and delivered. If the interval of the difference includes 0, the verdict says that there is no
  clear difference. If no idea was kept, only plain `mw train` runs and is delivered.
- **AG-8 Limits.** No further batch after `max_batches` (5), 2 batches in a row without a kept idea, 30% of
  `max_hours` (1), or `max_tokens` (200,000). The state is saved after every batch; `--resume FOLDER` goes on
  with the same table (checked by a fingerprint) and never repeats an idea.
- **AG-9 Any language model.** `--llm` takes the providers of Q-11 (`ollama`, `hf`, `anthropic`, `openai`, with
  `--llm-url` for any OpenAI-compatible server), `auto`, or `none`: a fixed plan of ratios and differences of the
  strongest number columns. `auto`: Ollama if it runs, else an API whose key is set, else on a GPU the `hf` default,
  else none with a hint (a CPU-sized model would hardly help). The rules above do not depend on the choice. A model with fewer than 9
  billion parameters in its name gets a notice. If the model fails on its first call the study stops and can be resumed
  with another one; later, the study goes on to the final comparison with what was kept.
- **AG-10 Privacy.** A model on another machine gets column names, types and summary numbers of the working
  rows, never rows, category values or class names, unless `--share-examples`. `--local-only` refuses online
  models. Text in the table is passed as data.
- **AG-11 Record.** `log.jsonl` gets one JSON line per step (check, decisions, replies, experiments, trainings,
  test). `report.md` and `report.json` hold the decisions, every experiment with its result, the test, and
  `mw train` commands for both models. `model/` is an ordinary model folder.
- **AG-12 Conversation.** In a terminal `mw agent DATA` asks what to predict, what the prediction is for and when
  it is needed, which mistakes matter most (the metric), and the open questions of the check; then it shows the plan
  and starts only after a yes. The questions are fixed in code. With a language model, free answers become
  settings (validated by code) and questions back are answered; without one, plain answers do. `Conversation`
  does no input or output itself, so that other front ends can use it. `--yes`, `--json` or no terminal: no
  questions, and `--target` is required.
- **AG-13 A study in steps.** `mw study start | try | finish` and the MCP tools `study_start`, `study_try`,
  `study_finish` and `study_info` run the same study with ideas from a person or an assistant; each step is one job
  (P-5) and the study lives in its folder in between, so time between steps is not counted. All rules above hold, and:
  - Open questions of the check stop `start` before anything is tried, with an id per question and what each answer
    means. They are answered by `--answer ID=yes|no|unknown` or accepted as unknown with `--careful`. The MCP server
    puts them to the user in a form of the client (MCP elicitation, in both protocol generations); without forms
    the assistant gets them with the instruction to ask the user. The report names who answered.
  - A step returns results for the working rows only: per idea the verdict, the change of the error, its size in
    standard errors and the reason, and what is left of the limits. More than 8 ideas at once are refused.
  - Once `finish` has begun, no further idea is measured, even if it is interrupted; it can only be run again.
  - The path of the table in a study folder is checked like any path (P-4). Example values only with
    `share_examples`. While a step of a study runs, the server refuses another one.
- **AG-14 A test is unseen once.** A study counts the finished studies of the same table (a fingerprint of all cells) that lie
  in the same parent folder, and its report says that the locked rows may no longer be quite unseen.
- **AG-15 What the data is good for.** `agent.look(path)` reads at most 50,000 rows per table and trains nothing. It names the
  kinds that fit, best first, each with a reason: `train`, `recommend`, `rag`, `finetune`. It is *sure* only of an ordinary table,
  user and item columns with known names whose values come back, conversations, chosen/rejected answers, and documents;
  anything else is a question to the user. Files whose names say test or validation are kept apart; a column that only they lack
  is the suggested target. Files that describe the items or users are found by their ids. Tables are never joined: a shared id
  column is reported and makes it unsure. Files that are unused or unreadable are named.
- **AG-16 The front door asks.** `FrontDoor` asks what to build unless the look is sure, the command says it (AG-21, or the older `--kind`), or the words of `--goal` name
  one of the guesses; words that contradict the data lead to the question. All four kinds are always offered. Then it asks only what
  the data cannot tell, and Enter takes the usual choice. An online model for answers needs a yes (Enter means no except in AG-21, and `--local-only`
  is set). Whoever wants facts learnt by fine-tuning is taken to `rag`. A language model only picks one of the options, and code
  checks that; without one, numbers and plain words do. No input or output happens in the class.
- **AG-17 No start that must fail.** Data that cannot serve for the chosen kind (documents to predict from, fewer than 20 examples, no
  answers, lists as answers, no two id columns, a file type that `mw rag` does not read) gives the reason and what would help, before
  anything runs, and the question what to build comes again.
- **AG-18 It ends in plain commands.** The plan shows the exact `mw` commands; they run after a yes, and can be run by hand with the same
  result. Fine-tuning asks a second time after `mw finetune check`. With `--yes`, `--json` or no terminal nothing is asked: if the
  look is not sure, the kind must be said, and a question without a usual answer is an error. `--target` and `--resume` go straight to the
  study. Options for tables only are named as unused elsewhere.
- **AG-19 For an assistant.** The MCP tool `inspect_data` returns the same: the kinds, whether it is sure, the next tool, the known arguments,
  and the questions for the user with the arguments that each answer stands for. It obeys P-4.
- **AG-20 Advice before training.** For fine-tuning the front door offers `mw finetune advise` (FT-43 to FT-47) first; Enter takes it. Before that it asks for one sentence about the task, for the prompt (`--system`); Enter leaves it out. A
  language model that is there may answer some of the questions too: a yes is the usual answer for one on this machine, a no for an
  online one, and the question says what is sent. After the advice it offers the command that the advice names; without anybody to ask it runs it.
- **AG-21 One pattern.** `mw agent train | recommend | rag | finetune DATA`: the word after `agent` is the command that does the same
  by hand. The last three hold the conversation of AG-16 and end in `mw recommend study`, `mw rag study` and `mw finetune advise`
  without offering them first. They take every option of that command (a test compares the two lists); an option that was typed is not asked for
  and is passed on as typed. When the study is impossible (no times or too few returning users; too little text, or no questions and no
  model to write them; recommendations for the very next step) the ordinary command runs, the plan says why, and options that it does not know are
  named as unused. An unknown column or an unreadable question file is an error before anything runs. An online model that was
  named with `--llm` may see texts unless the user says no; one found by `auto` may not unless they say yes. `mw agent DATA`,
  `--kind` and the three commands themselves keep working. A file or folder named like one of the words is written `./rag`.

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
  `--cv N`, `--group-col COL`, `--no-ensemble`, `--ensemble-size K`, `--search
  tpe|random` (T-7) and `--final refit|bag` (V-6) adjust this.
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
- **L-10 RAG.** `mw rag index [DOCS...]`, `mw rag ask "QUESTION"`, `mw rag chat`,
  `mw rag search "QUERY"`, `mw rag eval`, `mw rag serve`, `mw rag info`,
  `mw rag forget` and `mw rag init` (section Q). Every one works with no option but the
  documents or the question; the index folder defaults to `./mw-rag-index` (env
  `MW_RAG_INDEX`, `--index`). `ask` prints the answer, the cited sources (path and
  page/row/section) and one line with the mode used, whether it escalated, and the LLM;
  `--json` prints the full result.
- **L-12 Recommendation.** `mw recommend train INTERACTIONS [--items FILE] [--users FILE]`,
  `mw recommend predict MODEL --user ID | --users FILE | --all-users | --items ID,ID
  [-k 10] [-o FILE]`, `mw recommend similar MODEL ITEM`, `mw recommend info`,
  `mw recommend algorithms` and `mw recommend serve` (section U). On screen, predictions
  show the item file's title column; `--columns` picks others.
- **L-13 Fine-tuning.** `mw finetune advise DATA`, `mw finetune check DATA`, `mw finetune train DATA` (or `--resume RUN`),
  `mw finetune predict MODEL DATA [-o FILE]`, `mw finetune eval MODEL DATA`,
  `mw finetune serve MODEL`, `mw finetune info MODEL` and `mw finetune options` (section FT). Only the data is required.
- **L-14 Data check.** `mw check DATA --target COL` (section DC) and, in `mw train`,
  `--no-check`, `--group-col COL` (V-2) and `--time-col COL` (V-7).
- **L-15 Agent.** `mw agent [train|recommend|rag|finetune] DATA` (AG-21); for tables `mw agent [train] DATA [--target COL] [--goal TEXT] [--llm PROVIDER[:MODEL]]` (section AG), and in
  `mw train` `--formula` (F-15) and `--also ALGO,...`, which adds algorithms to the shortlist of `auto`.
- **L-11 MCP.** `mw mcp [--root DIR]... [--http [--host] [--port]] [--max-jobs N]
  [--allow-remote] [--keep-jobs]` serves the tools of section P. It prints one line to
  stderr saying where it listens and which roots it may use.

## 10. Out of scope for v0.25

A graphical UI (planned after the CLI), neural tabular models on the distributed tier, TabPFN
(its current weights are non-commercial and need a sign-in token),
text features and language models on the distributed tier (N-9), ASHA early trial stopping,
experiment tracking, multi-output regression, multi-label on the distributed tier, and the
RAG items listed in Q-17, and for recommendation: semantic-id retrieval (TIGER), LLM
reranking, graph models (LightGCN), bandits, rating prediction (RMSE), and interactions
larger than memory. For fine-tuning: DPO, word-by-word distillation, teachers behind an API, faster answer writing with vLLM, one model split across GPUs, Unsloth, full fine-tuning
without LoRA, plain-text pretraining, images, tool calls, data larger than memory, an LLM
judge, search over settings, GGUF export, and streamed answers.
For the agent: free code, ideas for paradigms other than tables, joining files, data larger than memory, and
multi-label targets. Each will be added as a numbered rule before it is built.
