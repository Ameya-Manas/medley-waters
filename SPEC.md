# Medley-Waters Specification

Status: v0.4 draft · Scope: Regression and Classification (Clustering and RAG must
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
- **T-2** Without `validation_data`, a holdout split is made (stratified for
  classification). Metrics are always computed on data the trial did not train on.
- **T-3** `tune_options` turns on hyperparameter search. Fixed `params` always win
  over the search space.
- **T-4** `refit=True` (default) refits the best configuration on all data as a Ray
  task. On the distributed tier the model is trained once on the train split, and the
  validation split drives early stopping and metrics.
- **T-5** The model records: algorithm, params, metrics, all trial results, schema,
  device used, library versions.

## 8. Serving (S)

- **S-1** One Ray Serve deployment serves any `TrainedModel`.
- **S-2** `GET /<name>` returns `info()`. `POST /<name>` takes
  `{"instances": [...], "return_proba": bool}`.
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
  hyperparameters on the same validation split, keeps the best by `--metric`, and
  refits it on all data. `--tune N` then runs an N-trial search on the winner.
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
  `mw predict MODEL DATA [-o FILE] [--proba]` writes every input column unchanged and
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

## 10. Out of scope for v0.4

A graphical UI (planned after the CLI), neural tabular models (FT-Transformer, TabM, TabPFN v2), text embeddings from
transformer models (the planned upgrade to TF-IDF for D-3), Optuna search and ASHA,
experiment tracking, multi-output regression, multi-label on the distributed tier.
Each will be added as a numbered rule before it is built.
