# Medley-Waters: ML Algo Junction

Pick the ML algorithm that fits your application, then train and serve it on Ray
with the same three calls whatever the algorithm. Data can be any size and any
mix of numbers, categories, dates and free text, and a GPU is used automatically
when one is present. The rules are in [SPEC.md](SPEC.md).

What is in it (v0.28.0):

| Paradigm | Command | Section |
|---|---|---|
| Regression and classification (binary, multi-class, multi-label) on tables, text or both | `mw train`, `mw predict`, `mw serve` | [Command line](#command-line) |
| Not sure which of these you need? Point the agent at your data: it says what fits, asks what you need, and builds it. For tables it also tries the ideas of a language model of your choice | `mw agent` | [Let an agent try](#let-an-agent-try) |
| Check whether a table is safe to train on: leaks, repeated people or things, time order | `mw check` | [Check the data](#check-the-data-first) |
| Retrieval-augmented generation: ask your own documents | `mw rag` | [Ask your documents](#ask-your-documents-rag) |
| Recommendation systems | `mw recommend` | [Recommend items](#recommend-items-recommendation-systems) |
| Fine-tune a small language model on your own question-answer examples | `mw finetune` | [Fine-tune a model](#fine-tune-a-language-model) |
| Use tabular models, RAG and recommendations from Claude, Cursor or VS Code | `mw mcp` | [MCP](#use-it-from-claude-or-another-ai-agent-mcp) |

Python 3.10 or newer (tested on 3.13), Ray 2.50 or newer, on Linux and Windows
(both tested in CI) and macOS.
Installation is under [Install](#install).

## Command line

```bash
mw check data.csv --target price                            # would a score on this table be too good to be true?
mw agent my-data                                            # any file or folder: what can it do for you? A conversation, then a plan
mw train data.csv --target price --task regression          # picks the best algorithm, saves the model
mw train s3://bucket/events/ --target churned --task classification   # large data: distributed on Ray
mw train news.csv --target tags --label-sep "|"              # multi-label
mw predict mw-models/<model> test.csv -o predictions.csv    # all input columns + the target column
mw predict mw-models/<model> test.csv --ids-only -o submission.csv   # id column + target only
mw train data.csv --target price --explain                    # + SHAP feature importance and charts
mw predict mw-models/<model> test.csv --explain -o explained.csv   # + each column's SHAP contribution
mw train data.csv --target churned --tune-threshold           # tune the decision cutoff (classification)
mw train tweets.csv --target target --metric f1 --text-model   # + a fine-tuned language model (text)
mw serve mw-models/<model> --port 8000
mw info mw-models/<model>   |   mw algorithms   |   mw doctor
mw rag index ./docs   &&   mw rag ask "How long do refunds take?"   # ask your documents (RAG)
mw recommend train ratings.csv   &&   mw recommend predict mw-models/<model> --user 42   # recommendations
mw finetune train support.csv                      # adapt a small language model to your examples
mw mcp --root .                                    # let Claude / Cursor / VS Code use all of this (MCP)
```

Only the dataset and the target are required. By default `mw train` uses 5-fold
cross-validation (holdout above 50k rows), shows each score as mean ± spread, and
tries an ensemble of the top three models, keeping it only if it scores better
out-of-fold. `--cv N`, `--group-col COL`, `--time-col COL` and `--no-ensemble` change that.
Combined columns such as `Cabin = "B/0/P"` are split into typed parts, and ids like
`0013_01` give group-size and member features automatically
(`--no-feature-engineering` to turn off). `mw train --help` lists the options:
`--algorithm`, `--candidates`, `--tune N`, `--metric`, `--device`, `--drop`,
`--id-columns`, `--text-columns`, `--column-type COL=TYPE`, `--ensemble-size K`,
`--validation-data`, `--distributed`, `--ray-address`, `-o` and more. `--task` is
optional: it is inferred from the target. Every command also takes `--json`.

### Check the data first

A model can score 0.97 in cross-validation and fail in real use, because the table gives the
answer away. `mw check` looks for that, and `mw train` prints its warnings before it trains:

```
$ mw check loans.csv --target defaulted
  ! collection_fees_charged alone predicts defaulted far better than any other column.
    Is collection_fees_charged already known at the moment you want to predict defaulted? If not:
    --drop collection_fees_charged
```

It finds columns known only after the answer, targets that are an exact sum or product of
other columns, several rows of one person or thing, and time order. It changes nothing: the
questions are yours to answer. `--new-data FILE`, a sample of the rows you will predict,
answers some of them. Two options of `mw train` deal with the last two:

- `--group-col patient_id` never puts rows of one patient in training and validation at once.
- `--time-col date` tests every model on later rows than those it trained on. Use it when the
  model will predict the future.

How it works, what it found in 53 public tables, what it misses, and the alternatives:
[docs/data-check-how-it-works.md](docs/data-check-how-it-works.md).

### Let an agent try

`mw agent` takes any file or folder. It recognises a table to predict from, a list of who bought what, documents, and
questions with answers. If it is not sure, it asks. Then it asks the few things that data cannot tell, shows the plan, and after your OK it
runs the ordinary command for it, which you can read and run again by hand:

```bash
mw agent my-folder                            # what is this good for? It looks, and asks
mw agent train loans.csv                      # predict a column (regression or classification)
mw agent recommend purchases.csv              # recommend items to people
mw agent rag ./docs                           # answer questions from documents
mw agent finetune support.csv                 # teach a small language model, if that is worth it
```

**The rule:** with `agent` in front you get help: questions, a plan, and a result that was compared with the plain command.
Without it (`mw train`, `mw recommend`, `mw rag`, `mw finetune`) you do it yourself. These options work with all of them:

```bash
mw agent train loans.csv --llm ollama:qwen3.5:9b    # a model on your own machine
mw agent train loans.csv --llm anthropic            # or Claude, OpenAI, any OpenAI-compatible server, or none
mw agent recommend purchases.csv --yes              # ask nothing, take the usual answers (train then needs --target)
mw agent rag ./docs --max-hours 1                   # less time
mw agent rag --help                                 # all options of this one
```

No language model is needed for that. For a table to predict from, one can bring ideas. It proposes new columns, columns to leave out and algorithms. Plain code does the rest: it runs the
data check first, locks a fifth of the rows away, keeps an idea only if its gain is clearly larger than luck, and
finally trains plain `mw train` with the same time. You get the model that is better on the locked rows, and a report
that says whether the ideas helped.

**The ideas are experimental:** on ten public tables, good ones helped on two, by about 1%. The checks, the locked test
and the comparison are useful with any model, or with none.

An online model sees column names and summary numbers of a table, never its rows. For documents and fine-tuning it needs
texts from your data; the question or the plan says so before anything is sent. Which model
to choose (also for a PC with 16 GB), what we measured and the alternatives:
[docs/agent-how-it-works.md](docs/agent-how-it-works.md).

**With Claude, Cursor or VS Code** you need no key and no local model: add [`mw mcp`](#use-it-from-claude-or-another-ai-agent-mcp)
and say "run a study on loans.csv, I want to predict defaulted". The assistant brings the ideas, and the same rules
apply to it. With your own ideas, use `mw study start`, `try` and `finish`.

A new column can also be given by hand: `mw train loans.csv --target defaulted --formula "burden = loan / income"`.

### Explanations, thresholds and text

SHAP explanations are off by default (`pip install "medley-waters[explain]"`).
`--explain` on `mw train` saves which columns drive the predictions to
`explanations/` in the model folder. On `mw predict` it adds `shap_<column>` values
that add up to each row's prediction or probability. Tree and linear models are
explained exactly and fast. Other models use permutation SHAP, which is slower.

Threshold tuning is off by default. `--tune-threshold` on a classification target picks
the decision rule on out-of-fold predictions: one cutoff for yes/no targets, one per
label for multi-label, and class weights for multi-class. It optimises `--metric`
(F1 macro when that metric ignores the cutoff), or a metric you name
(`--tune-threshold accuracy`). The rule is kept only if it also wins on held-out
out-of-fold rows, and `mw predict` and `mw serve` apply it. It needs cross-validation,
so it does nothing with `--cv 0`.

Free-text columns (reviews, tweets, descriptions) get two optional upgrades from the
`text` extra (`pip install "medley-waters[text]"`). Without it, text is TF-IDF as before.

- **Sentence embeddings, automatic.** With the extra installed, `--algorithm auto`
  scores TF-IDF, sentence embeddings (`BAAI/bge-small-en-v1.5`, fast on a CPU) and both
  together on the same folds, and keeps embeddings only if they win. `--text-features
  tfidf|embeddings|both` chooses yourself, `--embedding-model NAME` picks another
  Hugging Face model. Each text is encoded once per run.
- **A fine-tuned language model, opt-in.** `--text-model` (default `distilroberta-base`,
  or `--text-model NAME`) adds a pretrained language model, fine-tuned on your rows, to
  the comparison. Every row is written as text (`text: ... | keyword: ... | location:
  ...`), so the other columns help too. It competes on the same folds, can join the
  ensemble, and is kept only if it wins. It uses a GPU automatically and is slow without
  one (minutes per fold on a CPU even for a few thousand short texts).

PyTorch itself comes with the core install (see [Install](#install) below).

Binary targets also report `f1`, the F1 of the positive (second) class, which is what
most competitions call "F1": `--metric f1 --tune-threshold` optimises it directly.

Regression targets are profiled before training. When the target is non-negative with
many zeros (clicks, claims, sales), the comparison also tries Tweedie-loss LightGBM and
XGBoost; when a few extreme rows dominate the spread, it also tries Huber-loss versions.
Squared error is always tried too, and every loss competes on the same folds and metric
(`rmse` unless you pass `--metric`), so an ordinary dataset trains exactly as before.
`mw train` prints the detected shape and the chosen loss; zero-heavy targets also report
`tweedie_deviance` (`--metric tweedie_deviance` selects on it).

Positive, right-skewed targets (prices, incomes, sizes) also report `rmsle`, the RMSE of
log(1 + y), where a 10% miss costs the same on a cheap row as on an expensive one. If your
score works that way (e.g. "RMSE between the logarithms of the predicted and observed
price"), pass `--metric rmsle`: every model then trains on log(1 + target) and predicts
back in the target's units (`--target-transform log|none` to choose yourself).

More engineered features, all generic:

- Rating-scale columns (`Po/Fa/TA/Gd/Ex`, `Low/Medium/High`, `Poor ... Excellent`, ...) get an
  ordered version `<col>__ord` next to the category. A column is ordered only if every
  value is on one known scale (`--no-ordinal`, `--ordinal-skip COLS`).
- With two or more year columns, each gets years-before the latest one, e.g.
  `YearBuilt__years_to_YrSold` (the age when sold).
- Columns whose names end in the same word (`...SF`, `...Bath`, `..._amount`) can be
  summed into `sum_<word>`; columns named as totals are left out.
- Linear models get log(1 + x) for skewed non-negative numbers (`--no-skew-fix`).
- Linear, kernel and neural models keep far-out values within wide limits around the
  training data, so one mistyped number in a new row cannot give a wild prediction
  (`--no-limits`; see [the guide](docs/tabular-how-it-works.md#8-extreme-values-in-new-rows)).

`--algorithm auto` keeps the scale, year and sum features only if they improve the
cross-validated score of a tree and a linear reference model (`--no-feature-check` to
skip), and the best linear model always joins the ensemble candidates, kept only if the
blend beats the best single model.

Neural tabular models are part of the core install and compete in `--algorithm auto`
like every other candidate (same folds, kept or blended only if they help):

- **TabICL v2** (`tabicl`), a pretrained tabular foundation model. It learns from your
  rows in context, with no training, and is strongest on small and medium data. Its
  weights (BSD-3) download once from Hugging Face.
- **TabM** (`tabm`), one network holding an ensemble of 32 MLPs, trained with early
  stopping. Scales to large data.

Both use a GPU when one is present. On a CPU, auto mode adds TabICL up to 3,000 rows and
TabM up to 20,000 rows, so runs stay bounded (100k and 1M rows with a GPU). `--neural on`
adds them whatever the size, `--neural off` leaves them out, and `--algorithm tabicl`
or `--algorithm tabm` trains one alone.

Gradient-boosted trees (LightGBM, XGBoost and CatBoost, all in auto mode with the
`boosting` extra) choose their own number of trees by early stopping on a slice of their
training rows, use every CPU when they train alone, and CatBoost encodes categorical
columns itself. Two options change what training does with them:

- `--tune N` starts from the default settings and then lets Optuna's TPE pick the next
  settings to try from the scores so far (`--search random` for plain random sampling).
- `--final bag` keeps the 5 models cross-validation already trained and averages them,
  instead of training once more on all rows. Often slightly more accurate, 5 times slower
  to predict. See [docs/tabular-how-it-works.md](docs/tabular-how-it-works.md).

Auto mode also tries three target-aware feature groups (arithmetic pairs of numeric
columns, out-of-fold target encoding of categories, values relative to their category's
mean) and keeps each only where cross-validation shows it helps, separately for tree
models and for linear/neural models. `--features GROUPS` forces them on.

Example (Kaggle House Prices, scored on RMSE of log price):

```bash
mw train train.csv --task regression --target SalePrice --drop Id --metric rmsle --tune 70
```

## Ask your documents (RAG)

`mw rag` answers questions from your own files with citations. Install the extra once:
`pip install -e ".[rag]"`.

```bash
mw rag index ./docs                          # PDF, DOCX, HTML, Markdown, text, CSV, JSON
mw rag ask "How long do refunds take?"       # answer + cited sources
mw rag chat                                  # follow-up questions remember the conversation
mw rag search "error E1042"                  # just the best passages, no LLM
mw agent rag ./docs --questions real.csv     # find the setup that finds the most in your documents
mw rag eval --name base                      # score the setup on questions generated from your docs
mw rag compare base other                    # two eval runs side by side
mw rag trace                                 # every step of the last answer
mw rag serve --port 8000                     # HTTP endpoint on Ray Serve
```

Re-running `mw rag index` only processes files that changed (new, edited or deleted),
and cached answers are dropped when the documents change.

How a question is answered:

- **Hybrid search.** Keyword search (BM25) finds exact names, codes and numbers;
  vector search (`BAAI/bge-small-en-v1.5`) finds passages that mean the same thing in
  other words. The two lists are merged (reciprocal rank fusion) and a reranker
  (`cross-encoder/ettin-reranker-17m-v1`, 17 million parameters, under a second per question on a CPU)
  reads each candidate with the question to pick the best 10.
- **Modes.** `--mode fast` does one search and one answer. `--mode agent` lets the LLM
  search several times (new words, narrower sub-questions, or an exact name or code)
  before answering, using the model's native tool calls when it has them.
  `--mode auto` (default) starts fast and switches to agent when the best passage looks
  weak or the LLM says the passages are not enough. `--mode full` skips search and gives
  the LLM the whole collection (`mw rag info` says whether it fits). The last line of
  `mw rag ask` says which mode ran and why.
- **Any LLM.** `--llm auto` (default) uses Ollama if it is running, else Claude or
  OpenAI if `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` is set, else a small local
  Hugging Face model (`Qwen/Qwen3.5-2B` on a CPU, `Qwen/Qwen3.5-4B` on a GPU). Choose
  yourself with `--llm ollama:qwen3.5:4b`, `--llm anthropic`, `--llm openai:gpt-5-mini`,
  `--llm hf:Qwen/Qwen3.5-0.8B`, or `--llm extractive` (no LLM). `--local-only` keeps
  documents on your machine. The built-in 2B model answers multi-step questions far
  better than the old 1.5B one (9 of 12 HotpotQA questions right against 4), but takes
  1-2 minutes per agent answer on a CPU; Ollama or an API model is faster.
- **Caches and memory.** Repeated questions come from the answer cache; `chat` and
  `ask --session NAME` remember the last 6 exchanges and rewrite follow-ups like "and
  when does it close?" into a full question. `--semantic-cache` and
  `--long-term-memory` are opt-in. `mw rag forget` clears a conversation.

Every stage can be changed. Flags cover the common ones (`--embedder`, `--chunk-size`,
`--chunk-overlap`, `--chunking`, `--no-bm25`, `--reranker NAME|none`, `--fusion`,
`--top-k`, `--max-steps`, `--escalate-below`, `--device`); `mw rag init` writes a
`rag.yaml` with every setting at its default, and `mw rag index --config rag.yaml`
uses it. The index folder (`./mw-rag-index`, or `--index DIR`) keeps the settings, so
`ask`, `chat` and `serve` need no flags.

```python
from medley_waters import rag

r = rag.index("./docs")                          # or rag.load("mw-rag-index")
out = r.ask("How long do refunds take?")
print(out["answer"]); print([s["source"] for s in out["sources"] if s["cited"]])
r.evaluate(n_questions=30)                        # recall@k, MRR, faithfulness
```

**Learn how it works, and measure it.** Each technique below is opt-in (except tracing),
explained step by step in [docs/rag-how-it-works.md](docs/rag-how-it-works.md), and
measurable with `mw rag eval` + `mw rag compare`:

| technique | flag | what it does | costs |
|---|---|---|---|
| Tracing (on by default) | `mw rag trace` | records every step of an answer: queries, BM25/dense/fused/reranked scores, prompts, replies, tokens, agent decisions; optional OpenTelemetry or Langfuse export (`--trace-export`) | nothing noticeable |
| Study ([how it works](docs/rag-study-how-it-works.md)) | `mw agent rag DOCS`, or `mw rag study DOCS` | compares passage sizes, ways to search, search models and rerankers on your documents, scores the best one once on locked questions against plain `mw rag index`, and builds the better index | 20 or more questions (yours, or written by an LLM), and ten minutes to some hours |
| Richer evals | `mw rag eval --name X` | context precision and recall, faithfulness, answer relevance, LLM-as-judge correctness, cost per answer; `mw rag compare A B` | judge calls at eval time |
| Contextual retrieval | `index --contextual` | an LLM writes a short "what this chunk is about" for each chunk before BM25 and embedding | 1 LLM call per chunk, at indexing |
| Corrective RAG | `--corrective` | grades passages, re-searches when none helps, checks the answer and repairs unsupported sentences | 2-4x LLM calls |
| Sentence-level citations | `--verify [--verifier nli]` | checks each sentence against the sources it cites, flags unsupported ones | 1 LLM call (or a small local NLI model) |
| LLM reranking | `--reranker llm` or `llm:pointwise` | the LLM ranks the passages instead of the cross-encoder | ~3 (listwise) or 20 (pointwise) LLM calls per search |
| ColBERT late interaction ([how it works](docs/colbert-how-it-works.md)) | `index --colbert`, `--reranker colbert` | one vector per token instead of per chunk; a query matches token by token (MaxSim) as a third retriever or a reranker | ~50-100x the space of dense vectors; no LLM calls |
| ColPali page images ([how it works](docs/colpali-how-it-works.md)) | `index --visual`, `--source pages\|both` | searches rendered PDF pages and images, so tables, charts and scans are found without text extraction; a vision model (Claude, OpenAI, Ollama, Qwen3-VL) reads the pages | `visual` extra; about 12 s per page on a CPU, well under 1 s on a GPU |
| Exact-text search ([agentic RAG](docs/agentic-rag-how-it-works.md)) | on in agent mode; `mw rag search --exact` | the agent can look up an exact name, number or code (like grep) as well as search | none |
| Question splitting for reranking | `--decompose` | the LLM splits a many-condition question into parts; search uses the whole question, the reranker scores each passage against every part | 1 LLM call per question, reranker 2-3x |
| Do you need RAG? | `--mode full`, `--long-context auto` | small collections go to the LLM whole instead of searched; `mw rag info` says whether yours fits | every question pays for the whole collection |
| Sufficient context | `--abstain` | after answering, the LLM checks the sources were enough; if not, the agent searches more, then the answer says what is missing instead of guessing | 1-2 LLM calls |

The rules are SPEC section Q. HyDE, Graph-RAG, multi-query search, RL-trained search
agents and late chunking are not planned: the
[research check](docs/agentic-rag-how-it-works.md#what-we-chose-not-to-build-and-why)
explains why. Optional next steps
are in the [RAG roadmap](#rag-roadmap-optional-next-steps).

## Recommend items (recommendation systems)

Give `mw recommend` a log of who interacted with what: one row per event with a user id,
an item id and, optionally, a rating, click flag or count and a time. It finds the
columns, works out whether the values are ratings (explicit) or clicks/plays (implicit),
compares popularity, item-kNN, EASE, ALS, BPR and two neural models (a two-tower network
that reads your item and user columns, and SASRec in its eSASRec form, a transformer over
each user's history in time order) on a time split (train on the past, test on the latest 20%), and
keeps the best. No extra install is needed. On a CPU each neural model trains for at most
10 minutes; `--neural off` skips them. `--split last` tests "what comes next" instead
(sessions, playlists), the task SASRec is built for.

```bash
mw recommend train ratings.csv --items movies.csv --users users.csv
mw recommend predict mw-models/ratings-recommender-<time> --user 42          # top 10, titles shown
mw recommend predict MODEL --items 1193,661                                   # anonymous history
mw recommend predict MODEL --all-users -o recommendations.csv                 # user_id, rank, movie_id, score
mw recommend similar MODEL 1193
mw recommend serve MODEL          # POST {"user": "42"} | {"items": [...]} | {"similar_to": "1193"}
```

`--items` (titles, descriptions, genres) lets brand-new items be recommended by their
description and puts titles next to ids; `--users` helps new users when it measures
better than plain popularity. Ids come back spelled as in your file. On MovieLens-1M the
time split picked item-kNN (NDCG@10 0.253 vs 0.227 for popularity) and a random split
picked EASE (0.375). [How it works and what it measured](docs/recommend-how-it-works.md);
rules in SPEC section U. The neural models: [how they work](docs/recommend-neural-how-it-works.md).

Shops and music, where people buy or play the same things again, are detected (20%+ of
events repeat a user-item pair): then already-had items may be recommended and a
repeat-purchase model joins (Instacart next basket: NDCG@10 0.410 vs 0.193 for ALS).
Catalogues above 20,000 items use a sparse EASE. After the first stage, a blend of the
best three models and a LightGBM ranker over their top 100 are tried and kept only when
they learned on earlier events and measure at least 1% better on later ones. Two dials trade a
little accuracy for variety or genre balance:

```bash
mw recommend train purchases.csv --items products.csv     # --repeats auto|on|off, --stage2 auto|off|blend|ranker
mw recommend predict MODEL --user 42 --diversity 0.3 --calibrate 0.3
mw recommend train ratings.csv --algorithm hstu           # opt-in, for a GPU
mw recommend train ratings.csv --items movies.csv --item-text-model qwen3
```

[Repeats, sparse EASE, second stage, dials, eSASRec and HSTU: how they work and what
they measured](docs/recommend-advanced-how-it-works.md).

**A score you can trust, and more settings.** `mw agent recommend` (without questions: `mw recommend study`) locks the latest 20% of the
events away, tries about thirty more settings on the earlier ones, mixes the best, and opens the locked
part once to compare the result with plain `mw recommend train`:

```bash
mw agent recommend purchases.csv --max-hours 1
```

On eight public datasets it was clearly better on four (1% to 55%, most in shops where people buy
rarely) and worse on none. [How it works, what it measured and the
alternatives](docs/recommend-study-how-it-works.md).

`mw recommend algorithms` lists every algorithm and `mw recommend info MODEL` describes a
trained one. From Python:

```python
from medley_waters import recommend

rec = recommend.train("ratings.csv", items="movies.csv")   # compare, pick, refit (Ray)
rec.recommend(user="42")                 # top 10 for a known user (seen items left out)
rec.recommend(items=["1193", "661"])     # for an anonymous history
rec.similar("1193")                      # items like this one
rec.save("mw-models/movies-recommender"); recommend.load("mw-models/movies-recommender")
recommend.serve("mw-models/movies-recommender")   # Ray Serve endpoint
```

## Fine-tune a language model

```bash
mw agent finetune support.csv        # is it worth it, or does something simpler do? Up to an hour
mw finetune check support.csv        # reads the data, tests memory, estimates time; trains nothing
mw finetune train support.csv        # LoRA fine-tuning, then a comparison with the original model
mw finetune predict mw-models/<model> new_questions.csv -o answers.csv   # all columns + the answer
mw finetune eval mw-models/<model> more_examples.csv                     # compare again on other data
mw finetune serve mw-models/<model>                                      # answer over HTTP
mw rag ask "..." --llm hf:mw-models/<model>/merged                       # use it in RAG
```

Give it a file with a question and an answer column (`question`/`answer`,
`prompt`/`completion`, `instruction`/`input`/`output`; others with `--prompt-col` and
`--answer-col`) or a `messages` column of conversations. mw tests what fits your GPU,
trains Qwen3.5-2B (or `--model NAME`) with LoRA, and then lets three contestants answer the
same held-out questions: the original model, the original model with a good prompt (an instruction
and your most similar examples), and the fine-tuned one. The verdict comes with a 95% interval, and says so
when fine-tuning was not needed.

**Is it worth it?** `mw agent finetune` (without questions: `mw finetune advise`) answers some of your own questions in several ways: with the answer of the most
similar example, with a plain classifier, with a good prompt, and after a small trial training (with `--llm ollama:MODEL`,
`anthropic` or `openai:MODEL` also with a stronger model). Plain rules then say which way to take, and give you the command
for it. The good prompt can be used by itself, without any training: `mw finetune predict <folder>/prompt new_questions.csv`.
How it works, what we measured and the alternatives: [docs/finetune-advice-how-it-works.md](docs/finetune-advice-how-it-works.md).

**Learning from scores (GRPO, experimental).** When you can check an answer more easily than
write a perfect one, let the model try several answers and learn from their scores:

```bash
mw finetune check tickets.csv --method grpo --reward json --start mw-models/<model>   # anything left to learn?
mw finetune train tickets.csv --method grpo --reward json --start mw-models/<model>   # continue from a fine-tuned model
```

`--reward` is `json` (valid JSON with the right fields and values), `exact_match`,
`word_overlap`, or your own `my_rewards.py:score`. mw first tries the reward on real answers
and trains nothing when it has nothing to teach. Afterwards it compares with the model you
started from, and warns when the reward went up but the answers got worse. In our GPU test it
added nothing after fine-tuning on good examples, so fine-tune first:
[docs/grpo-how-it-works.md](docs/grpo-how-it-works.md).

**Learning from a stronger model (distillation).** A big model is better, a small one is
faster and cheaper to run. When you have many questions but answers for only a few hundred, leave
the other answers empty. A big model learns from your answers and fills the gaps, then a small one
learns from both:

```bash
mw finetune train tickets.csv --model Qwen/Qwen3.5-4B -o teacher       # rows without an answer are skipped
mw finetune check tickets.csv --method distill --teacher teacher       # is the teacher good, and how long does it take?
mw finetune train tickets.csv --method distill --teacher teacher       # trains Qwen3.5-0.8B
```

The result is compared with the same small model tuned on your answers alone, so you see what
the teacher added. In our GPU test (300 answers, 3,000 questions without one) the small model went from
0.74 to 0.87 out of 1, about as good as its five times bigger teacher. The teacher's answers are in `teacher_answers.jsonl`, for you to read and correct:
[docs/distill-how-it-works.md](docs/distill-how-it-works.md).

`--max-hours H` keeps a run inside a time limit, and `--resume RUN` continues an interrupted
one. It needs Python 3.11 and, for the default model, an NVIDIA GPU (Unsloth lists 5 GB of
memory for it); without one a smaller model trains slowly on the CPU. On Linux it uses all
GPUs of the machine (`--gpus 1` for one): they split every batch, so the result stays
comparable and the run is shorter.

`mw finetune serve` also speaks the OpenAI chat format at `http://localhost:8000/<model>/v1`,
so programs written for that API can use your model. AI agents can check, train and ask
through [MCP](#use-it-from-claude-or-another-ai-agent-mcp).
[examples/finetune_kaggle.ipynb](examples/finetune_kaggle.ipynb) runs it on Kaggle's free
GPUs, [examples/grpo_kaggle.ipynb](examples/grpo_kaggle.ipynb) compares fine-tuning with and
without GRPO there, and [examples/distill_kaggle.ipynb](examples/distill_kaggle.ipynb) tests distillation. How it works, step by step, and which other methods exist:
[docs/finetune-how-it-works.md](docs/finetune-how-it-works.md).

```python
from medley_waters import finetune

finetune.advise("support.csv")["advice"]               # is it worth it?
finetune.check("support.csv")                          # what fits, how long it takes
model = finetune.train("support.csv", max_hours=2)
model.report["comparison"]["advice"]
model.predict("new_questions.csv")                     # a DataFrame
finetune.serve(model.folder)                           # Ray Serve endpoint
```

## Use it from Claude or another AI agent (MCP)

`mw mcp` is an [MCP](https://modelcontextprotocol.io) server: Claude Desktop, Claude
Code, Cursor or VS Code can then train models, predict, explain them, and search or ask
your documents, all on your machine. Install the extra once: `pip install -e ".[mcp]"`
(with `rag` for the document tools).

| Tool | What the agent can do |
|---|---|
| `rag_search` | best passages from your documents with their sources (the agent writes the answer) |
| `rag_ask` | medley-waters' own cited answer, with `mode`, `corrective`, `verify`, `reranker`, `llm`, `local_only` |
| `rag_index`, `rag_index_info` | build or update an index; describe it |
| `rag_study`, `rag_study_passages` | find the best setup for your documents, scored on locked questions (job); places to write such questions about |
| `inspect_data` | what a file or folder is good for, the next tool to call and what to ask you |
| `check_data` | reasons why a score on a table would be too good, with questions for you |
| `train_model` | `mw train` as a background job; returns a job id at once |
| `study_start`, `study_try`, `study_finish`, `study_info` | the assistant brings ideas for a table; plain code keeps those that clearly help and compares the result with plain `mw train` ([a study](docs/agent-how-it-works.md#8-bring-your-own-assistant)) |
| `job_status`, `list_jobs`, `cancel_job` | follow a job (last log lines, result), or stop it |
| `predict`, `explain` | predictions file + summary; SHAP ranking and one row's contributions |
| `recommend_train`, `recommend` | train a recommender (job); top items for a user, a list of items, or items similar to one, with optional diversity / genre-balance dials |
| `recommend_study` | a score on locked, later events, and more settings, with the assistant's own ideas (job) |
| `finetune_advise` | is fine-tuning worth it for these examples, or does a classifier, a good prompt or document search do? (job) |
| `finetune_check`, `finetune_train`, `finetune_predict` | what fits and how long it takes; fine-tune a language model and compare it with the original; answer questions with it (jobs) |
| `list_models`, `model_info`, `list_algorithms`, `workspace_info` | what is there |

The server only touches files inside its **workspace roots** (`--root`, repeatable).
Training can take longer than a client waits for one call, so it runs as a job in its own
process and the agent checks on it with `job_status`.

**Claude Desktop on Windows.** Edit `%APPDATA%\Claude\claude_desktop_config.json`
(Settings > Developer > Edit Config) and restart Claude Desktop. Use the `mw.exe` of your
virtual environment (`where mw` with the venv active prints it):

```json
{
  "mcpServers": {
    "medley-waters": {
      "command": "D:\\Learn\\Medley-Waters\\.venv\\Scripts\\mw.exe",
      "args": ["mcp", "--root", "D:\\Learn\\Medley-Waters"],
      "env": { "RAY_TMPDIR": "D:\\raytmp" }
    }
  }
}
```

**Claude Code** (PowerShell or any shell; options go before the name, `--scope user`
makes it available in every project):

```bash
claude mcp add --scope user --transport stdio medley-waters -- D:\Learn\Medley-Waters\.venv\Scripts\mw.exe mcp --root D:\Learn\Medley-Waters
claude mcp list        # shows medley-waters as connected
```

The server takes a few seconds to start (it imports Ray and PyTorch); if a client gives
up first, raise its startup timeout (Claude Code: `MCP_TIMEOUT=30000`).

Then ask, for example: *"Train a model on data\train.csv to predict SalePrice, then
predict data\test.csv and tell me which columns matter most."* or *"Search my documents
for the refund policy."* Other clients take the same command and arguments. To serve
over HTTP instead: `mw mcp --http --port 8765` (URL `http://127.0.0.1:8765/mcp`).
`npx @modelcontextprotocol/inspector mw mcp` opens a web page where you can call each
tool by hand. How it works, step by step: [docs/mcp-how-it-works.md](docs/mcp-how-it-works.md).

## Python

```python
import medley_waters as mw

mw.list_algorithms("classification")                 # browse (JSON-friendly, UI-ready)
mw.check_data(df, "label")["findings"]                # leaks, groups, time order
board = mw.compare("classification", X, y)            # leaderboard across algorithms
model = mw.train("classification", "lightgbm", df, target="label",
                 tune_options=mw.TuneOptions(num_samples=20))   # Ray Tune search
mw.train("classification", "xgboost", "s3://bucket/*.parquet", target="label")  # distributed
model.compute_importance(X)                           # SHAP importance (needs [explain])
model.explain(X_new)                                  # per-row SHAP contributions
model.save("artifacts/churn")
mw.serve("artifacts/churn", name="churn")            # Ray Serve: POST /churn
```

`mw.auto_train(...)` is what `mw train` runs (compare, cross-validate, ensemble);
`mw.load(path)` reloads a saved model. RAG and recommendations have their own modules,
`medley_waters.rag`, `medley_waters.recommend` and `medley_waters.finetune` (examples in their sections above).

## Install

PyTorch is part of the core install (for the neural tabular models). On Linux, pip's
default PyTorch is the CUDA build (2-3 GB); on a CPU-only Linux machine install the CPU
build first (Windows and macOS get the small CPU build by default):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only Linux
pip install -e ".[boosting,dev]"    # CPU machine
pip install -e ".[gpu,dev]"         # NVIDIA GPU machine on Linux (adds cuML)
python -m medley_waters doctor      # shows GPUs found and what to install
```

Full install (every optional feature) from a fresh clone:

```bash
# CPU machine: the CPU build of PyTorch first (Linux), then everything except cuML
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[all,excel,cloud,dev]"

# NVIDIA GPU machine (Linux): add "gpu" for cuML and "visual" for ColPali page-image search
pip install -e ".[all,gpu,visual,excel,cloud,dev]"
```

GPU notes (Linux, NVIDIA):

- Install the NVIDIA driver first and check that `nvidia-smi` works. Without it nothing
  can use the GPU; `mw doctor` tells you when a card is present but the driver is not.
- cuML comes from PyPI (`cuml-cu12>=25.10`, Python 3.10 to 3.13), so no extra index is
  needed. If pip still cannot find a wheel (an unusual platform or an older pip), install
  it from NVIDIA's index:
  `pip install --extra-index-url https://pypi.nvidia.com -e ".[all,gpu]"`.
- Without cuML everything still works: the scikit-learn models run on the CPU, and
  XGBoost, CatBoost, LightGBM and the neural models still use the GPU.

| Extra | Adds |
|---|---|
| `boosting` | XGBoost, LightGBM, CatBoost |
| `explain` | SHAP explanations (`--explain`) |
| `text` | sentence embeddings and fine-tuned language models (`--text-model`) |
| `rag` | `mw rag`: embeddings, reranker, local LLM, FAISS, PDF/DOCX reading, Claude and OpenAI SDKs |
| `mcp` | `mw mcp`: the MCP server for AI agents |
| `finetune` | `mw finetune`: TRL, PEFT, Datasets, bitsandbytes (Python 3.11 or newer) |
| `tracing` | sending `mw rag` traces to OpenTelemetry or Langfuse (local traces need nothing) |
| `visual` | `mw rag index --visual`: ColPali page-image search (colpali-engine, pypdfium2); not in `all` |
| `excel` | reading `.xlsx` files |
| `cloud` | `s3://`, `gs://`, `abfs://` data |
| `gpu` | `boosting` + cuML (NVIDIA GPUs, Linux; not in `all`) |
| `all` | `boosting` + `explain` + `text` + `rag` + `tracing` + `mcp` + `finetune` |
| `dev` | pytest and test helpers |
| `neural` | nothing: TabICL and TabM are now in the core; kept so old commands still work |

```bash
python examples/quickstart.py
python examples/mixed_data.py
pytest tests
pytest tests -m "not network"   # skip the tests that download Hugging Face models
```

GitHub Actions can run the tests on Windows and Linux (`.github/workflows/tests.yml`,
SPEC section CI). It only runs when started by hand, to save Actions minutes: Actions tab >
"tests" > "Run workflow", or `gh workflow run tests.yml --ref <branch>`.

## Architecture

```
src/medley_waters/
  core/
    paradigms.py      Paradigm enum: regression, classification (+ clustering, rag reserved)
    base.py           Estimator interface: fit / predict / predict_proba / save / load
    registry.py       AlgorithmSpec + Registry, plugin entry points
    targets.py        task detection from the labels, label encoding (multi-label too)
  algorithms/
    regression.py     built-in regression algorithms (one AlgorithmSpec each)
    classification.py built-in classification algorithms
    boosting.py       early stopping for LightGBM, XGBoost and CatBoost
    neural.py         TabICL and TabM for both paradigms (SPEC M)
    text.py           text_transformer: a fine-tuned language model (SPEC N)
  neural/
    tabicl_model.py   TabICL wrapper: device, threads, small saved models
    tabm_model.py     TabM training loop (early stopping, time budget)
    common.py         auto-mode row limits (--neural), shared torch helpers
  text/
    embed.py          sentence embeddings for free-text columns
    finetune.py       fine-tuning a pretrained language model on your rows
  data/
    schema.py         any input -> DataFrame; column type inference
    preprocess.py     type-aware pipeline (impute, encode, TF-IDF, dates)
    features.py       generic feature engineering (splits, ids, scales, years, sums)
    checks.py         the data check: leaks, groups, time (mw check, SPEC DC)
    timeorder.py      reading and ordering time columns
    formulas.py       new columns by formula (--formula, SPEC F-15)
    interactions.py   target-aware features (arithmetic pairs, target encoding)
    io.py             load a dataset from a file, folder, glob or URI
  devices.py          GPU detection, device policy (auto/gpu/cpu), install hints
  explain.py          SHAP explanations (--explain)
  cli.py              the `mw` command (thin layer over the Python API)
  agent_cli.py        the `mw agent` command
  study_cli.py        the `mw study` commands: a study step by step
  check_cli.py        the `mw check` command
  rag_cli.py          the `mw rag` commands
  recommend_cli.py    the `mw recommend` commands
  finetune_cli.py     the `mw finetune` commands
  ray_backend/
    auto.py           auto_train(): compare a shortlist, tune, ensemble, refit or bag
    train.py          train() and compare(): every fit is a Ray Tune trial (TPE search)
    validation.py     k-fold / holdout / group splits, out-of-fold predictions
    ensemble.py       average / weighted / stacked blends of the best models
    threshold.py      decision threshold tuning (--tune-threshold)
    distributed.py    large data: Ray Data + Ray Train XGBoost
    metrics.py        per-paradigm metrics and default optimisation target
    model.py          TrainedModel: estimator + params + metrics, save/load
    serve.py          one Ray Serve deployment that serves any TrainedModel
    _compat.py        Windows fix for Ray Tune snapshots (SPEC T-6)
  rag/                retrieval-augmented generation (SPEC Q)
    config.py         RagConfig: every stage's settings, rag.yaml
    loaders.py        PDF, DOCX, HTML, Markdown, text, CSV, JSON -> sections
    chunking.py       recursive / fixed / page chunking, token estimates
    contextual.py     contextual retrieval (--contextual)
    index.py          incremental index; Ray tasks for parsing, Ray Data for embedding
    embedders.py, bm25.py, store.py, retrieval.py   hybrid search + RRF + reranker
    late_interaction.py  ColBERT and the MaxSim engine (--colbert)
    visual.py         ColPali page-image search (--visual)
    llm.py            Ollama, Hugging Face, Claude, OpenAI, extractive
    prompts.py        answer, agent, rewrite and eval prompts
    pipeline.py       Rag: fast / agent / auto / full answering, caches, memory
    verify.py         sentence-level citation checks, sufficient context (--verify, --abstain)
    memory.py         answer cache and conversation memory (SQLite)
    trace.py          per-answer traces (mw rag trace), OpenTelemetry export
    evaluate.py       generated questions, recall@k, faithfulness, LLM judge
    questions.py      questions that know where their answer is written (mw rag study)
    study.py          compares setups, scores the best on locked questions (mw rag study)
    storage.py        file helpers that behave the same on every OS
    serving.py        Ray Serve deployment
  recommend/          recommendation systems (SPEC U)
    data.py           reading interaction logs, finding columns, explicit vs implicit, splits
    models.py         popularity, item-kNN, EASE, ALS, BPR, repeat-purchase model
    neural.py         two-tower, SASRec (eSASRec) and HSTU
    cold.py           new items and new users (item and user columns)
    stage2.py         blend of the best models and a LightGBM ranker
    rerank.py         diversity and genre-balance dials
    evaluate.py       ranking and ranking metrics (NDCG@10, recall, ...)
    recommender.py    train, select, save and use a recommender
    periods.py        cutting events by time: learn, then test on what came next
    later.py          score a trained recommender on later events
    study.py          mw recommend study: locked latest events, more settings, a mix
    serving.py        Ray Serve deployment
  finetune/           LLM fine-tuning (SPEC FT)
    settings.py       every option once: flags, saved settings, JSON description
    data.py           recognising columns, cleaning, leak-free split
    chat.py           chat template -> tokens; which tokens count in the loss
    hardware.py       precision, fit test, model loading (4-bit too)
    worker.py         the Ray Train job: fit, baseline, train (TRL), test, save
    launch.py         check(), train(), resume(): start the job, build the report
    recipe.py         the good prompt: an instruction and the most similar examples
    advice.py         mw finetune advise: is it worth it? Simple ways, prompts, a trial training
    grpo.py           learning from scores: writing answers, trying the reward, GRPO (TRL)
    distill.py        learning from a stronger model: who answers what, writing, the three jobs
    rewards.py        built-in rewards, your own functions, combining them
    evaluate.py       comparison with the original model, scores, bootstrap intervals, verdict
    model.py          a saved model: predict, evaluate, info
    team.py           several GPUs: sharing work, agreeing, combining results
    serving.py        Ray Serve deployment, OpenAI chat format
    progress.py       progress.jsonl
  agent/              the agent (SPEC AG)
    kinds.py          what is this data good for?
    door.py           the front door: the conversation that ends in a plain command
    study.py          the rules: locked test, keep rule, rival, budget, record
    ideas.py          what the language model sees and proposes; the fixed plan
    talk.py           the conversation about what you need
    models.py         choosing a language model; which are online or small
    report.py         report.md
  mcp_server/         `mw mcp`: MCP server for AI agents (SPEC P)
    server.py         the tools (RAG in process, tabular work as jobs)
    jobs.py           background jobs: child processes, logs, cancel
    paths.py          workspace roots: which paths a tool may touch
benchmarks/           scripts that produced the measured numbers in docs/
docs/                 step-by-step "how it works" guides with measurements
examples/             quickstart.py, mixed_data.py, finetune_kaggle.ipynb, grpo_kaggle.ipynb,
                      distill_kaggle.ipynb
tests/                pytest suite; the acceptance criteria for SPEC.md
```

### 1. One estimator interface
Every algorithm is wrapped as an `Estimator` (`fit`, `predict`, `predict_proba`,
`save`, `load`). `SklearnStyleEstimator` covers scikit-learn, XGBoost, LightGBM,
CatBoost and most tabular deep-learning libraries. Ray code only sees this
interface, so adding an algorithm never touches training or serving.

### 2. A registry of `AlgorithmSpec`s
Each algorithm is a declarative spec: name, paradigm, family, description,
default params, a Ray Tune search space, and optional dependencies. `describe()`
returns plain JSON, which is exactly what a future no-code UI will render as a
picker and a hyper-parameter form.

Clustering slots in the same way. A package (internal or third-party)
exposes `register(registry)` under the `medley_waters.algorithms` entry point
and its algorithms appear in `mw.list_algorithms()`. New paradigms also add
their metrics in `metrics.py`. RAG is a pipeline rather than a trained estimator,
so it has its own module (`medley_waters.rag`) and serving payload.

### 3. Training on Ray
```
driver ──ray.put(data)──▶ Ray Tune ──▶ N trials (Ray actors, cpu/gpu per trial)
                                     └─ fit per fold → out-of-fold predictions → score
       ◀── leaderboard ── optional TPE tuning of the winner, ensemble of the top K
       ◀── refit on all rows, or average the fold models (--final bag) ──▶ TrainedModel
```
A single fit is just a 1-trial run, so "train", "tune" and "run on a cluster"
share one code path. Pointing `ray.init(address=...)` at a cluster scales it out.

### 4. Serving on Ray Serve
`mw.serve(model_or_path, name=..., num_replicas=1 | "auto")`
- `GET /<name>` returns algorithm, metrics, features, classes
- `POST /<name>` with `{"instances": [[...]] | [{...}], "return_proba": true}`

## Algorithms in v0.17

| Family | Regression | Classification |
|---|---|---|
| Linear | ridge, elastic_net | logistic_regression |
| Tree ensemble | random_forest | random_forest |
| Gradient boosting | hist_gradient_boosting, xgboost\*, lightgbm\*, catboost\* | same |
| Other losses | lightgbm_tweedie\*, xgboost_tweedie\*, lightgbm_huber\*, xgboost_huber\* | |
| Kernel | svr | svc |
| Neural | tabicl, tabm, mlp (sklearn) | same |
| Language model | text_transformer\*\* | text_transformer\*\* |

\* optional install (`.[boosting]`); shows `available: false` until installed.
\*\* optional install (`.[text]`); opt-in for `--algorithm auto` via `--text-model`.
`mw algorithms` prints this list with what is installed on your machine.

Recommendation (`mw recommend algorithms`): popularity, recent_popularity, item_knn,
ease, sparse_ease, als, bpr, repeat_knn, two_tower, sasrec, and hstu (opt-in, for a GPU).

## Data, tasks and GPUs
- **Any input:** NumPy, sparse, DataFrame, rows, records, a list of strings, a Ray
  Dataset, or Parquet/CSV/JSON paths. Column types are inferred and can be overridden.
- **Automatic preprocessing** per algorithm: imputation, scaling only where it helps,
  one-hot or ordinal categories, TF-IDF and/or sentence embeddings for text, date parts. Saved inside the model,
  so serving takes raw records.
- **Any labels:** strings, ints or bools come back exactly as given.
- **Binary, multi-class and multi-label** classification, detected from the labels.
  Multi-label takes a list of labels per row (`[["news", "tech"], []]`), a 0/1 matrix,
  or several target columns (`target=["red", "blue"]`), and works with every
  classifier (natively for random forest, XGBoost, MLP and TabM; one model per label otherwise).
- **Large data:** Ray Datasets, file paths, or data over 2 GB go to Ray Train
  (distributed XGBoost now, LightGBM next).
- **GPU:** `device="auto"` (default) uses a GPU when Ray has one and the algorithm has a
  GPU build (XGBoost, CatBoost, LightGBM-GPU, cuML for scikit-learn models, TabICL, TabM). If a GPU fit
  fails it retries on the CPU and records why. `MW_DEVICE=cpu` turns GPUs off everywhere.

## Troubleshooting

**Windows: `PermissionError: [Errno 13]` in `...\driver_artifacts\experiment_state-*.json`.**
Ray Tune rewrites its experiment snapshot while its own background copy (or a virus
scanner) still has the file open, which Windows does not allow. medley-waters now waits
for the copy and retries (SPEC T-6). If you still see it, move Ray's temp folder out of
`AppData\Local\Temp` to a short path before training:

```bat
set RAY_TMPDIR=D:\raytmp
mw train ...
```

(PowerShell: `$env:RAY_TMPDIR = "D:\raytmp"`.)

## Roadmap (proposed)
- **Neural tabular on the distributed tier:** TabM with Ray Train `TorchTrainer` for
  multi-GPU; more foundation models as permissive licences appear.
- **Distributed LightGBM** and hyperparameter search on the distributed tier.
- Text embeddings and language models on the distributed tier.
- **Early stopping of tuning trials** (ASHA) on top of the TPE search that `--tune` uses now.
- **GPU-only tabular models** to measure on a real NVIDIA machine: TabDPT, RealMLP, and
  Qwen3-Reranker / Qwen3-Embedding for `mw rag`.
- **Agent:** a UI.
- **Clustering** as a plugin pack on the same registry.
- **Fine-tuning:** models split across GPUs. DPO when
  someone has preference data.
- **RAG:** see the [RAG roadmap](#rag-roadmap-optional-next-steps) below.
- Model registry / experiment tracking (MLflow), then the no-code UI on top of
  `list_algorithms()` + `train()` + `serve()`.

### RAG roadmap (optional next steps)

Built: ColBERT late interaction (`--colbert`) and ColPali page-image search (`--visual`),
see the table above. Possible follow-ups there: PLAID's 2-bit residual compression of
token vectors, token pooling (fewer vectors per page or chunk), and similarity heat maps
that show where on a page each query word matched.

Further options, each to be measured with `mw rag eval` before it becomes a default:

- **Parent-child chunks:** search small chunks for precision, give the LLM their larger
  parent section for context.
- **SPLADE:** learned sparse retrieval (keyword search with learned term weights and
  expansion), as a third retriever or a BM25 replacement.
- **Metadata filtering:** restrict a search by source, folder, date, page or custom tags.
- **Deep-research mode:** a longer agent loop that plans, searches many times, and writes
  a cited report instead of a short answer.
- **Prompt-injection guard:** detect and neutralise instructions hidden inside documents
  before they reach the LLM.
- **Per-user access control:** documents carry permissions and each search only sees what
  the asking user may read.
- **Reasoning query rewrites:** for "why/how" questions, let the LLM write out its
  reasoning as the search query (large gains on the BRIGHT benchmark with a strong LLM).
- Also still open: Chroma as a vector store.

## License

[Apache License 2.0](LICENSE). Copyright 2026 C Ameya Manas.

The models and datasets that mw downloads have their own licenses; check them before
commercial use.
