# How the agent works (`mw agent`)

Point it at a table. It asks what you need, checks the data, tries the ideas of a language model, and tells you
whether they beat plain `mw train`. The language model only *proposes*. Plain code measures, decides and
writes the report. This page explains why, how to choose a model (also for a PC with 16 GB of memory), what we
measured, and what else could have been done. The rules are SPEC AG-1 to AG-14; the code is in
[`agent/`](../src/medley_waters/agent/).

**The ideas part is experimental** ([section 5](#5-measured)). The checks, the locked test and the comparison are not.

- [1. Using it](#1-using-it)
- [2. What happens, step by step](#2-what-happens-step-by-step)
- [3. Three ways in which an agent fools you](#3-three-ways-in-which-an-agent-fools-you)
- [4. Which language model](#4-which-language-model)
- [5. Measured](#5-measured)
- [6. The alternatives](#6-the-alternatives)
- [7. What it cannot do yet](#7-what-it-cannot-do-yet)
- [8. Bring your own assistant](#8-bring-your-own-assistant), or your own ideas

---

## 1. Using it

```bash
mw agent loans.csv                                   # a conversation, then a plan, then your OK
mw agent loans.csv --llm ollama:qwen3.5:9b           # a model on your own machine
mw agent loans.csv --llm anthropic                   # Claude (needs ANTHROPIC_API_KEY)
mw agent loans.csv --llm none                        # no language model: a fixed plan of simple ideas
mw agent loans.csv -t defaulted --yes --goal "decide on the day they apply"    # no questions asked
mw agent --resume mw-models/agent-defaulted-20261225-101500                    # after an interruption
```

The conversation asks four things: what to predict, what for and *when*, which mistakes cost the most, and whatever
the [data check](data-check-how-it-works.md) found. You can answer in your own words ("we decide at the
counter, the fees come later") and ask questions back. Without a language model the same questions take plain answers.
Nothing is trained before you have seen the plan and said yes.

The result is a folder:

| File | What it holds |
|---|---|
| `report.md`, `report.json` | the verdict, what was assumed, every experiment, the final test, commands to repeat it with `mw train` |
| `model/` | an ordinary model for `mw predict` and `mw serve` |
| `log.jsonl` | one line per step, for a UI or for you |
| `study.json` | the state, for `--resume` |

In Python: `agent.run(df, "defaulted", llm="ollama:qwen3.5:9b")`. Ideas can also come from Claude, Cursor or VS Code,
or from you: see [section 8](#8-bring-your-own-assistant).

## 2. What happens, step by step

1. **The data check** looks for columns that give the answer away, repeated people, and time. If you do not know an
   answer, the careful choice is taken and stands at the top of the report.
2. **A fifth of the rows is locked away.** The latest ones if you predict the future, whole people if new people will come.
3. **Ideas come in batches of up to eight**: a new column by formula (`loan / income`), columns to leave out,
   another algorithm. The model sees column names, types, summary numbers and the results so far.
4. **Each idea is measured** with a quick tree model on the same five folds as the table without it. It is kept only if
   the gain is clearly larger than luck, and if it holds on other folds too. Luck is measured: eight shuffled copies of
   real columns, which mean nothing, are tried first, and an idea has to beat what they do.
5. **The final comparison.** The table with the kept ideas and the plain table each get a full `mw train`, with the same
   time in total. Both are scored on the locked rows, once.
6. **You get the better one**, trained on all rows, with an honest sentence: helped, did harm, or no clear difference.

A formula is read by a small parser that knows column names, numbers, arithmetic, comparisons and a few
functions. It is not Python, and text from a language model never runs as code.

## 3. Three ways in which an agent fools you

**It tries many things and reports the best.** Try 40 useless columns, and one will look good by luck. In our first
trials, random formulas that were kept "if better at all" looked 0.7% better in cross-validation and were
worth nothing on new rows. That is what the shuffled columns, the
two standard errors and the second set of folds are for. The same happens to
much bigger agents: [Toledo et al. (2025)](https://arxiv.org/abs/2507.02554) found that picking the final solution by its
validation score instead of its true score costs research agents 9 to 13 points of medal rate on Kaggle tasks.

**It finds the leak.** An agent that maximises a score loves a column that gives the answer away. So the check runs
before the first idea, and no language model can overrule it.

**It is compared with nothing.** "The agent reached 0.86" means little if `mw train` alone reaches 0.86 in the same
time. So the plain run is always part of the study, and it is delivered if it wins.

## 4. Which language model

The checks, the test and the report are the same with every model. The model decides only how good the ideas are.

| You have | `--llm` | Notes |
|---|---|---|
| A key for Claude or OpenAI | `anthropic`, `openai:MODEL` | the best ideas, and nothing to install. It sees column names, types and summary numbers, never rows (example values only with `--share-examples`) |
| A server for bigger models (vLLM, LM Studio, llama.cpp) | `openai:MODEL --llm-url http://HOST:PORT/v1` | anything with an OpenAI-compatible address |
| **A PC with 16 GB of memory** | `ollama:qwen3.5:9b` | `ollama pull qwen3.5:9b`, a download of 6.6 GB. See below |
| A PC with 8 GB | `ollama:qwen3.5:4b`, or `none` | the conversation works; ideas rarely help |
| Nothing | `none` | a fixed plan of ratios and differences |

`auto`, the default, takes Ollama if it runs, then a key if one is set, then a local model if there is a GPU, else `none`.
It never downloads a model by surprise.

**On 16 GB.** We tried two models on a machine with 15 GB of memory, 4 CPU cores and no graphics card:

| | Qwen3.5 9B | Gemma 4 26B, compressed to 11 GB |
|---|---|---|
| Memory while it runs | about 9 GB | about 14 GB; it was stopped once for lack of memory |
| Speed | 3 tokens per second | 5 alone, 2.5 once the experiments need memory too |
| A batch of eight ideas | 1 to 2 minutes | 1 to 2 minutes |
| An answer in the conversation | 45 seconds | not tried |

So take the 9B model. Gemma 4 26B is an 18 GB download in Ollama, too large here; on 32 GB it is worth a try. A PC with
faster memory than our cloud machine will also be faster.

Three things in mw make this fit. The model and the experiments take turns instead of running side by side. The model
leaves memory before the two final trainings, which need the most. And with Ollama, mw asks for enough room for the
prompt: by itself Ollama [reads only the first 4,096 tokens](https://docs.ollama.com/context-length) on a PC and
drops the rest without a word.

If memory is still short, close the browser before the final training, use `ollama:qwen3.5:4b`, or start with
`--llm none`.

## 5. Measured

**In short: the checks, the locked test and the comparison are worth having with any model. The ideas are
experimental.** On ten public tables, good ideas helped a full `mw train` on two, by about 1%, and on none of the
others. That is why `mw agent` always trains the plain version too. All runs: 8,000 rows at most, on a CPU, without
the neural models.

**Which ideas survive.** 16 ideas for every table, compared with the quick tree model; error on the locked rows.

| Ideas from | Tables × splits | An idea was kept | Error on unseen rows when kept |
|---|---|---|---|
| Claude Opus 5.6 | 9 × 3 | 11 of 27 | lower in 10 of 11, by 0.7 to 7.9%; 1.0% higher once |
| Qwen3.5 9B | 5 × 1 | 1 of 5 | 1.2% lower |
| Gemma 4 26B (3-bit) | 5 × 1 | 1 of 5 | 0.7% lower |
| Random formulas, as a control | 9 × 2 | 1 of 18 | 1.0% lower |
| Claude Opus 5.6, table split by date (bike rentals) | 1 | yes | 4.9% higher |

Claude wrote its ideas from the same descriptions of the tables that the local models get, but without seeing results
in between, so they were the same for all three splits. The comparison between the models is a rough one: one split
and other rules for the local models. The tables are public, so any model may have read about them. And the keep rule
was made stricter after seeing results on these same tables, so expect somewhat less than the first row on your own
data.

What helped was simple: latitude + longitude (the coast and the lakes run diagonally, and a tree cuts only straight
along one column), once the distance to the centre of Seattle, how round a diamond is (length / width), and the number
of late payments. The local models mostly proposed ratios such as `rooms / bedrooms`, which gave the trees nothing
new.

**Against a full `mw train`** with the same time (tuned, several algorithms and an ensemble), wherever Claude's ideas
were kept:

| Table | Change of the error, per split | Clear (95% interval) |
|---|---|---|
| House prices, Seattle area | -1.7%, -1.1%, -0.6% | better, better, no |
| Diamond prices | -0.8%, -1.1%, -0.8% | better, better, no |
| House prices, California (above the median or not) | +0.0%, +1.3%, +1.2% | no, no, no |
| Late payments on credit | +0.6%, +4.8% | no, worse |
| Bike rentals, last 20% by date | +1.1% | no |

Minus is good. For the two yes/no tables, error means 1 minus F1.

On house and diamond prices the ideas helped in all six splits, clearly in four. On the other three tables they helped
in none of the six, and were clearly worse once. The design asked for a gain that holds across tables. This does not,
so the ideas are labelled experimental.

Two lessons. On California houses the gain of the quick model was gone once stronger models and `mw train`'s own pairs
of columns took part. And on bike rentals, ideas that looked good on all the earlier data did not help in the last
period: the future is one draw, and only the locked test shows it. In all six cases without a gain the study delivers
plain `mw train`.

**What the stricter rule changed.** With standard errors over rows alone, a useless ratio was kept on Miami house
prices and made the locked error 1.4% *higher*. On the bike table even `humidity × wind speed` moved the error by 2 to
4% in either direction, because one more column makes another model. Since then an idea has to beat shuffled columns
too. That idea was refused, and the good ones stayed.

**The conversation** with Qwen3.5 9B, on a customer table: from "which customers are about to leave us" it chose the
column `Churn`; for "we call the riskiest 200 every month" it suggested `roc_auc`, which is right; it left out the
five columns that are filled in after a customer has left.

Not measured: tables with hidden column names, larger open models, more than two batches with local models.

## 6. The alternatives

| Alternative | What it is | Why it is not the default |
|---|---|---|
| **The agent writes Python** ([AIDE](https://arxiv.org/abs/2502.13138), [MLE-STAR](https://arxiv.org/abs/2506.15692), [MLZero](https://arxiv.org/abs/2505.13941)) | a tree or a team of agents writes, runs and repairs whole programs. The best reach a medal in over 60% of the Kaggle tasks of [MLE-bench](https://github.com/openai/mle-bench), with the strongest online models and 12 to 24 hours per task | It can do far more than a menu. It also needs a safe place to run unknown code (hard on Windows), a strong model and much time, and its result is a program to maintain. A menu works with small models and gives you one `mw train` command. The better choice when you have the budget and the task is unusual |
| **[CAAFE](https://arxiv.org/abs/2305.03403)** | the model writes pandas code for new columns, kept if they help in validation | The closest relative of `mw agent`. It runs generated code and has no locked test and no rival |
| **[OpenFE](https://arxiv.org/abs/2211.12507), or `mw train` itself** | tries thousands of combinations without a language model | On [27 tables](https://arxiv.org/abs/2410.17787) OpenFE improved 21, while GPT-4o-mini and Gemini 1.5 Flash made more tables worse than better, because their ideas were too simple and were not checked for luck. mw already tries pairs of columns by itself (SPEC F-11), so the agent has to add *meaning* on top |
| **Evolution of ideas** ([LLM-FE](https://arxiv.org/abs/2503.14434)) | many rounds, with the best ideas as parents | More tries, more luck to guard against. Batches with the results so far are a small version of it |
| **One idea at a time** | the model reacts to every result | Slow with a local model, and no better in our setting: most ideas do not depend on each other |
| **Keep whatever scores better** | simple, finds more | Mostly finds luck; see section 3 |
| **A larger list of agents (planner, coder, critic)** | roles talk to each other | Many more tokens. The critic here is plain code, which cannot be talked round |
| **LangGraph, CrewAI and similar** | frameworks for agent loops | The loop is about 40 lines. A framework would be one more dependency to keep up with |

## 7. What it cannot do yet

- Only tables with one target, regression or classification, that fit in memory. RAG, recommendations and fine-tuning are
  planned with the same conversation.
- New columns come from one row at a time. "Average of this customer's last five orders" needs other rows and is
  not on the menu.
- A single locked test has luck of its own. On small tables its interval is wide, and the report shows it.
- One locked test cannot be used twice. If you change your mind after reading the report and run again on the same table,
  the new test is no longer unseen. The report of the second study says so.

## 8. Bring your own assistant

If you use Claude, Cursor or VS Code, you already have a strong model. Add mw to it once
([how](../README.md#use-it-from-claude-or-another-ai-agent-mcp)) and ask for a study in your own words. It needs no API key and no
model on your machine. The assistant gets four tools:

| Tool | What it does |
|---|---|
| `study_start` | checks the data, puts open questions to you, locks a fifth of the rows away, describes the table |
| `study_try` | measures up to eight ideas and says which were kept, and how sure that is |
| `study_finish` | the two final trainings and the locked test, once |
| `study_info` | where a study stands, for example to go on tomorrow |

The same steps work without any assistant, with your own ideas:

```bash
mw study start loans.csv -t defaulted              # asks what the data check wants to know
mw study try mw-models/study-defaulted-20261226-101500 --add "burden = loan / income" --drop branch
mw study finish mw-models/study-defaulted-20261226-101500
```

**What the assistant cannot do.** It proposes from the same short menu, and the rules of sections 2 and 3 are in plain code on
your machine. It sees results for the working rows only. After `study_finish` has begun, no further idea is measured.
And the questions of the data check go to *you*: Claude shows them as a form
([elicitation](https://claude.com/changelog/mcp-elicitation)). A program that has no forms gets them as text with the
request to ask you, and the report then says "the user, through an assistant". The form is tested with the MCP
library's own client in both versions of the protocol, not yet inside Claude itself.

**What it still can do.** An assistant that may read your files, such as Claude Code, can open the table and look at every row, the
locked ones too. The study protects you from honest mistakes, not from an assistant that goes looking. It can also start
a second study after it has read the report of the first. That is not refused, because you may have a good reason, but the new report
says that the test is no longer quite unseen.

**What leaves your machine.** The assistant's model gets the column names, types, summary numbers and results. Example values only
if it asks for them with `share_examples`, which its instructions tie to your consent.

**A first trial.** Claude Opus 5.6 ran three studies through these tools, on public tables that were not used in
section 5, each once (8,000 rows at most, CPU, without the neural models). It saw the results of each batch before the next.

| Table | Ideas tried | Kept | Error on the locked rows, against plain `mw train` | You get |
|---|---|---|---|---|
| Taxi tips | 16 | the trip's duration, from four columns of hours and minutes | 2.7% lower, clear | the model with the idea |
| Forest types, with columns named `X1` to `X10` | 16 | none | not applicable | plain `mw train` |
| Age of abalones | 24 | weight without the meat | 14% higher, interval just includes 0 | plain `mw train` |

- **Meaning is what helps.** Without the names of the columns there was nothing to know, and nothing was found.
- **Feedback helps.** The idea kept on abalones came from a near miss in the batch before it.
- **The assistant saw a leak that the data check missed**: the taxi's `total_amount` contains the tip. It began again
  without that column.
- **The locked test did its job.** On abalones the assistant had also added a neural network (`mlp`). It was best in
  cross-validation. When we repeated its training, it predicted 51 rings for one animal with a wrongly noted height;
  the highest number in the table is 29. Since then such models have
  [limits on extreme values](tabular-how-it-works.md#8-extreme-values-in-new-rows). The trial was not repeated with them.

This is three tables and one try each, so it says how the tools behave, not how much you will gain.

| Alternative | Why it is not used |
|---|---|
| One tool that runs the whole study with mw's own language model | that is `mw agent`; here the point is to use the model you already have |
| The server asks the assistant's model for ideas ("sampling" in MCP) | one loop would do, but few programs ever supported it, and MCP has [marked it for removal](https://modelcontextprotocol.io/seps/2577-deprecate-roots-sampling-and-logging) |
| One long-lived process per study | saves about 8 seconds per step; but it holds memory for as long as you think, and is lost when the program closes |
| The assistant writes Python in its own sandbox | more freedom, and nobody checks the rules; see [section 6](#6-the-alternatives) |
