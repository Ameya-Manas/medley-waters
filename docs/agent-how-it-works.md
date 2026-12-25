# How the agent works (`mw agent`)

Point it at a table. It asks what you need, checks the data, tries the ideas of a language model, and tells you
whether they beat plain `mw train`. The language model only *proposes*. Plain code measures, decides and
writes the report. This page explains why, how to choose a model (also for a PC with 16 GB of memory), what we
measured, and what else could have been done. The rules are SPEC AG-1 to AG-12; the code is in
[`agent/`](../src/medley_waters/agent/).

- [1. Using it](#1-using-it)
- [2. What happens, step by step](#2-what-happens-step-by-step)
- [3. Three ways in which an agent fools you](#3-three-ways-in-which-an-agent-fools-you)
- [4. Which language model](#4-which-language-model)
- [5. Measured](#5-measured)
- [6. The alternatives](#6-the-alternatives)
- [7. What it cannot do yet](#7-what-it-cannot-do-yet)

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

In Python: `agent.run(df, "defaulted", llm="ollama:qwen3.5:9b")`. To bring your own ideas, use
`agent.Study` and call `try_batch` and `finish`; the same rules apply to you.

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

