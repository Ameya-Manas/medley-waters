# How `mw finetune advise` works

Fine-tuning takes minutes to hours, and quite often something simpler does as well. `mw finetune advise` finds out before you
spend that time: it answers some of your own questions in several ways, compares the answers with yours, and says which way
to take. No language model decides anything here; plain rules on measured scores do.

- [1. Using it](#1-using-it)
- [2. The ways it compares](#2-the-ways-it-compares)
- [3. The good prompt](#3-the-good-prompt)
- [4. The trial training](#4-the-trial-training)
- [5. How it decides](#5-how-it-decides)
- [6. Measured](#6-measured)
- [7. Alternatives, and why they are not the default](#7-alternatives-and-why-they-are-not-the-default)
- [8. What it cannot tell you](#8-what-it-cannot-tell-you)
- [9. Things to try](#9-things-to-try)

## 1. Using it

```bash
mw finetune advise support.csv                                   # up to an hour; prints the advice and the next command
mw finetune advise support.csv --system "Name the team that should handle this ticket."    # one sentence helps the prompt
mw finetune advise support.csv --llm ollama:qwen3.5:9b           # what would a stronger model do with the same prompt?
mw finetune advise support.csv --no-trial                        # only prompts and simple methods, a few minutes
mw finetune predict mw-models/<advice>/prompt new.csv            # use the good prompt right away, without any training
```

`mw agent finetune support.csv` does the same after a few questions, and goes on with whatever the advice says. An assistant connected through
`mw mcp` has the tool `finetune_advise`. From Python: `medley_waters.finetune.advise("support.csv")`.

The folder holds `advice.json`, `answers.jsonl` (your answer and everybody else's, side by side: worth reading) and `prompt/`.

`--llm` takes `ollama:MODEL`, `anthropic`, `openai:MODEL` or any OpenAI-compatible server with `--llm-url`. It is off unless you
name one, because an online service receives up to 40 of your questions, with similar examples and their answers.

## 2. The ways it compares

| Way | Costs per answer | Good at |
|---|---|---|
| Always the most common answer | nothing | nothing; it shows what a score is worth |
| The answer of the most similar example | nothing | questions that come back in other words |
| A plain classifier (only when the answers name classes) | nothing | sorting texts into classes |
| The model with an instruction | one short prompt | tasks that every chat model knows |
| The model with a good prompt | one longer prompt | formats, and tasks where a similar example shows the way |
| The model after a small trial training | one short prompt | a fixed skill, done the same way each time |
| A stronger model with the good prompt (`--llm`) | your bill, or your patience | tasks that are too hard for a small model |

All of them answer the same questions, and none of them has seen those questions or their answers. The test questions of
`mw finetune train` are not touched either, so a later training can still be judged fairly.

## 3. The good prompt

A tuned model should have to beat the *best* you can do without training. Until version 0.26 mw compared it with the original model
and with the original model after three fixed examples. That was too easy: on short answers a small model without an instruction
often writes a friendly paragraph instead of the one word you need, and scores zero.

The good prompt has two parts, both written by plain code:

1. **An instruction about the form.** "Answer with exactly one of these, and nothing else: ..." when your answers are classes;
   "Answer with one JSON object and nothing else. Its fields can be: ..." for JSON; otherwise "Give only the answer, in the form and
   length of the examples." Your own `--system` text comes first. It should say *what* to do; mw only knows what answers look like.
2. **The 8 most similar examples** from your data, each with its answer, the most similar one last, next to the question.
   This is document search (RAG) on your examples: *retrieval-augmented* or *kNN* prompting.

"Similar" has two meanings, and mw uses both in turn. A small embedding model finds other words for the same thing ("my card
is gone" and "I lost my card"). Counting shared words and letter groups finds names, codes and languages the embedding model
does not know.

`mw finetune train` now uses this prompt as its second rival, and saves it in the folder `prompt` of the run. If the verdict says that
fine-tuning brings no clear gain, use that folder instead: `mw finetune predict RUN/prompt new.csv`.

## 4. The trial training

The trial is an ordinary `mw finetune train` ([how](finetune-how-it-works.md)) on up to 200 of your examples, cut to the time that is
left. First mw measures how long one training step takes on your machine; then it knows how many examples fit. If not even 50 do,
there is no trial and the advice says so.

The trial is a lower bound: with all your examples the result is usually better, sometimes much. In our experiments going from 100 to
400 examples took the 76 bank requests from 25% to 67%, but restaurant requests only from 32% to 34%. Nothing tells you beforehand
which of the two you have. So when the trial and the good prompt are close, and the trial saw at most half of your examples,
the advice says that a full training may get ahead, and how long it would take.

## 5. How it decides

**First the score.** When some way gets at least 20% of the answers *exactly* right, exact answers count. Softer scores flatter: a
wrong SQL query that shares nine of ten words with the right one is still wrong. Otherwise JSON is scored field by field, and free
text by shared words. There is one trap with shared words: whoever corrects grammar keeps most of the sentence, so handing
the sentence back unchanged scored 0.94 in our test, better than every model. For such data mw compares *the changes made* with
the changes you made.

**Long answers are a special case.** Two good answers of a hundred words may share only half of them, and a wrong one in the right
style shares as many. No plain score sees the difference. So from 20 words on, the advice is never "sure" and asks you to read some
answers side by side. It also counts the names, numbers and rare words that your answers add to the question. If the trial has fewer
than 20% of them, the advice says that it learned your style and made up the facts. If you can say in code what makes an answer good, give that with `--metric`.

**Then the choice.** The rules, in this order:

1. **Nothing works** (best score below 0.5, and less than 15% of the way from the most common answer to a perfect score): do not train. Usually
   the answers are *facts* that the question does not contain. Then `mw rag` is the right tool. Or the task is too hard for a small
   model, which `--llm` shows, or something is missing in the questions.
2. **A plain classifier comes within 0.03 of the best:** use `mw train`. It is faster by a factor of thousands.
3. **Your answers are no classes, and simply copying the answer of the most similar example comes within 0.03 of the best:** use
   the good prompt. The examples hold the answers, so looking them up is safer than learning them by heart.
4. **The good prompt comes within 0.03 of the best:** use it. No training, and you can change your mind tomorrow.
5. **Otherwise: fine-tune.** The advice says how long all your examples take on this machine, and prints the command.

The cheaper way wins a close race, because the difference could be luck and the cheaper way certainly costs less. When the scores are too
close to be sure, the advice says that as well.

## 6. Measured

All numbers are from `Qwen/Qwen3-0.6B` on a 4-core machine without a GPU. It is a small model from 2025, chosen because full trainings
could be run next to the advice. A bigger model does better everywhere, with a prompt as well as with training.

**The seven kinds of data the rules were made with.** Share of right answers on 120 questions; for grammar, the right changes. The
winner by the rules is in bold.

| Data | Most common answer | Most similar example | Classifier | Good prompt | Trial, 100 examples | 400 examples | Advice |
|---|---|---|---|---|---|---|---|
| Emotion in a message, 6 classes | 35% | 48% | **59%** | 58% | 56% | | classifier |
| Request to a bank, 76 classes | 1% | **81%** | 73% | 68% | 25% | 67% | classifier |
| Restaurant request to JSON | 2% | 7% | | 24% | **32%** | 34% | fine-tune, not sure |
| Question to SQL | 0% | 0% | | 27% | **61%** | | fine-tune |
| Question about a passage | 0% | 1% | | 35% | **53%** | | fine-tune |
| Correcting grammar | 0% | 0% | | **17%** | 14% | 21% | prompt, not sure |
| Facts, without a text to find them in | 0% | 0% | | 1% | 2% | 4% | do not train |

Three things to take from it:

- **For classes, plain methods are hard to beat.** With 76 kinds of requests, answering like the most similar example wins by far, and
  even 400 examples do not help the language model past it.
- **Similar examples are most of the good prompt.** With the instruction alone the same model scored between 0% and 12%, except
  40% on emotions.
- **Training teaches a skill, not knowledge.** SQL and reading a passage are skills and gain a lot. Facts do not move.

**Data the rules had never seen.** Rules that fit seven tables prove little, so we then ran the advice on new ones
(369 examples, half an hour) and afterwards did the full training that the advice only guesses at. All of them were judged on 150 other questions.

| Data | Score | Most similar example | Classifier | Good prompt | Full training | Advice beforehand | Right? |
|---|---|---|---|---|---|---|---|
| What a question asks for (TREC), 6 classes | right answers | 61% | 82% | 64% | **91%** | fine-tune | yes |
| Opinion or fact in a film text, 2 classes | right answers | 84% | **91%** | 79% | 86% | classifier | yes |
| School maths, only the final number | right answers | 1% | | 3% | 6% | do not train | yes |
| Summary of a chat (SAMSum) | word overlap | 0.14 | | 0.41 | **0.45** | fine-tune | yes, a small gain |

**Long answers showed two mistakes.** We ran two more sets with answers of 50 to 90 words, and read what came out:

- **Support tickets.** The first version of the rules said "nothing here learned to answer these questions". In truth the good
  prompt had answered well, in other words than the reference, and the trial had copied the friendly style while inventing where to click.
- **Medical questions.** The advice was "probably fine-tune", because the trial scored 0.44 and the good prompt 0.32. The trial had copied
  the standard phrases. Of the names and numbers it got 3% right, and it made up others: "its prevalence is unknown", where the right
  answer was "fewer than 30 cases".

That is where rule 3 and the special case of long answers in section 5 come from. Then we tried the corrected rules on two
more new sets, this time without full trainings:

- **General instructions**, answers of about 60 words: the good prompt, "not sure" (0.31, trial 0.28). In the answers we read, the
  two were equally good.
- **Summaries of dialogues** (DialogSum): fine-tune, a small gain (0.38, good prompt 0.34), as with the chats above.

So trust the advice most where an answer is right or wrong. For long answers it is a first opinion, and reading twenty of them is a better one.

## 7. Alternatives, and why they are not the default

- **Predicting the gain without training.** There are formulas from gradients or embeddings. One 2025 method predicts
  [how many examples a task needs within 9%](https://arxiv.org/abs/2512.24991v1), and newer theory
  [asks when prediction is possible at all](https://arxiv.org/html/2606.17649v1). They need the same model in memory and do not know
  your rivals. A small real training answers the real question, and on your machine it also measures the time.
- **Letting a language model judge the data.** It is quick and sounds convincing, but it cannot see what a 0.8B model will
  do after 300 updates. We use rules on measured scores.
- **Automatic prompt search** (DSPy's MIPRO, GEPA). A strong model rewrites the instruction again and again and keeps what scores best.
  In a [comparison on 17 tasks](https://arxiv.org/pdf/2612.05231) GEPA stayed ahead of tuning on some
  classification and code tasks. It needs hundreds of calls to a strong model; worth it when you have an API key and no GPU.
- **More examples in the prompt.** In the same comparison the gain levels off between 25 and 50 examples, and each one makes every answer
  slower. Eight similar ones are a good bargain on a small computer.
- **Tuning *and* examples in the prompt.** [Fine-tuned in-context learners](https://arxiv.org/html/2512.19879) see similar examples
  during training too, and were the best of both in that paper. Every answer then costs as much as the good prompt. mw does not build it (yet).
- **A tuned encoder** (`mw train --text-model`). For classes, a small text model trained as a classifier is
  the usual best choice with thousands of examples; `mw train` can compare it with the others.
- **Cross-validation instead of one held-out set.** Fairer with few examples, but it means several trainings.
- **Teaching facts by fine-tuning.** Models pick up new facts slowly and mix them up;
  [looking them up wins clearly](https://aclanthology.org/2024.emnlp-main.15). That is why the advice may send you to `mw rag`.

## 8. What it cannot tell you

- **Small differences.** With 100 questions a score is good to about 10 points either way. The advice prefers the cheaper way when two
  are close, and says when it is not sure.
- **What a bigger model would do.** The trial uses one model. If tuning helps a small model, a bigger one is usually better still.
- **Whether your answers are right.** Everything is compared with *your* answers. If two people would answer differently,
  no method can score well; read `answers.jsonl` before you blame the model.
- **Free text.** Shared words are a rough measure for long answers. Give your own score with `--metric my_score.py:function` if you
  can write one.

## 9. Things to try

- Read twenty lines of `answers.jsonl`. Where do the trial and the prompt fail: the form, the skill, or the knowledge?
- Run it twice, with and without `--system`. How much is one good sentence worth?
- Give half of your examples and then all of them. Which way gains the most from more data?
