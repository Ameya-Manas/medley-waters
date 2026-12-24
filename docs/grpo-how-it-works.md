# How learning from scores works (`mw finetune --method grpo`)

Fine-tuning on examples (SFT) shows a model the right answer. GRPO only tells it how good
its own answers are. This page explains when that helps and what mw does. The rules are SPEC
FT-32 to FT-36; the code is [`grpo.py`](../src/medley_waters/finetune/grpo.py) and
[`rewards.py`](../src/medley_waters/finetune/rewards.py). How LoRA, memory, the test and
resuming work is in [the fine-tuning guide](finetune-how-it-works.md).

**Experimental:** it works, but in our test on a GPU it added nothing to a model that was already
fine-tuned on good examples ([section 8](#8-measured)). Start with SFT.

- [1. Using it](#1-using-it)
- [2. One update, step by step](#2-one-update-step-by-step)
- [3. The reward](#3-the-reward)
- [4. Is there anything to learn?](#4-is-there-anything-to-learn)
- [5. Starting from a fine-tuned model](#5-starting-from-a-fine-tuned-model)
- [6. Did it work, or did it cheat?](#6-did-it-work-or-did-it-cheat)
- [7. The settings, and why](#7-the-settings-and-why)
- [8. Measured](#8-measured)
- [9. If the result is poor](#9-if-the-result-is-poor)

---

## 1. Using it

```bash
mw finetune train tickets.csv -o tickets-sft                                       # first learn from the examples
mw finetune check tickets.csv --method grpo --reward json --start tickets-sft      # is there anything left to learn?
mw finetune train tickets.csv --method grpo --reward json --start tickets-sft
```

GRPO fits when you can **check** an answer more easily than you can write a perfect one:
valid JSON with the right fields, a sum that comes out right, code that passes a test, a text
that mentions what it must. If you only have good example answers and no way to score, stay
with SFT.

## 2. One update, step by step

1. Take 4 questions. The model writes 8 answers to each, with some randomness, so they differ.
2. The reward gives every answer a number.
3. Each answer is compared with the **average of its own group of 8**. Above average is a
   positive advantage, below is a negative one.
4. The model is changed a little: answers above average become more likely, answers below
   average less likely.

An example with 4 answers to one question:

| Answer | Reward | Minus the average (0.5) | What happens |
|---|---|---|---|
| `{"team": "billing"}` | 1.0 | +0.5 | more likely |
| `{"team": "Billing"}` | 1.0 | +0.5 | more likely |
| `{"team": "sales"}` | 0.0 | -0.5 | less likely |
| `Billing, I think` | 0.0 | -0.5 | less likely |

Comparing within the group is what the G in GRPO stands for. An easy question where every
answer is right teaches nothing, and neither does an impossible one. The advantages are also
divided by their spread, so a question where scores differ by 0.01 counts as much as one where they
differ by 1.

The older method, PPO, trains a second model to predict how good an answer should be. The
group average replaces that model, which saves its memory.

## 3. The reward

| `--reward` | Score | Needs answers in the data |
|---|---|---|
| `json` | 0 if it is not JSON; otherwise a third for being JSON, a third for the right fields, a third for the right values | no, but only the first third is checked without them |
| `word_overlap` | the share of words in common with the example answer (F1) | yes |
| `exact_match` | 1 if it equals the example answer, otherwise 0 | yes |
| `my_rewards.py:score` | whatever your function returns | no |

```python
# my_rewards.py
def score(answer, row):                                   # row: all columns of your file
    right = answer.count(row["order_id"]) > 0
    return right - 0.01 * max(0, len(answer.split()) - 50)    # right, and not too long
```

`--reward json,my_rewards.py:score=2` averages two rewards, the second counted double.

- **Give part of the marks.** With all-or-nothing scores a weak model rarely sees a success, and
  a group of eight zeros teaches nothing. That is why `json` has three parts.
- **The model learns exactly what you score,** not what you meant. If the reward ignores
  length, answers may grow. If it rewards a keyword, the keyword will appear everywhere.

## 4. Is there anything to learn?

Writing answers takes time, so mw first tries the reward on 20 of your questions. It stops
without training when the scores differ for fewer than 10% of them, and says which of three
cases it is:

- Almost every answer already gets full marks.
- Almost no answer earns anything: fine-tune on examples first, or give part of the marks.
- The scores hardly ever tell two answers apart: the reward is too coarse.

`mw finetune check` also prints the best and the worst answer to one question. Read them: if you
would not agree with that order, fix the reward before you train on it.

## 5. Starting from a fine-tuned model

`--start RUN` continues from a finished run. If you have example answers, start this way: SFT learns
faster from them than GRPO does alone. Whether GRPO then adds anything depends on what is
left to learn. In
[a study of small image-and-text models](https://arxiv.org/pdf/2512.12690v1) a 2-billion-parameter
model scored 33.0 with SFT, 31.4 with GRPO alone and 34.7 with both. In our own test GRPO added
nothing.

The trap is the test. A question the first run trained on is no longer a fair test for the
second. Every run remembers fingerprints of its questions, and the next one never tests on
them, even with another `--seed` or a file that only partly overlaps.

## 6. Did it work, or did it cheat?

The model you started from is an extra contestant, and the verdict is about the reward on
held-out questions. The table also shows exact match, word overlap and the average length
of the answers, which the training did not aim at. mw warns when:

- the reward went up while another score clearly went down, or
- answers became 1.5 times as long, or a third shorter.

Both are signs of a model that found out how to please the reward. The last word is yours:
`test_answers.jsonl` has all answers side by side.

## 7. The settings, and why

| Setting | Default | Why |
|---|---|---|
| Loss | DAPO | The original formula favours short answers; [TRL](https://huggingface.co/docs/trl/main/en/grpo_trainer) recommends against it |
| Answers per question (`--samples`) | 8 | TRL's default. More gives a steadier average and costs more time |
| Questions per update (`--batch-size`) | 4, so 32 answers | [TRL's LoRA guide](https://huggingface.co/docs/trl/main/en/lora_without_regret) keeps reinforcement learning at 32 or below |
| Learning rate (`--lr`) | 5e-5 | The value in the example of that guide. Ten times lower than for SFT, because rewards are a noisy signal |
| Length of training | 3 passes, at most 300 updates | Writing answers is the slow part; `--epochs` lifts the limit |
| Pull back to the original model (KL) | none | TRL's default. A low learning rate and choosing the best checkpoint do that job |
| Choosing the checkpoint | best average reward on up to 128 validation questions, 8 checks; the model as it was before training counts too | The reward on training questions can rise while held-out answers get worse |

Several GPUs share the answers of each update, as in SFT. A resumed run ends where an
uninterrupted one would.

## 8. Measured

**Qwen3.5-2B on Kaggle's two T4s.** The task is real: 3,000 restaurant requests such as "cheap thai
food near me", to be turned into JSON filters. Three seeds, each with 300 other test requests
([notebook](../examples/grpo_kaggle.ipynb)):

| 900 test requests | reward (`json`) |
|---|---|
| original model | 0.159 |
| original + 3 examples in prompt | 0.655 |
| after SFT | 0.898 |
| after SFT and 300 updates of GRPO | 0.896 |

- **GRPO added nothing after SFT.** The difference is -0.002, 95% interval -0.009 to +0.006, and no
  seed shows a clear gain. That is why it is labelled experimental.
- **There was little left to gain.** After SFT the varied answers already earned 0.89 to 0.94 on
  average. SFT had seen the right answer to every training request, the best case for SFT.
- **It costs more.** About 29 minutes of training per run, against 10 to 11 for SFT.

Two more runs, with one seed each, so take them as hints:

| 300 test requests | reward | exact match |
|---|---|---|
| original + 3 examples in prompt | 0.674 | 18% |
| GRPO alone, from the original model | 0.850 | 38% |
| SFT | 0.898 | 64% |
| SFT, then GRPO with a learning rate of 2e-4 | 0.782 | 35% |

- **GRPO does learn from scores.** On its own it took the model from 0.155 to 0.850, clearly
  better than examples in the prompt. The `json` reward compares with the example answers, so
  this is not a test without them.
- **A higher learning rate did damage.** At four times the default, validation fell from 0.90 to 0.76
  by the first check and never recovered. mw saved the best of those checkpoints, although
  the starting model was better. Now the starting model is a candidate too.

**A tiny model on a CPU.** The same task with SmolLM2-135M and 400 training requests:

| 49 test requests | reward (`json`) | word overlap |
|---|---|---|
| original model | 0.00 | 0.14 |
| original + 3 examples in prompt | 0.45 | 0.38 |
| after SFT | 0.65 | 0.68 |
| after SFT and 48 updates of GRPO | 0.62 | 0.63 |

- **No gain from GRPO here.** The difference to SFT is -0.03, 95% interval -0.10 to +0.04.
- **It did learn from the reward.** The varied answers it wrote while training went from
  an average of 0.54 to 0.63.
- **What changed because of it:** this run stopped after four validation checks without a new best.
  With 49 questions that average is too noisy to stop a run on, so mw always runs all updates and keeps the best checkpoint.

## 9. If the result is poor

- **"Nothing was trained":** section 4 says which of the three cases you have.
- **No clear difference:** normal when SFT already does well. Look at the average reward in
  `check`: in our test it was about 0.9 after SFT, and GRPO gained nothing although the scores
  still differed for more than half of the questions.
- **"Kept the model as it was before training":** no check beat the starting model. Try a lower
  `--lr`, or accept that this reward has nothing more to teach it.
- **The reward rises but the answers are worse:** the reward misses something. Add it, for
  example `--reward json,my_rewards.py:polite`.
- **Answers are cut off:** raise `--max-new-tokens`.
- **It takes too long:** shorter answers help most, then `--samples 4`, then `--max-hours`.
