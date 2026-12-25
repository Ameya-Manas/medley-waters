# How learning from a stronger model works (`mw finetune --method distill`)

A big model answers better, a small one answers faster and runs on cheaper hardware.
Distillation moves some of the big one's skill into the small one. This page explains when
that helps and what mw does. The rules are SPEC FT-37 to FT-41; the code is
[`distill.py`](../src/medley_waters/finetune/distill.py). How LoRA, memory and the test work is in
[the fine-tuning guide](finetune-how-it-works.md).

In our test on two free Kaggle GPUs, 300 answers and a teacher made a small model about as good as the teacher
itself, clearly better than the 300 answers alone ([section 7](#7-measured)).

- [1. Using it](#1-using-it)
- [2. When it helps](#2-when-it-helps)
- [3. What happens, step by step](#3-what-happens-step-by-step)
- [4. Is the teacher good enough?](#4-is-the-teacher-good-enough)
- [5. Did it work?](#5-did-it-work)
- [6. The settings, and why](#6-the-settings-and-why)
- [7. Measured](#7-measured)
- [8. The alternatives](#8-the-alternatives)
- [9. If the result is poor](#9-if-the-result-is-poor)

---

## 1. Using it

Put all your questions in one file and leave the answer empty where you do not have one:

| question | answer |
|---|---|
| I was charged twice this month | billing |
| The app closes when I open a photo | |

```bash
mw finetune train tickets.csv --model Qwen/Qwen3.5-4B -o teacher       # 1. a big model learns from your answers
mw finetune check tickets.csv --method distill --teacher teacher       # 2. is it good, and how long will it take?
mw finetune train tickets.csv --method distill --teacher teacher       # 3. the small model learns from both
```

The first command skips the rows without an answer. The third one lets the teacher fill
them, and tunes Qwen3.5-0.8B (or `--model NAME`) on your answers and the teacher's.

`--teacher` can also be a model from Hugging Face that was never tuned on your task. It then sees three of
your examples in its prompt. A tuned teacher was a little better in our test, and it is faster because its prompts are short.

## 2. When it helps

You need three things:

- **Many questions without an answer.** They are often easy to get: old tickets, search
  queries, product texts. Writing the answers is the expensive part.
- **A teacher that is clearly better** than the small model after normal fine-tuning.
- **A reason for a small model:** speed, cost, or a machine without a big GPU. Otherwise use
  the teacher itself.

The rival is not "no training". It is the same small model tuned directly on the answers you
have. If a few hundred examples already teach it the task, a teacher adds nothing.

A related question is whether money for labels is better spent on a teacher.
[One study](https://arxiv.org/pdf/2305.01645) found that with about $100 on one task, distillation reached
an F1 score of 71, and paying people for more answers 50. Your prices and task will differ.

## 3. What happens, step by step

Three jobs run one after the other, so only one model is in memory at a time:

1. **Tune the small model directly** on your answers. This is the rival, saved in the folder
   `direct` as a complete model you can use.
2. **The teacher writes.** First it answers the questions you held out, to see whether it is any good
   (section 4). Then it answers every question without an answer. It always picks the most
   likely word, so it does not add random mistakes. Each answer is saved at once in
   `teacher_answers.jsonl`.
3. **Tune the small model on both** and compare.

Three details matter for the result:

- **Your answers come first.** The teacher never replaces one, also not when the same question is
  in the file twice.
- **The test is yours alone.** Test questions are drawn from the questions you answered. The teacher's
  answers to them are never trained on, and questions the teacher itself learned from
  are never used as a test.
- **Bad answers are left out:** empty ones, and those cut off at the length limit. The
  file says which, and the report counts them.

`teacher_answers.jsonl` is worth reading. The small model copies the teacher's mistakes as
faithfully as its good answers. Correct what is wrong and train again without the teacher:

```bash
mw finetune train tickets.csv --method distill --teacher RUN/teacher_answers.jsonl
```

The same file can teach another small model, so you pay for the writing once.

## 4. Is the teacher good enough?

A weak teacher makes the small model worse. Before the long writing starts, both answer your
validation questions:

- The teacher is **clearly worse** (its whole 95% interval is below zero): the run stops. The directly tuned
  model is ready to use.
- It is **not ahead, but not clearly worse:** mw warns and goes on. With 300 answers there are only 30
  validation questions, too few to be sure either way.
- It is **ahead:** the writing starts.

`mw finetune check` shows a part of this before you spend any time: the teacher's score on up to 32 of your
questions, one example answer, and the estimated time of each step.

## 5. Did it work?

Five contestants answer the same test questions:

| Contestant | What it tells you |
|---|---|
| original | what the small model could do before |
| with examples in the prompt | what you get without any training |
| **tuned directly on your answers** | **the one to beat** |
| distilled | your result |
| teacher | how much was there to gain |

The verdict compares the distilled model with the directly tuned one, with a 95% interval. The
report also says how much of the gap to the teacher was closed. An example: direct 0.70, teacher 0.80,
distilled 0.76 closes 60% of the gap. That number is left out when the teacher is not clearly ahead,
because dividing by a gap of almost nothing gives nonsense. The time per answer of both
models shows what the small one saves you.

**Without your own answers** it still runs (fewer than 20 count as none). The teacher then
also writes the answers to the test, so the scores only say how often the small model
**agrees with the teacher**. Both can be wrong together. mw says this in the report. A few hundred
answers of your own turn it into a real test.

## 6. The settings, and why

| Setting | Default | Why |
|---|---|---|
| Small model (`--model`) | Qwen3.5-0.8B | The point is a small model; plain `mw finetune` uses 2B on a GPU |
| Training (`--lr`, `--epochs`, `--rank`) | as in normal fine-tuning | It is normal fine-tuning, with more examples |
| How the teacher writes | the most likely word each time | One best answer per question. Random answers add variety and mistakes |
| Longest answer (`--max-new-tokens`) | from your answers | 256 tokens when you have none |
| Validation | your answers plus a tenth of the teacher's (at most 200) | Your 30 alone would be too noisy to choose the best moment to stop |
| `--max-hours` | no limit | Direct tuning may use 30% and writing ends at 60%; the rest is for the last training |

Two GPUs each write half of the answers, and training uses both as usual. A run that was
interrupted continues with `--resume RUN` and repeats neither the direct tuning nor any
answer already written.

## 7. Measured

**On GPUs** (two T4s, [`examples/distill_kaggle.ipynb`](../examples/distill_kaggle.ipynb)): restaurant requests turned into JSON.
Qwen3.5-4B learned from 300 answers, wrote 3,000 more, and taught Qwen3.5-0.8B. Three seeds with different requests,
1,799 test questions. The score is the `json` reward: 1 is perfect.

| Model | Score | Against tuned directly (95% interval) |
|---|---|---|
| Original 0.8B | 0.009 | |
| Original with 3 examples in the prompt | 0.607 | |
| 0.8B tuned directly on the 300 answers | 0.739 | |
| **0.8B distilled** | **0.866** | **+0.128 (+0.080 to +0.199)** |
| The 4B teacher | 0.863 | +0.125 (+0.083 to +0.192) |
| Word-by-word corrections, forward KL | 0.863 | +0.125 (+0.077 to +0.205) |
| Word-by-word corrections, reverse KL | 0.847 | +0.108 (+0.053 to +0.200) |

The intervals count the differences between seeds as well as between questions. They are approximate, because the third seed
ran on another day and was added from its summary.

- **The gain is large but its size varies:** +0.100, +0.204 and +0.080 with the three seeds. Direct tuning
  on 300 answers depends on luck (0.646 to 0.798); the distilled model was steadier (0.850 to 0.878).
- **Corrections were not better than copying:** -0.003 (-0.018 to +0.009) and -0.020 (-0.035 to -0.002). They
  need both models in memory (14.3 GB) and about 20 minutes on one GPU, so they stay out of mw.
- **What real answers would give:** the 0.8B model tuned on 3,300 real answers scored 0.888, on the same test questions where
  the distilled one scored 0.872. That is one seed.
- **Speed:** 0.17 to 0.18 seconds per answer against 0.30 for the teacher, 16 questions at a time on one T4. That
  is 1.7 times as fast, less than the difference in size suggests.
- **Time:** 8 to 13 minutes to tune the teacher, then 26 to 33 minutes for the distillation run, direct tuning and all tests
  included.
- **An untuned teacher** with three examples in its prompt scored 0.78, 0.84 and 0.81, against 0.81, 0.87 and 0.90 after tuning
  (only 50 questions each).

**On a CPU,** in an earlier trial with very small models (360 million parameters teaching 135 million, one
seed, 300 test questions), direct tuning scored 0.719, copying 0.752 (+0.033, +0.012 to +0.055) and the teacher 0.774.

This is one task with short answers and a teacher that was clearly ahead. On other tasks the gain can be smaller or zero, which is why every
run compares with direct tuning.

## 8. The alternatives

| Method | How the teacher helps | In mw? |
|---|---|---|
| **Copying its answers** (sequence-level distillation) | It writes, the small model imitates | **Yes.** Works with any two models, and you can read and correct what is taught |
| [Word-by-word corrections](https://huggingface.co/papers/2306.13649) (on-policy distillation) | The small model writes, and the teacher says for every word how likely each alternative was | No: as good as copying in our test, not better ([section 7](#7-measured)). It needs both models in memory with the same vocabulary. TRL has a trainer for it, and the notebook shows how to use it |
| Copying probabilities (forward or reverse KL on the teacher's answers) | Like copying, plus the teacher's second and third choices | No: the same limits as above. [A study](https://arxiv.org/pdf/2605.08737) found that forward KL also passes on rare mistakes of the teacher |
| Several answers per question | The teacher answers with some randomness and the best or all are kept | No: needs a score to pick the best. With one, see [GRPO](grpo-how-it-works.md) |
| A commercial model as the teacher | The same, through an API | No: the terms of OpenAI and Anthropic forbid using their answers to train competing models. Whatever wrote the answers in your file, check its terms first |
| Self-distillation | The teacher is the same model with hints | No: [helps only in narrow cases](https://arxiv.org/pdf/2609.39118) |
| Making the model itself smaller (pruning, 4-bit) | No teacher; fewer or shorter numbers | 4-bit for training only. For running, other tools do it well |

In [a comparison on small models](https://arxiv.org/pdf/2609.35259) copying reached 73% and corrections 72%.
Our own test says the same, and copying is simpler.

Other fine-tuning methods are in [the main guide](finetune-how-it-works.md#11-the-alternatives).

## 9. If the result is poor

- **"The teacher is worse":** tune the teacher on your answers first, or take a bigger one.
- **No clear difference:** look at the teacher's line in the table. If the teacher itself is not clearly better
  than the directly tuned model, there is nothing to pass on. Use the directly tuned one.
- **The teacher is better but the small model does not follow:** more questions without an
  answer help most, then `--epochs 5`, then `--model Qwen/Qwen3.5-2B`.
- **The small model repeats a mistake:** search for it in `teacher_answers.jsonl`, correct it there and train
  again with that file.
- **Many answers cut off:** a higher `--max-new-tokens`.
