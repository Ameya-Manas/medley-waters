# How LLM fine-tuning works (`mw finetune`)

`mw finetune` takes a file of example questions and answers, adapts a small open
language model to them, and measures whether that was worth it. This page explains each
step for learning from example answers (SFT). Learning from scores has
[its own page](grpo-how-it-works.md), and so has
[learning from a stronger model](distill-how-it-works.md). The rules are SPEC section FT; the code is
[`medley_waters/finetune/`](../src/medley_waters/finetune/).

- [1. Using it](#1-using-it)
- [2. When fine-tuning helps, and when it does not](#2-when-fine-tuning-helps-and-when-it-does-not)
- [3. What training changes: LoRA](#3-what-training-changes-lora)
- [4. From your rows to tokens](#4-from-your-rows-to-tokens)
- [5. Making it fit your GPU](#5-making-it-fit-your-gpu)
- [6. Training and when it stops](#6-training-and-when-it-stops)
- [7. Did it work?](#7-did-it-work)
- [8. Measured](#8-measured)
- [9. Using it from other programs](#9-using-it-from-other-programs)
- [10. If the result is poor](#10-if-the-result-is-poor)
- [11. The alternatives](#11-the-alternatives)

---

## 1. Using it

```bash
pip install -e ".[finetune]"                   # Python 3.11 or newer
mw finetune advise support.csv                 # is it worth it? (its own page: finetune-advice-how-it-works.md)
mw finetune check support.csv                  # reads the data, tests memory, estimates time
mw finetune train support.csv                  # trains, then compares with the original model
mw finetune predict MODEL new_questions.csv -o answers.csv
mw rag ask "..." --llm hf:MODEL/merged         # the tuned model answers from your documents
```

The file needs a question and an answer column (`question`/`answer`,
`prompt`/`completion`, `instruction`/`input`/`output`...) or a `messages` column with
whole conversations. For other names: `--prompt-col ticket --answer-col category`.

The default model, Qwen3.5-2B, needs an NVIDIA GPU
([Unsloth lists 5 GB](https://unsloth.ai/docs/models/qwen3.5/fine-tune) of memory for it,
9B needs 22 GB). Without a GPU everything runs with Qwen3.5-0.8B, slowly: use `check` first
to see the estimate. Kaggle offers free 16 GB GPUs;
[`examples/finetune_kaggle.ipynb`](../examples/finetune_kaggle.ipynb) is a ready notebook.

## 2. When fine-tuning helps, and when it does not

Fine-tuning teaches **behaviour**: a fixed output format, your categories, your tone, a
narrow task done the same way every time. It is a poor way to teach **facts**: a model
that saw a price list during training will still mix prices up. For facts that live in
documents, use `mw rag`, which looks them up.

Often a cheaper way is good enough: a plain classifier, or a good prompt with similar examples in it.
`mw finetune advise` [finds out before you train](finetune-advice-how-it-works.md), and every training run also
compares with the good prompt (section 7).

## 3. What training changes: LoRA

A 2-billion-parameter model has 2 billion numbers. Changing all of them needs several
times the model's size in memory. LoRA leaves them frozen and adds two thin matrices next
to each linear layer:

```
output = W·x + 2 · B·(A·x)        W: frozen, e.g. 2048 x 2048
                                  A: 16 x 2048, B: 2048 x 16   (the trained part)
```

The change `B·A` can only have rank 16 (`--rank`), which is far less freedom than a full
update but enough for small and medium datasets. `B` starts at zero, so training starts
exactly at the original model.

mw puts LoRA on **every** linear layer except the final output layer.
[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) found that adapting only the
attention layers, a common shortcut, does worse, and that LoRA wants about ten times the
learning rate of full fine-tuning. The default is 5e-4, chosen by the comparison in section 8.

At the end the two matrices are multiplied out and added to `W`. The result in `merged/`
is an ordinary model that needs no LoRA software. `adapter/` holds just the matrices.

Merging has a trap. Most models are published in bf16, which keeps about 3 digits per
number, and LoRA often changes a weight by less than that: rounded back to bf16, the change
disappears. On a small model trained for 5 updates, a merged bf16 copy gave the right first
word a probability of 27% instead of 64%. So mw stores the merged copy in fp16, which has the
same size and more digits (the probabilities then differ by about 0.1%), and `mw finetune
predict` and `serve` use the original model plus the adapter, exactly what was tested. If you
load `merged/` in another program, choose fp16 or fp32 there.

## 4. From your rows to tokens

Chat models expect a precise layout, their *chat template*. For Qwen3.5:

```
<|im_start|>user
Where is my order?<|im_end|>
<|im_start|>assistant
<think>

</think>

You can track it under...<|im_end|>
```

- **One format everywhere.** The same code builds the prompt for training, testing and
  prediction. A mismatch here is a classic reason why a tuned model disappoints in use.
- **Only the answer is graded.** The question's tokens are context; their loss is masked
  out. The closing `<|im_end|>` is graded, or the model would never learn to stop.
- **Conversations** train every assistant turn. Qwen3.5 removes the empty `<think>` block
  from older turns, so the history looks different from what the model wrote at the time.
  mw notices this and makes one example per turn, each behind the prompt it will really see.
- **Too long means left out**, and counted in the report. Cutting an example would remove
  the end of its answer.

**The split.** 80% trains, 10% picks the best checkpoint, 10% is the final test. Rows that
ask the same question always land on the same side, because a model tested on a question
it trained on looks better than it is.

## 5. Making it fit your GPU

Rather than guess from a table, mw tries: one real forward and backward pass on your
longest examples. If memory runs out it halves the number of examples processed at once
(8, 4, 2, 1) and adds up their gradients, so each update still sees 16 examples and the
result stays comparable. If one example does not fit, it loads the model in 4-bit
(QLoRA). [Unsloth advises against 4-bit](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
for Qwen3.5 because it loses more quality than usual, so that is the last resort, not the
default.

**Half precision.** Newer GPUs compute in bf16. The T4 has no bf16 hardware, but PyTorch
imitates it slowly and answers "supported" when asked. mw asks for real support and uses
fp16 on such cards. fp16 covers a smaller range of numbers, so the trainer scales the loss
up and skips the odd update that overflows; the LoRA weights themselves stay in 32-bit.

If the GPU fails, mw stops instead of quietly moving to the CPU, where the same run could
take days.

### Several GPUs

On Linux, mw starts one process per GPU (`--gpus auto`). Each holds the whole model and
takes its share of every update: with a batch of 16 and two GPUs, each computes the
gradient of 8 examples, PyTorch averages the two, and both copies make the same step. That
is the same arithmetic as one GPU doing 8 + 8, so batch size, learning rate and number of
updates stay as they were. A common alternative gives every GPU a full batch. That makes
fewer, larger steps and quietly changes the result.

- The test questions are divided among the GPUs too.
- Two GPUs are not twice as fast: loading, averaging and saving take the same time as before.
  Section 8 has the measured times.
- This helps with speed, not size: the model must still fit on each GPU. Splitting one model
  across GPUs is a later step.
- With different cards in one machine the smallest decides what fits and the slowest sets
  the pace. `--gpus 1` or `CUDA_VISIBLE_DEVICES` picks one.

## 6. Training and when it stops

Up to 3 passes over the data. Twelve times per run the model is checked on the validation
examples and saved. Training stops after three checks without improvement, and the best
checkpoint is the one kept: a model that starts memorising gets better on its training
data and worse on everything else.

- `--max-hours 8` stops early enough to still run the test and save.
- `mw finetune train --resume RUN` continues after a crash or a closed notebook, and ends
  where an uninterrupted run would have, even with another number of GPUs (`--gpus`). On a
  GPU that means an equally good model, not the same numbers: two identical runs differ too
  (section 8).

## 7. Did it work?

Three contestants answer the same test examples:

| Contestant | What it tells you |
|---|---|
| Original model | What you had before |
| Original model with a good prompt | What you get without any training: an instruction about the form of the answer, and your 8 most similar examples ([how](finetune-advice-how-it-works.md#3-the-good-prompt)) |
| Fine-tuned model | What training added |

Three scores: the **loss** (how surprised the model is by the right answer; lower is
better), **exact match**, and **word overlap**. Exact match decides for short answers such
as categories. Word overlap decides for longer ones, but it cannot tell a good paraphrase
from a bad answer, so read `test_answers.jsonl`, or bring your own score:

```python
# my_metrics.py          mw finetune train tickets.csv --metric my_metrics.py:right_team
def right_team(answer, row):
    return float(answer.split(":")[0] == row["team"])      # higher is better
```

Each difference has a **95% interval**: the test is re-drawn 4,000 times from the same
questions to see how much the result depends on which questions were picked. Only when the
whole interval is on one side of zero does mw say "better" or "worse". The interval describes
this one trained model. Training again gives a slightly different model, which on a GPU moved
exact match by about 2 points (section 8), so do not read much into a narrow win.

## 8. Measured

These measurements are from before version 0.27, when the rival was a prompt with three fixed examples. The good prompt
of today is [stronger](finetune-advice-how-it-works.md#6-measured), so expect smaller gains over it.

### The default model on a GPU

Qwen3.5-2B on one Tesla T4 (16 GB) with `examples/finetune_kaggle.ipynb`, on "Is this tweet
about a real disaster?": 2,389 tweets to train, 298 to pick the checkpoint, 298 to test (200 of
them with written answers). Learning rate 2e-4, the default at the time.

| | loss | exact match | F1 |
|---|---|---|---|
| original model | 1.118 | 71.0% | 0.50 |
| original + 3 examples in prompt | 0.258 | 78.5% | 0.65 |
| fine-tuned | 0.248 | 81.5% | 0.72 |

- **Clearly better than the original model:** +10.5 points, 95% interval +5 to +16.5.
- **No clear difference from three examples in the prompt:** +3 points, interval -2 to +8.
  For a yes/no question that the model already half knows, prompting gets most of the gain.
- **A classifier is the better tool here.** `mw train` reached F1 0.79 to 0.81 on this
  dataset, by cross-validation on all 7,613 tweets, so with more data and a different test.
  Fine-tuning an LLM earns its cost when the answer is text, not one of two labels.
- **Cost:** 9 minutes in all, 6 of them training; 5.0 GB of GPU memory in fp16. It stopped after
  148 of 448 updates because the validation loss no longer improved, and kept update 37.

**Twelve more runs** on Kaggle's two T4s, with the same 3,000 tweets: two learning rates, three
seeds (each holds out other tweets), one GPU and two. Exact match on all 298 or 295 test tweets:

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| original model | 70.6% | 72.7% | 74.9% | 72.7% |
| original + 3 examples in prompt | 77.9% | 69.8% | 74.6% | 74.1% |
| fine-tuned, 2e-4, one GPU | 78.9% | 82.2% | 82.0% | 81.0% |
| fine-tuned, 2e-4, two GPUs | 84.6% | 84.6% | 82.4% | 83.8% |
| fine-tuned, 5e-4, one GPU | 83.2% | 83.6% | 81.4% | 82.7% |
| fine-tuned, 5e-4, two GPUs | 82.2% | 86.2% | 78.0% | 82.1% |

- **Fine-tuning beat both rivals in all 12 runs**, on average by 10 points over the original and
  8 over examples in the prompt. The prompt's gain depends on which three examples it gets.
- **Two GPUs give the same quality:** +1.1 points over six pairs, 95% interval -2.2 to +4.5.
- **Two GPUs are faster:** 1.2 instead of 2.2 seconds per update. One whole run took 296 instead
  of 503 seconds.
- **The same command does not give the same model twice.** fp16 rounding on a GPU depends on how
  the work is divided and scheduled, and small differences grow. Runs that shared their test
  tweets had a standard deviation of 2 points, and early stopping came anywhere from update 148
  to 407. A single pair of runs had suggested that two GPUs were 5.5 points better. Compare
  settings over several seeds.

**Learning rate.** In these runs 2e-4 and 5e-4 came out equal: 0.0 points apart, 95% interval
-3.3 to +3.3. With few examples 5e-4 was better: about 360 training tweets, 300 others to test,
test loss:

| learning rate | seed 0 | seed 1 |
|---|---|---|
| 2e-4 | 0.288 | 0.268 |
| 5e-4 | 0.255 | 0.249 |

5e-4 won both times here and in all three small-model pairs below, so it is the default. All
of this is one dataset with short answers. For long answers, compare it with `--lr 2e-4`.

### A tiny model on a CPU

SmolLM2-135M is about fifteen times smaller than the default. These runs show that the
machinery works and which way the settings push, not what the default model achieves.

**An easy task it can learn.** 240 made-up support tickets, each to be answered with a team
name: 192 to train, 24 to pick the checkpoint, 24 to test, under 4 minutes.

| | loss | exact match |
|---|---|---|
| original model | 6.64 | 0.00 |
| original + examples in prompt | 0.41 | 0.29 |
| fine-tuned | 0.0009 | 1.00 |

The tickets followed a pattern, so real data will not look this clean.

**Real, noisy data.** "Is this tweet about a real disaster?", 192 tweets to train, 24 to pick
the checkpoint, the same 200 to test. Always answering with the base rate would score a loss
of about 0.34, so anything near that has learned little.

| batch | learning rate | rank | seed | test loss | best update |
|---|---|---|---|---|---|
| 16 | 2e-4 | 16 | 0 | 0.369 | 6 of 41 |
| 8 | 2e-4 | 16 | 0 | 0.346 | 12 of 81 |
| 4 | 2e-4 | 16 | 0 | 0.327 | 26 of 162 |
| 4 | 2e-4 | 16 | 1 | 0.306 | 13 of 162 |
| 8 | 1e-4 | 16 | 0 | 0.355 | 12 of 81 |
| 8 | 5e-4 | 16 | 0 | 0.315 | 60 of 81 |
| 4 | 5e-4 | 16 | 0 | 0.292 | 26 of 162 |
| 4 | 5e-4 | 16 | 1 | 0.275 | 78 of 162 |
| 8 | 2e-4 | 64 | 0 | 0.332 | 6 of 81 |

- **Smaller batches helped on small data**, because they give more updates. That is why mw
  uses 4 below 200 training examples, 8 below 800 and 16 above.
- **5e-4 beat 2e-4 in all three pairs**, as it did with the default model above.
- **The best update usually came early.** After it the model memorises the training tweets,
  which is why mw keeps the update with the best validation loss, not the last.
- With one or two seeds, differences of 0.02 or less mean nothing: changing only the seed
  moved the loss by that much.

**Two processes against one.** On the CPU, with a tiny model made for the tests, two
processes sharing each batch gave the same validation loss at every check and the same
answers as one: on a CPU the numbers repeat exactly, so this checks the method itself.

## 9. Using it from other programs

`mw finetune serve MODEL` loads the model once and answers over HTTP:

```bash
curl -X POST http://localhost:8000/support-sft -H 'Content-Type: application/json' \
     -d '{"question": "Where is my order?"}'        # {"answer": "..."}
```

`questions` takes a list, `messages` a conversation, and `instances` rows with the columns of
the training file. Questions that arrive within a few hundredths of a second are answered
together, which a GPU does almost as fast as one. `--replicas 2` puts a copy on each of two
GPUs: with 32 requests at a time, one T4 answered 5.9 short questions per second and two
answered 10.2. Programs written for OpenAI's chat API work with the base URL
`http://localhost:8000/support-sft/v1` and any key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/support-sft/v1", api_key="unused")
client.chat.completions.create(model="support-sft", messages=[{"role": "user", "content": "Where is my order?"}])
```

It answers the same question always the same way and does not stream. It has no password:
`--host 0.0.0.0` opens it to everyone who can reach the machine.

An AI agent does the same work through [MCP](mcp-how-it-works.md): `finetune_advise`, `finetune_check`,
`finetune_train` (a background job) and `finetune_predict`. The tool result includes the
verdict, so the agent can tell you when fine-tuning was not worth it. An agent may not pass
its own `--metric` or a reward from a file, because that runs Python code, unless you start the server with
`mw mcp --allow-code`.

## 10. If the result is poor

- **Read `test_answers.jsonl` first.** Wrong labels in the data are the most common cause.
- **More and more varied examples** beat every setting. A few hundred clean ones is a good
  start.
- **"No clear difference" with a small test:** give a larger `--eval-data`.
- **Validation loss rises early:** normal on small data, and mw already kept the best update.
  More examples help most.
- **Many examples and the loss is still falling at the end:** `--rank 32` or `--epochs 5`.
- **Same task, larger model:** `--model Qwen/Qwen3.5-4B`.

## 11. The alternatives

What else exists, how it differs, and why it is in mw or not. A method gets in when people
are likely to have the data for it, when it fits a free Kaggle GPU, and when
[TRL](https://huggingface.co/docs/trl/index), the training library mw uses, maintains it.

### Learning from scores

| Method | What is different | In mw? |
|---|---|---|
| [GRPO](https://huggingface.co/papers/2402.03300) | Compares each answer with the average of its group, so no second model is needed | **Yes, experimental:** [`--method grpo`](grpo-how-it-works.md). No gain after SFT in our GPU test |
| [DAPO](https://huggingface.co/papers/2503.14476) | GRPO with every word weighted equally, and other fixes for stability | **Yes:** its loss is what `--method grpo` uses |
| [Dr. GRPO](https://huggingface.co/papers/2503.20783) | Corrects the preference for short answers in another way | No: one fix is enough |
| [GSPO](https://huggingface.co/papers/2507.18071), [SAPO](https://huggingface.co/papers/2511.20347), [VESPO](https://huggingface.co/papers/2602.10693) | Stay stable when the model has changed a lot since it wrote the answers | No: mw uses each answer once, right after it is written |
| [RLOO](https://huggingface.co/papers/2402.14740) | Older and simpler: compares each answer with the average of the others | No: very close to GRPO, which is more widely used |
| PPO | Trains a second model that predicts scores | No: more memory and more settings |
| [Evolution strategies](https://arxiv.org/abs/2509.24372v2) | Random changes to the weights, keeping what scores well; no gradients | No: promising, but TRL has no trainer for it |

### Learning from a stronger model

| Method | What is different | In mw? |
|---|---|---|
| Copying its answers | The stronger model answers your questions, and yours is fine-tuned on them | **Yes:** [`--method distill`](distill-how-it-works.md). In [a study of small models](https://arxiv.org/pdf/2609.35259) it did as well as the next one: 73% and 72%. So it did in our GPU test |
| [On-policy distillation](https://huggingface.co/papers/2306.13649) | Your model writes, and the stronger one corrects every word choice | No: [not better than copying](distill-how-it-works.md#7-measured) in our GPU test, and it needs both models in memory. In [the Qwen3 report](https://www.thinkingmachines.ai/blog/on-policy-distillation/) it beat reinforcement learning (74.4% against 67.6% on a maths test) with a tenth of the GPU hours |
| Self-distillation | The teacher is the same model with extra hints, such as the solution | No: [a study](https://arxiv.org/pdf/2609.39118) found that it helps only in narrow cases and can ruin a model |

### Learning from preferences

| Method | What it needs | In mw? |
|---|---|---|
| [DPO](https://huggingface.co/papers/2305.18290) | Pairs of a better and a worse answer | Not yet: few people have such pairs |
| [KTO](https://arxiv.org/html/2402.01306v4) | Single answers marked good or bad, like a thumbs-up button | No, but the first candidate: this data is easier to collect |
| [ORPO, SimPO, CPO](https://arxiv.org/html/2503.11701v1) | Preference data; they save DPO's second copy of the model | No: TRL calls ORPO and CPO experimental |
| Reward model + PPO (classic RLHF) | Many human comparisons, to train a judge first | No: needs the most data and compute |

### Not training at all

| Method | How it works | In mw? |
|---|---|---|
| Examples in the prompt | The model sees three solved examples with every question | **Yes:** every run compares against it (section 7) |
| Looking facts up | The model reads your documents when it answers | **Yes:** `mw rag` |
| [GEPA](https://arxiv.org/abs/2507.19457) | A strong model rewrites the prompt again and again, guided by the mistakes | No. A serious rival: its authors report results 6% better than GRPO on average, with up to 35 times fewer tries |

### Instead of LoRA

| Method | What is different | In mw? |
|---|---|---|
| Full fine-tuning | Changes every weight | No: needs several times the memory (section 3) |
| QLoRA | LoRA on a model loaded in 4-bit | **Yes,** only when nothing else fits (section 5) |
