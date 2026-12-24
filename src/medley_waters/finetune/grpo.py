"""GRPO: learning from scores instead of example answers (SPEC FT-32 .. FT-36).

The model writes several answers to a question. The reward scores them, and training makes
the answers that beat their group's average more likely and the others less likely. TRL's
`GRPOTrainer` does the update; this file gives it medley-waters' prompts, answers, rewards
and validation.
"""
from __future__ import annotations

import math
import os
import random
import time
from typing import Any

import numpy as np

from .chat import Encoded, pick_max_length
from .evaluate import answer_text, generate_answers, generate_ids
from .rewards import Reward, only_built_in
from .settings import MAX_LENGTH_CAP, FinetuneError
from .worker import Job, longest_answer

QUESTIONS_PER_UPDATE = 4
MAX_UPDATES = 300  # when --epochs is not given
MAX_PASSES = 3.0
NO_ANSWERS_LENGTH = 256
TRIED_QUESTIONS = 20  # questions the check before training tries (FT-33)
ENOUGH_DIFFER = 0.1
VALIDATION_QUESTIONS = 128


def answers_per_update(questions: int, samples: int, workers: int = 1) -> int:
    """All answers of one update. GPUs share them equally, so a few questions may be added."""
    while questions * samples % workers:
        questions += 1
    return questions * samples


def verdict(tried: dict[str, Any], built_in: bool) -> str:
    """Why these scores can or cannot teach the model anything (FT-33)."""
    if tried["questions_that_differ"] >= ENOUGH_DIFFER:
        return "ok"
    if built_in and tried["mean_reward"] >= 0.95:
        return "almost every answer already gets full marks, so this reward has nothing left to teach"
    if built_in and tried["mean_reward"] <= 0.05:
        return ("almost no answer earns anything, so the model cannot tell what is good. Fine-tune on example answers "
                "first and pass that run with --start, or use a reward that gives part of the marks")
    return ("the answers to a question almost always get the same score, so there is nothing to learn from. Use a "
            "reward that tells good answers from better ones")


class GrpoJob(Job):
    # No early stopping: the reward of a few answers jumps around more than a loss does, and
    # the answers mw writes in use improve later than the varied ones it learns from.
    checks_per_run, patience = 8, None
    checked, more_is_better, all_done = "reward", True, "all updates done"

    # ---- questions ------------------------------------------------------------------------
    def prepare(self) -> None:
        self.open_model()
        self.reward = Reward(self.s.reward)
        self.tried: dict[str, Any] = {}
        answered = all(e.has_answer for part in self.split.values() for e in part)
        train = self.split["train"]
        self.max_new = self.s.max_new_tokens or (
            longest_answer([len(self.chat.ids(e.answer)) + 1 for e in train]) if answered else NO_ANSWERS_LENGTH)
        prompts = {part: [self.chat.prompt_ids(e.context) for e in rows] for part, rows in self.split.items()}
        lengths = [len(p) + self.max_new for p in prompts["train"]]
        self.max_length = pick_max_length(lengths, self.s.max_length, self.limit, MAX_LENGTH_CAP)
        self.held, self.held_items, too_long = {}, {}, {}
        for part, rows in self.split.items():
            kept = [(e, p) for e, p in zip(rows, prompts[part]) if len(p) + self.max_new <= self.max_length]
            too_long[part] = len(rows) - len(kept)
            if not kept:
                raise FinetuneError(f"No {part} question leaves room for an answer of {self.max_new} tokens within "
                                    f"{self.max_length}; raise --max-length or lower --max-new-tokens")
            examples = [e for e, _ in kept]
            if part == "train":
                self.shot_pool, self.prompts = examples, [p for _, p in kept]
                # The memory test needs whole sequences: the question and the longest answer.
                self.train_items = [Encoded(p + self.chat.stop_ids[:1] * self.max_new,
                                            [-100] * len(p) + self.chat.stop_ids[:1] * self.max_new) for _, p in kept]
            else:
                self.held[part] = examples
                self.held_items[part] = [self.chat.encode(e.context, e.answer) for e in examples] if answered else []
        self.set_batch()
        questions = self.batch // self.s.samples
        passes = self.s.epochs or MAX_PASSES
        # The trainer uses whole updates only; questions left over come in the next pass.
        self.updates = max(1, math.floor(len(self.prompts) / questions * passes))
        if self.s.epochs is None:
            self.updates = min(self.updates, MAX_UPDATES)
        self.report["tokens"] = {"max_length": self.max_length, "longest_example": max(lengths),
                                 "median_example": int(np.median(lengths)), "left_out_too_long": too_long,
                                 "longest_answer": self.max_new}
        self.report["examples"] = {"train": len(self.prompts), "valid": len(self.held["valid"]),
                                   "test": len(self.held["test"])}

    def set_batch(self) -> None:
        size, samples = self.team.size, self.s.samples
        asked = min(self.s.batch_size or QUESTIONS_PER_UPDATE, len(self.prompts))
        saved = self.saved_fit()
        self.batch = saved["batch"] if saved and saved.get("batch") else answers_per_update(asked, samples, size)
        if self.batch % size:
            raise FinetuneError(f"This run learns from {self.batch} answers at a time, which {size} GPUs cannot share "
                                "equally. Resume it with --gpus 1")
        if self.batch // samples > len(self.prompts):
            raise FinetuneError(f"{size} GPUs need at least {self.batch // samples} training questions; use --gpus 1")
        self.share = self.batch // size
        self.writing = self.share  # answers written at once, fewer when memory runs out

    # ---- writing answers --------------------------------------------------------------------
    def write_answers(self, prompts: list[list[int]], sample: bool) -> list[list[int]]:
        """Answers as tokens. In evaluation mode, where gradient checkpointing is off and
        the model may reuse what it has already read."""
        import torch

        training = self.model.training
        self.model.eval()
        try:
            ids, self.writing = generate_ids(self.model, self.chat, prompts, self.max_new, self.precision.autocast,
                                             self.writing, sample=sample)
        finally:
            self.model.train(training)
        if self.device == "cuda":
            torch.cuda.empty_cache()  # the update that follows needs this memory in one piece
        return ids

    # ---- before training ----------------------------------------------------------------------
    def estimate(self) -> float:
        """Seconds the planned training needs, measured on real answers, which also show
        whether the reward tells answers apart (FT-33)."""
        saved = self.saved_fit() or {}
        self.tried = saved.get("tried") or self.try_reward()
        valid = min(len(self.held["valid"]), VALIDATION_QUESTIONS)
        writing = self.tried["seconds_per_answer"] / self.team.size
        checks = self.checks_per_run * valid * writing
        update = self.fit.seconds_per_step + self.batch * writing
        if saved.get("updates"):  # another number would move the checks and the end of the run
            self.updates = saved["updates"]
        elif self.s.max_hours:  # spread the checks over the updates that the time budget allows
            tests = (4 if self.s.start else 3) * min(self.s.generate, len(self.held["test"])) * writing
            left = self.s.max_hours * 3600 - (time.time() - self.started) - tests - checks
            fitting = max(self.checks_per_run, int(left / update))
            self.updates = min(self.updates, min(self.team.gather(fitting)))
        eta = self.updates * update + min(1, self.updates / self.checks_per_run) * checks
        if self.tried["verdict"] != "ok" and self.cfg["mode"] != "check":
            raise FinetuneError(f"Nothing was trained: {self.tried['verdict']}")
        return eta

    def try_reward(self) -> dict[str, Any]:
        """Several answers to a few training questions, with their rewards."""
        import torch

        samples = self.s.samples
        chosen = random.Random(self.s.seed).sample(range(len(self.prompts)), min(TRIED_QUESTIONS, len(self.prompts)))
        self.progress.write("fit", f"Trying the reward: {samples} answers to each of {len(chosen)} questions")
        jobs = [i for i in chosen for _ in range(samples)]
        torch.manual_seed(self.s.seed + 1000 * (self.team.rank + 1))  # every GPU writes different answers
        mine = self.team.share(jobs)
        t = time.time()
        ids = self.write_answers([self.prompts[i] for i in mine], sample=True)
        seconds = (time.time() - t) / max(1, len(mine))
        texts = [answer_text(self.chat, x) for x in ids]
        rewards = [self.reward(a, self.shot_pool[i]) for a, i in zip(texts, mine)]
        cut = [len(x) >= self.max_new and x[-1] not in self.chat.stop_ids for x in ids]
        rows = self.team.merge(list(zip(texts, rewards, cut)))
        scores = np.array([r for _, r, _ in rows]).reshape(len(chosen), samples)
        spread = scores.max(1) - scores.min(1)
        widest = int(spread.argmax())
        answers = [a for a, _, _ in rows[widest * samples:(widest + 1) * samples]]
        best, worst = int(scores[widest].argmax()), int(scores[widest].argmin())
        out = {"questions": len(chosen), "answers_per_question": samples, "mean_reward": float(scores.mean()),
               "questions_that_differ": float((spread > 1e-6).mean()), "cut_off": float(np.mean([c for *_, c in rows])),
               "seconds_per_answer": max(self.team.gather(seconds)),
               "example": {"question": self.shot_pool[chosen[widest]].context[-1]["content"],
                           "best": {"answer": answers[best], "reward": float(scores[widest, best])},
                           "worst": {"answer": answers[worst], "reward": float(scores[widest, worst])}}}
        out["verdict"] = verdict(out, only_built_in(self.s.reward))
        self.progress.write("fit", f"Average reward {out['mean_reward']:.2f}; the answers got different scores for "
                                   f"{out['questions_that_differ']:.0%} of the questions", reward=out["mean_reward"])
        if out["cut_off"] > 0.5:
            self.progress.write("fit", f"Warning: {out['cut_off']:.0%} of the answers were cut off at {self.max_new} "
                                       "tokens; consider a higher --max-new-tokens", warning=True)
        if self.cfg["mode"] != "check" and out["verdict"] == "ok":
            out["validation_reward_before"] = self.validation_reward()
            self.progress.write("fit", f"Validation reward before training: {out['validation_reward_before']:.4f}")
        return out

    def load_and_fit(self) -> None:
        super().load_and_fit()
        self.report["training"].update({
            "reward": self.s.reward, "answers_per_question": self.s.samples, "batch_size": self.batch // self.s.samples,
            "answers_per_update": self.batch, "tried_before": self.tried})

    def fit_record(self) -> dict[str, Any]:
        return {**super().fit_record(), "tried": self.tried, "updates": self.updates}

    def validation_reward(self) -> float:
        """Average reward of greedy answers to validation questions."""
        rows = self.held["valid"][:VALIDATION_QUESTIONS]
        mine = self.team.share(rows)
        ids = self.write_answers([self.chat.prompt_ids(e.context) for e in mine], sample=False)
        return float(np.mean(self.team.merge([self.reward(answer_text(self.chat, x), e) for x, e in zip(ids, mine)])))

    # ---- training -------------------------------------------------------------------------------
    def train(self) -> None:
        """The model as it was before training counts as a checkpoint too, "update 0" (FT-34)."""
        import torch

        before = self.tried["validation_reward_before"]
        weights = {name: p.detach().cpu().clone() for name, p in self.model.named_parameters() if p.requires_grad}
        super().train()
        result = self.report["training"]
        if result["best_validation_reward"] > before:
            return
        now = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, saved in weights.items():
                now[name].copy_(saved)
        result.update({"best_update": 0, "best_validation_reward": before})
        self.progress.write("train", f"No check beat the validation reward before training ({before:.4f}), so the model "
                                     "stays as it was")

    def make_trainer(self, common: dict[str, Any], callbacks: list):
        os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")  # `rollout_func` may change; pyproject pins trl < 2
        from datasets import Dataset
        from transformers import Trainer
        from trl import GRPOConfig, GRPOTrainer

        job, texts = self, [self.chat.render(e.context, generate=True) for e in self.shot_pool]
        tokens = dict(zip(texts, self.prompts))

        def rollout(prompts: list[str], trainer) -> dict[str, Any]:
            ids = [tokens[p] for p in prompts]
            return {"prompt_ids": ids, "completion_ids": job.write_answers(ids, sample=True), "logprobs": None}

        def reward(completions: list[str], completion_ids: list[list[int]], row: list[int], **_: Any) -> list[float]:
            return [job.reward(answer_text(job.chat, ids), job.shot_pool[i]) for ids, i in zip(completion_ids, row)]

        class GRPO(GRPOTrainer):
            def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
                """Greedy answers, as in use, instead of a loss that means little here."""
                metrics = {f"{metric_key_prefix}_reward": job.validation_reward()}
                Trainer.log(self, dict(metrics))
                self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
                return metrics

        self.model.generation_config.eos_token_id = self.chat.stop_ids  # where an answer ends, for TRL's statistics
        data = Dataset.from_dict({"prompt": texts, "row": list(range(len(texts)))})
        args = GRPOConfig(
            num_generations=self.s.samples, max_completion_length=self.max_new, temperature=1.0, beta=0.0,
            loss_type="dapo", lr_scheduler_type="constant_with_warmup", warmup_steps=min(10, int(0.05 * self.updates)),
            per_device_eval_batch_size=self.s.samples, **common)
        return GRPO(model=self.model, reward_funcs=reward, args=args, train_dataset=data, eval_dataset=data.select([0]),
                    processing_class=self.tok, callbacks=callbacks, rollout_func=rollout)

    def training_values(self, logs: dict[str, float]) -> dict[str, float]:
        names = {"reward": "reward", "completions/mean_length": "answer_tokens", "frac_reward_zero_std": "same_score"}
        return {new: float(logs[old]) for old, new in names.items() if logs.get(old) is not None}
