"""The training job itself. Runs inside a Ray Train worker (SPEC FT-5), which owns a
GPU for the whole run: load, fit test, score the original, train, score again, save.
With several GPUs, one such process runs on each (FT-17); see team.py.

`Job` learns from example answers (SFT). `GrpoJob` in grpo.py replaces the steps that
differ when a model learns from scores, and distill.py holds the three jobs of distillation.

Everything is written to the run folder, so an interrupted run can be resumed.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .data import Example
from .evaluate import DIRECT, EXAMPLES, ORIGINAL, START, TUNED
from .settings import MAX_LENGTH_CAP, FinetuneError, Settings, load_function
from .team import Team

CHECKPOINTS = "checkpoints"
OUTCOME = "outcome.json"
BASELINE = "baseline.json"
CHECKS_PER_RUN = 12  # validation checks (and checkpoints) over a full run
PATIENCE = 3
RIVALS = (ORIGINAL, EXAMPLES, START, DIRECT)


def run(config: dict[str, Any]) -> None:
    """Entry point given to Ray Train. Problems the user can fix go to outcome.json; any
    other exception fails the Ray job with its traceback."""
    import ray.train

    folder = Path(config["folder"])
    if config["device"] == "cuda":
        import torch
        from ray.train.torch import get_device

        torch.cuda.set_device(get_device())  # from here on "cuda" means this process's own GPU
    team = Team.current()
    try:
        outcome = {"ok": True, **_job(config).run()}
    except FinetuneError as exc:
        outcome = {"ok": False, "error": str(exc)}
    except Exception as exc:
        import torch

        if not isinstance(exc, torch.OutOfMemoryError):
            raise
        outcome = {"ok": False, "error": "The GPU ran out of memory although the fit test passed (is another "
                                         "program using it?). Resume the run, or lower --max-length"}
    if team.lead or not outcome["ok"]:
        write_json(folder / OUTCOME, outcome)
    if team.size > 1 and not outcome["ok"]:
        # The other processes may be waiting for this one; failing the job stops them all.
        raise RuntimeError(outcome["error"])
    ray.train.report({"ok": float(outcome["ok"])})


def _job(config: dict[str, Any]):
    if config.get("job") == "advise":
        from .advice import Advise

        return Advise(config)
    if config.get("job"):
        from .distill import JOBS

        return JOBS[config["job"]](config)
    if config["settings"].get("method") == "grpo":
        from .grpo import GrpoJob

        return GrpoJob(config)
    return Job(config)


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_plain), encoding="utf-8")
    os.replace(tmp, path)


def _plain(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return str(v)


def longest_answer(tokens: list[int]) -> int:
    """Room for a written answer: a little more than the longest usual one."""
    ordered = sorted(tokens)
    return int(min(512, max(16, 1.25 * ordered[int(len(ordered) * 0.99)] + 8)))


def effective_batch(asked: Optional[int], n_train: int, workers: int = 1) -> int:
    """Smaller batches on small data, or an epoch would be only a few weight updates.
    Several GPUs split the same batch (FT-17); only a batch that does not divide evenly
    among them is rounded."""
    batch = asked or (16 if n_train >= 800 else 8 if n_train >= 200 else 4)
    return max(1, round(batch / workers)) * workers


def with_arrays(result: dict[str, Any]) -> dict[str, Any]:
    """What `score` returned, read back from a JSON file."""
    return {**result, "loss": None if result["loss"] is None else np.array(result["loss"]),
            "scores": {m: np.array(x) for m, x in result["scores"].items()}}


class Job:
    checks_per_run, patience = CHECKS_PER_RUN, PATIENCE
    checked = "loss"  # what a validation check measures, and whether more of it is better
    more_is_better = False
    all_done = "all epochs done"
    tuned_label = "fine-tuned model"

    def __init__(self, config: dict[str, Any]) -> None:
        from .progress import Progress

        self.cfg = config
        self.s = Settings.from_dict(config["settings"])
        self.folder = Path(config["folder"])
        self.device = config["device"]
        self.split: dict[str, list[Example]] = config["split"]
        self.started = config["started"]
        self.team = Team.current()
        self.progress = Progress(config.get("progress") or self.folder, self.started, silent=not self.team.lead)
        self.report: dict[str, Any] = {}
        self.four_bit = self.fused = False
        self.reward = None

    # ---- the whole run ----------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        self.quiet()
        self.prepare()
        self.load_and_fit()
        if self.cfg["mode"] == "check":
            return self.check_result()
        baseline = self.baseline()
        self.test_seconds = baseline[ORIGINAL]["seconds"]
        self.train()
        tuned = self.score(TUNED)
        self.after_training()
        if self.team.lead:
            self.finish(baseline, tuned)
        return self.report

    def quiet(self) -> None:
        import torch
        import transformers

        transformers.logging.set_verbosity_error()
        transformers.utils.logging.disable_progress_bar()
        if self.device == "cpu":
            torch.set_num_threads(int(self.cfg.get("threads") or os.cpu_count() or 1))

    def after_training(self) -> None:
        """Runs on every process while the trained model is still in memory."""

    # ---- text to tokens -----------------------------------------------------------------
    def open_model(self) -> None:
        """The tokenizer and what the model can read; the weights come later."""
        from transformers import AutoConfig

        from .chat import Chat
        from .hardware import load_tokenizer, model_limit

        self.progress.write("load", f"Loading {self.s.model}")
        try:
            self.tok = load_tokenizer(self.s.model)
            self.limit = model_limit(AutoConfig.from_pretrained(self.s.model))
        except (OSError, ValueError) as exc:
            raise FinetuneError(f"Could not load {self.s.model}: {str(exc).strip().splitlines()[0]}") from exc
        self.chat = Chat(self.tok)

    def prepare(self) -> None:
        from .chat import pick_max_length

        self.open_model()
        train = [(e, self.chat.encode_training(e.messages)) for e in self.split["train"]]
        lengths = [max(len(x) for x in enc) for _, enc in train]
        self.max_length = max(pick_max_length(lengths, self.s.max_length, self.limit, MAX_LENGTH_CAP),
                              self.cfg.get("max_length_at_least") or 0)
        too_long = {}
        self.train_items = [x for _, enc in train for x in enc if len(enc) and max(map(len, enc)) <= self.max_length]
        self.shot_pool = [e for (e, _), n in zip(train, lengths) if n <= self.max_length]
        too_long["train"] = len(train) - len(self.shot_pool)
        self.held: dict[str, list[Example]] = {}
        self.held_items = {}
        for part in ("valid", "test"):
            enc = [(e, self.chat.encode(e.context, e.answer)) for e in self.split[part]]
            kept = [(e, x) for e, x in enc if len(x) <= self.max_length]
            too_long[part] = len(enc) - len(kept)
            self.held[part], self.held_items[part] = [e for e, _ in kept], [x for _, x in kept]
        for part, items in (("training", self.train_items), ("validation", self.held["valid"]),
                            ("test", self.held["test"])):
            if not items:
                raise FinetuneError(f"No {part} example fits in {self.max_length} tokens; raise --max-length "
                                    f"(the longest example has {max(lengths):,})")
        self.set_batch()
        answers = [x.n_answer for x in self.train_items]
        self.max_new = self.s.max_new_tokens or longest_answer(answers)
        self.updates = max(1, int(np.ceil(len(self.train_items) / self.batch * self.s.epochs)))
        self.report["tokens"] = {"max_length": self.max_length, "longest_example": max(lengths),
                                 "median_example": int(np.median(lengths)), "left_out_too_long": too_long,
                                 "answer_tokens_trained": int(sum(answers))}
        self.report["examples"] = {"train": len(self.shot_pool), "valid": len(self.held["valid"]),
                                   "test": len(self.held["test"])}

    def set_batch(self) -> None:
        """The examples per weight update, and this process's share of them."""
        size = self.team.size
        self.batch = effective_batch(self.s.batch_size, len(self.train_items), size)
        saved = self.saved_fit()
        if saved and saved.get("batch"):  # other steps per epoch would not match the checkpoint
            self.batch = saved["batch"]
            if self.batch % size:
                raise FinetuneError(f"This run updates on {self.batch} examples at a time, which {size} GPUs cannot "
                                    "share equally. Resume it with --gpus 1")
        elif self.s.batch_size and self.batch != self.s.batch_size:
            self.progress.write("load", f"Batch size {self.batch} instead of {self.s.batch_size}, so that {size} GPUs "
                                        "can share it equally")
        self.share = self.batch // size

    # ---- model, precision and the fit test ------------------------------------------------
    def load_and_fit(self) -> None:
        import torch

        from .hardware import Precision, pick_precision

        self.precision = pick_precision(self.device)
        start = 8 if self.device == "cuda" else 4
        plans = {"auto": [False, True] if self.device == "cuda" else [False], "none": [False],
                 "4bit": [True]}[self.s.quantize]
        saved = self.saved_fit()
        if saved:  # a resumed run keeps its batch layout, or the step count would not match
            plans, start = [saved["four_bit"]], saved["micro_batch"]
        self.fit = None
        for four_bit in plans:
            tries = self.team.gather(self.try_fit(four_bit, start))
            if "overflow" in tries:
                # Rare: a model whose activations overflow fp16. Full precision works if it fits.
                self.progress.write("fit", "Half precision overflowed; using full precision")
                self.precision = Precision("fp32", "cuda")
                tries = self.team.gather(self.try_fit(four_bit, start))
            self.fit = self.agree(tries)
            if self.fit:
                self.four_bit = four_bit
                break
            if not four_bit and len(plans) > 1:
                self.progress.write("fit", "Not enough GPU memory at full size; trying 4-bit")
        if not self.fit:
            total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1024**3 if self.device == "cuda" else 0
            raise FinetuneError(f"{self.s.model} does not fit in {total:.0f} GB of GPU memory, even one example at a "
                                f"time{' in 4-bit' if plans[-1] else ''}. Try a smaller model, e.g. "
                                "--model Qwen/Qwen3.5-0.8B, or a lower --max-length")
        eta = self.estimate()
        if self.team.lead:
            write_json(self.folder / "fit.json", self.fit_record())
        params = [p for p in self.model.parameters() if p.requires_grad]
        gpu = torch.cuda.get_device_name() if self.device == "cuda" else None
        self.report["hardware"] = {
            "device": "gpu" if self.device == "cuda" else "cpu", "gpu": gpu, "gpus": self.team.size if gpu else 0,
            "processes": self.team.size,
            "precision": self.precision.name, "quantized": "4bit" if self.four_bit else None,
            "peak_memory_gb": None if self.fit.peak_gb is None else round(self.fit.peak_gb, 2)}
        self.report["training"] = {
            "method": self.s.method, "lora_rank": self.s.rank, "trained_parameters": sum(p.numel() for p in params),
            "learning_rate": self.s.lr, "batch_size": self.batch, "examples_at_once": self.fit.micro_batch,
            "planned_updates": self.updates,
            "estimated_training_seconds": round(eta, 3)}
        from .progress import duration

        many = f"{self.team.size} x " if self.team.size > 1 else ""
        what = f"{many}{gpu}, " if gpu else "CPU, "
        mem = f", {self.fit.peak_gb:.1f} GB peak{' on each' if many else ''}" if self.fit.peak_gb else ""
        self.progress.write("fit", f"{what}{self.precision.name}{', 4-bit' if self.four_bit else ''}{mem}; training "
                                   f"needs up to about {duration(eta)} ({self.updates:,} updates)",
                            estimated_training_seconds=round(eta, 1))

    def fit_record(self) -> dict[str, Any]:
        """What a resumed run must not decide again."""
        return {"four_bit": self.four_bit, "micro_batch": self.fit.micro_batch, "batch": self.batch}

    def estimate(self) -> float:
        """Seconds the planned training needs. Validation checks are forward passes only:
        about a third of a training pass each."""
        checks = min(self.checks_per_run, self.updates) * len(self.held["valid"]) / 3
        return self.fit.seconds_per_step / self.batch * (self.updates * self.batch + checks)

    def try_fit(self, four_bit: bool, start: int) -> Any:
        """Load the model and run the fit test on this process's GPU: a Fit, None when it is
        out of memory, or "overflow" when half precision cannot hold the model's numbers."""
        import torch

        from .hardware import cpu_batch, find_fit, free_memory, load_model

        self.model = None
        free_memory()
        try:
            self.add_lora(load_model(self.s.model, self.precision, four_bit))
            if not self.is_finite() and self.precision.name == "fp16":
                return "overflow"
            with self.trainer_loss():
                if self.device == "cpu" and not self.saved_fit():
                    start = cpu_batch(self.probe, start, sum(p.nbytes for p in self.model.parameters()))
                return find_fit(self.probe, self.share, start, self.device)
        except torch.OutOfMemoryError:
            return None

    def agree(self, fits: list) -> Any:
        """The fit every GPU can hold: the smallest batch, the highest memory and time."""
        from .hardware import Fit

        if not all(fits):
            return None
        micro = min(f.micro_batch for f in fits)
        peaks = [f.peak_gb for f in fits if f.peak_gb is not None]
        return Fit(micro, self.share // micro, max(peaks) if peaks else None, max(f.seconds_per_step for f in fits))

    def saved_fit(self) -> Optional[dict[str, Any]]:
        path = self.folder / "fit.json"
        return json.loads(path.read_text()) if self.cfg.get("resume") and path.exists() else None

    def add_lora(self, base) -> None:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model

        torch.manual_seed(self.s.seed)
        if self.s.start:  # go on with the adapter of a finished run (FT-36)
            self.model = PeftModel.from_pretrained(base, str(Path(self.s.start) / "adapter"), is_trainable=True)
            return
        config = LoraConfig(r=self.s.rank, lora_alpha=2 * self.s.rank, lora_dropout=0.0, bias="none",
                            target_modules="all-linear", task_type="CAUSAL_LM")
        self.model = get_peft_model(base, config)  # adapter weights stay in 32-bit

    @contextlib.contextmanager
    def trainer_loss(self):
        """Make the fit test compute the loss the way TRL's trainer does, in slices. The
        plain way holds a score for every word of the vocabulary at every position, several
        GB on long examples, and would call a model too big that trains fine."""
        base = self.model.get_base_model()
        try:
            from trl.trainer.utils import add_fused_lm_head

            add_fused_lm_head(base)
            self.fused = True
        except ImportError:  # moved in another TRL version: the test is then only stricter
            self.fused = False
        try:
            yield
        finally:
            if self.fused:
                base.__dict__.pop("forward", None)
            self.fused = False

    def is_finite(self) -> bool:
        import math

        return math.isfinite(self.loss([self.train_items[0]]).item())

    def loss(self, items: list):
        import torch

        from .chat import IGNORE

        width = max(map(len, items))
        ids = torch.tensor([x.input_ids + [self.chat.pad_id] * (width - len(x)) for x in items], device=self.device)
        labels = torch.tensor([x.labels + [IGNORE] * (width - len(x)) for x in items], device=self.device)
        mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in items], device=self.device)
        with self.precision.autocast():
            extra = {"fused_lm_head": True} if self.fused else {}
            return self.model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False, **extra).loss

    def probe_items(self, batch: int, longest: bool) -> list:
        if longest:
            return sorted(self.train_items, key=len)[-batch:]
        return random.Random(0).sample(self.train_items, min(batch, len(self.train_items)))

    def probe(self, batch: int, longest: bool) -> float:
        """One forward and backward pass, holding the optimizer's memory too."""
        import torch

        chosen = self.probe_items(batch, longest)
        self.model.train()
        if self.device == "cuda":
            self.model.gradient_checkpointing_enable()
            torch.cuda.synchronize()
        params = [p for p in self.model.parameters() if p.requires_grad]
        reserve = [torch.empty_like(p) for p in params for _ in range(2)]  # AdamW keeps two values per weight
        t = time.time()
        self.loss(chosen).backward()
        if self.device == "cuda":
            torch.cuda.synchronize()
        seconds = time.time() - t
        del reserve
        self.model.zero_grad(set_to_none=True)
        return seconds

    def check_result(self) -> dict[str, Any]:
        n = min(self.s.generate, len(self.held["test"]))
        self.report["evaluation"] = {"test_examples": len(self.held["test"]), "generated_examples": n}
        return self.report

    # ---- scoring --------------------------------------------------------------------------
    def score(self, name: str, contexts: Optional[list[list[dict]]] = None, part: str = "test") -> dict[str, Any]:
        """Loss on every test example; written answers for the first `generate` of them.
        Several GPUs divide the examples among them. `contexts` replaces the plain questions."""
        from .evaluate import LABELS, answer_losses, generate_answers, score_answers

        test, items = self.held[part], self.held_items[part]
        if contexts is None:
            contexts = [e.context for e in test]
        else:
            items = [self.chat.encode(c, e.answer) for c, e in zip(contexts, test)] if items else items
        self.model.eval()
        self.model.gradient_checkpointing_disable()
        off = self.model.disable_adapter() if name in (ORIGINAL, EXAMPLES) else contextlib.nullcontext()
        n = min(self.s.generate, len(test))
        batch = 16 if self.device == "cuda" else 4
        label = {EXAMPLES: "original model with a good prompt", TUNED: self.tuned_label}.get(name, LABELS[name])
        t = time.time()
        with off:
            self.progress.write("evaluate", f"Scoring the {label} on {len(test)} "
                                            f"{'test' if part == 'test' else 'validation'} examples")
            loss = answer_losses(self.model, self.team.share(items), self.chat.pad_id, self.precision.autocast,
                                 max(1, batch // 2)) if items else None
            writing = time.time()
            answers = generate_answers(self.model, self.chat, self.team.share(contexts[:n]), self.max_new,
                                       self.precision.autocast, batch, lambda k: self.progress.write(
                                           "evaluate", "", done=min(n, k * self.team.size), of=n)) if n else []
            writing = (time.time() - writing) / max(1, len(answers))  # on one GPU
        loss, answers = None if loss is None else np.array(self.team.merge(loss)), self.team.merge(answers)
        scores = {}
        if n and self.team.lead:  # the user's own functions run once per answer
            scores = score_answers(answers, test[:n], load_function(self.s.metric) if self.s.metric else None, self.reward)
        return {"loss": loss, "answers": answers, "scores": scores, **({"seconds_per_answer": writing} if n else {}),
                "seconds": max(self.team.gather(round(time.time() - t, 1)))}

    def baseline(self) -> dict[str, Any]:
        """The rivals (FT-20). Scored before training, so the time budget knows how
        long the final test takes; nothing about them influences training."""
        path = self.folder / BASELINE
        if self.cfg.get("resume") and path.exists():
            return {k: with_arrays(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items() if k in RIVALS}
        out: dict[str, Any] = {ORIGINAL: self.score(ORIGINAL)}
        if self.s.start:
            out[START] = self.score(START)
        if self.cfg.get("recipe"):
            out[EXAMPLES] = self.score(EXAMPLES, self.good_prompts(self.held["test"]))
        if self.team.lead:
            write_json(path, out)
        return out

    def good_prompts(self, questions: list[Example], near: bool = True) -> list[list[dict[str, str]]]:
        """Each question behind an instruction and the most similar training examples (FT-42)."""
        from .recipe import prompt

        budget = min(2 * MAX_LENGTH_CAP, self.limit or 2 * MAX_LENGTH_CAP) - self.max_new

        def fits(context: list[dict]) -> bool:
            return len(self.chat.prompt_ids(context)) <= budget

        r = self.cfg["recipe"]
        return [prompt(e.context, r["instruction"], r["near"][e.index] if near else [], fits) for e in questions]

    # ---- training --------------------------------------------------------------------------
    def train(self) -> None:
        import torch
        from transformers import PrinterCallback
        from transformers.trainer_utils import get_last_checkpoint

        ckpt_dir = self.folder / CHECKPOINTS
        last = get_last_checkpoint(str(ckpt_dir)) if self.cfg.get("resume") and ckpt_dir.is_dir() else None
        every = max(1, self.updates // self.checks_per_run)
        gpu = self.device == "cuda"
        common = dict(
            output_dir=str(ckpt_dir), max_steps=self.updates, per_device_train_batch_size=self.fit.micro_batch,
            gradient_accumulation_steps=self.fit.accumulation, learning_rate=self.s.lr, weight_decay=0.0,
            max_grad_norm=1.0, optim="adamw_torch", bf16=self.precision.name == "bf16", fp16=self.precision.name == "fp16",
            use_cpu=not gpu, gradient_checkpointing=gpu, gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every, save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model=f"eval_{self.checked}",
            greater_is_better=self.more_is_better, logging_steps=max(1, every // 4), report_to="none",
            disable_tqdm=True, seed=self.s.seed, data_seed=self.s.seed, pad_to_multiple_of=8 if gpu else None,
            dataloader_pin_memory=gpu, restore_callback_states_from_checkpoint=bool(last))
        if last and self.team.lead:
            _relocate(Path(last))
        self.team.wait()
        watch = _watch(self, self.reserve_seconds())
        trainer = self.make_trainer(common, watch)
        if trainer.args.world_size != self.team.size:  # they would train separately and nobody would notice
            raise RuntimeError(f"The trainer sees {trainer.args.world_size} process(es) instead of {self.team.size}")
        trainer.remove_callback(PrinterCallback)  # progress.jsonl carries this instead
        if last:
            self.progress.write("train", f"Resuming from update {last.rsplit('-', 1)[-1]}")
        t = time.time()
        trainer.train(resume_from_checkpoint=last)
        self.model = trainer.model
        value = f"validation_{self.checked}"
        history = [{"update": h["step"], value: h[f"eval_{self.checked}"]} for h in trainer.state.log_history
                   if f"eval_{self.checked}" in h]
        # The best metric can be 0, a valid reward.
        top = trainer.state.best_metric
        if not history or top is None or not np.isfinite(top):
            raise FinetuneError("Training produced no usable checkpoint (the loss is not a number). Try a lower --lr")
        why = watch[0].stopped or (f"validation {self.checked} stopped improving"
                                   if trainer.state.global_step < self.updates else self.all_done)
        best = (max if self.more_is_better else min)(history, key=lambda h: h[value])
        self.report["training"].update({
            "updates": trainer.state.global_step, "stopped_because": why, "best_update": best["update"],
            f"best_{value}": best[value], "validation_history": history, "seconds": round(time.time() - t, 1),
            "resumed": bool(last)})
        if gpu:
            peak = max(self.team.gather(torch.cuda.max_memory_reserved()))
            self.report["hardware"]["peak_memory_gb"] = round(peak / 1024**3, 2)
        del trainer
        from .hardware import free_memory

        free_memory()

    def make_trainer(self, common: dict[str, Any], callbacks: list):
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer

        def dataset(items) -> Dataset:
            return Dataset.from_dict({"input_ids": [x.input_ids for x in items], "labels": [x.labels for x in items]})

        args = SFTConfig(
            num_train_epochs=self.s.epochs, per_device_eval_batch_size=self.fit.micro_batch, lr_scheduler_type="cosine",
            warmup_steps=min(100, int(0.05 * self.updates)), max_length=None, packing=False,
            dataset_kwargs={"skip_prepare_dataset": True}, **common)
        return SFTTrainer(model=self.model, args=args, train_dataset=dataset(self.train_items),
                          eval_dataset=dataset(self.held_items["valid"]), processing_class=self.tok, callbacks=callbacks)

    def training_values(self, logs: dict[str, float]) -> dict[str, float]:
        """What a line of the trainer's log says about training, for progress.jsonl."""
        return {"loss": float(logs["loss"])} if "loss" in logs else {}

    def reserve_seconds(self) -> float:
        """Time to keep back for the final test and saving (--max-hours)."""
        return 1.3 * self.test_seconds + (30 if self.s.adapter_only else 120)

    # ---- results ---------------------------------------------------------------------------
    def finish(self, baseline: dict[str, Any], tuned: dict[str, Any]) -> None:
        from .evaluate import summarize

        results = self.contestants(baseline, tuned)
        test = self.held["test"]
        self.report["comparison"] = summarize(results, test, self.s.seed)
        if self.report["training"]["best_update"] == 0:
            self.report["comparison"]["advice"] += (" No checkpoint did better in validation than the model before this "
                                                    "training, so mw kept that model unchanged.")
        self.report["generation"] = {"max_new_tokens": self.max_new}
        with open(self.folder / "test_answers.jsonl", "w", encoding="utf-8") as fh:
            for i in range(len(tuned["answers"])):
                e = test[i]
                row = {"row": e.index, "question": e.context[-1]["content"], "reference": e.answer}
                row.update({k: r["answers"][i] for k, r in results.items()})
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.save()

    def contestants(self, baseline: dict[str, Any], tuned: dict[str, Any]) -> dict[str, Any]:
        return {**{k: baseline[k] for k in RIVALS if k in baseline}, TUNED: tuned}

    def save(self) -> None:
        from .hardware import free_memory

        self.progress.write("save", "Saving")
        self.model.save_pretrained(str(self.folder / "adapter"))
        self.tok.save_pretrained(str(self.folder / "adapter"))
        self.model = None
        free_memory()
        if not self.s.adapter_only:
            merge(self.s.model, self.folder / "adapter", self.folder / "merged", self.tok)


def _relocate(checkpoint: Path) -> None:
    """The trainer remembers its best checkpoint by full path. Point it at the same folder
    here, in case the run was copied (another notebook session or machine)."""
    path = checkpoint / "trainer_state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    best = state.get("best_model_checkpoint")
    if best and not Path(best).exists():
        name = best.replace("\\", "/").rsplit("/", 1)[-1]
        state["best_model_checkpoint"] = str(checkpoint.parent / name)
        write_json(path, state)


def merge(base: str, adapter: Path, out: Path, tok) -> None:
    """An ordinary model with the adapter folded in (FT-3). Always starts from the original
    weights in memory, so a 4-bit run also exports a full-quality model.

    Weights stored in bf16 become fp16, which takes the same space. bf16 keeps about 3
    digits, and what LoRA adds to a weight is often smaller than that, so it would be
    rounded away."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, dtype="auto")
    if model.dtype == torch.bfloat16:
        model = model.to(torch.float16)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))


def _watch(job: Job, reserve: float) -> list:
    """Trainer callbacks: time budget, progress lines, early stopping."""
    from transformers import EarlyStoppingCallback, TrainerCallback

    from .progress import duration

    class Watch(TrainerCallback):
        stopped: Optional[str] = None
        first: Optional[tuple[float, int]] = None

        def on_step_end(self, args, state, control, **kw):
            now = time.time()
            if self.first is None:
                self.first = (now, state.global_step)
            step_time = (now - self.first[0]) / max(1, state.global_step - self.first[1])
            limit = job.s.max_hours
            if limit is None:
                return control
            late = now - job.started + reserve + 2 * step_time > limit * 3600
            if any(job.team.gather(late)):  # all processes must stop at the same update
                self.stopped = f"time budget of {limit:g} h"
                control.should_training_stop = control.should_evaluate = control.should_save = True
            return control

        def on_log(self, args, state, control, logs=None, **kw):
            check = (logs or {}).get(f"eval_{job.checked}")
            values = job.training_values(logs or {}) if check is None else {f"validation_{job.checked}": float(check)}
            if not values:
                return
            left = None
            if self.first and state.global_step > self.first[1]:
                left = (time.time() - self.first[0]) / (state.global_step - self.first[1]) * (
                    state.max_steps - state.global_step)
            text = "" if check is None else (
                f"update {state.global_step}/{state.max_steps}, validation {job.checked} {check:.4f}"
                + (f", up to {duration(left)} left" if left else ""))
            job.progress.write("train", text, step=state.global_step, steps=state.max_steps,
                               seconds_left=None if left is None else round(left, 1), **values)

    return [Watch()] + ([EarlyStoppingCallback(early_stopping_patience=job.patience)] if job.patience else [])
