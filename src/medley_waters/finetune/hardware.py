"""Precision, memory and model loading (SPEC FT-13 .. FT-16)."""
from __future__ import annotations

import contextlib
import gc
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .settings import FinetuneError


@dataclass
class Precision:
    name: str  # bf16 | fp16 | fp32
    device: str  # cuda | cpu

    @property
    def dtype(self):
        import torch

        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[self.name]

    def autocast(self):
        import torch

        if self.name == "fp32":
            return contextlib.nullcontext()
        return torch.autocast(self.device, dtype=self.dtype)


def pick_precision(device: str) -> Precision:
    """bf16 only where the GPU has it in hardware (FT-15). PyTorch's default check also
    says yes for cards that merely emulate it, such as the T4, where it is slow."""
    import torch

    if device != "cuda":
        return Precision("fp32", "cpu")
    native = torch.cuda.is_bf16_supported(including_emulation=False)
    return Precision("bf16" if native else "fp16", "cuda")


def free_memory() -> None:
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name: str, precision: Precision, four_bit: bool = False):
    import torch
    from transformers import AutoModelForCausalLM

    kw: dict[str, Any] = {"dtype": precision.dtype}
    if four_bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise FinetuneError('4-bit training needs bitsandbytes: pip install "medley-waters[finetune]"') from exc
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=precision.dtype)
        kw["device_map"] = {"": torch.cuda.current_device() if precision.device == "cuda" else "cpu"}
    with one_at_a_time():
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
        model = model if four_bit else model.to(precision.device)
        return model.train().eval()  # both modes, because each can bring its own GPU code


@contextmanager
def one_at_a_time() -> Iterator[None]:
    """The processes of this machine load models in turn. On first use transformers fetches
    GPU code for some models and checks its files; that check fails when another process
    imports the same code at that moment, because Python then writes into its folder."""
    from filelock import FileLock
    from huggingface_hub.constants import HF_HUB_CACHE

    lock = None
    try:
        Path(HF_HUB_CACHE).mkdir(parents=True, exist_ok=True)
        lock = FileLock(Path(HF_HUB_CACHE) / ".medley-waters.lock")
        lock.acquire()
    except (OSError, NotImplementedError):  # a cache that cannot be written, or without locks
        lock = None
    try:
        yield
    finally:
        if lock:
            lock.release()


def model_limit(config) -> Optional[int]:
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    return getattr(text, "max_position_embeddings", None)


@dataclass
class Fit:
    micro_batch: int
    accumulation: int
    peak_gb: Optional[float]
    seconds_per_step: float  # one weight update on examples of typical length


def micro_batches(effective: int, start: int) -> list[int]:
    """Sizes to try, largest first; each divides the batch (one GPU's share of it), which
    never changes."""
    sizes = [b for b in range(min(start, effective), 0, -1) if effective % b == 0]
    return [b for i, b in enumerate(sizes) if i == 0 or b <= sizes[0] // 2 ** i or b == 1]


def cpu_batch(step: Callable[[int, bool], float], start: int, model_bytes: int) -> int:
    """How many of the longest examples fit into free memory at once. A computer that runs out
    of it does not raise an error like a GPU: the process is killed. So one example is measured,
    and the rest is arithmetic, with room to spare. All memory but the model's own counts as the
    example's, because a step also reuses what loading the model left behind."""
    import threading

    import psutil

    me, stop = psutil.Process(), threading.Event()
    peak = me.memory_info().rss
    free = psutil.virtual_memory().available

    def watch() -> None:
        nonlocal peak
        while not stop.wait(.02):
            peak = max(peak, me.memory_info().rss)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        step(1, True)
    finally:
        stop.set()
        watcher.join()
    return max(1, min(start, int(.6 * free / max(peak - model_bytes, 1))))


def find_fit(step: Callable[[int, bool], float], effective: int, start: int, device: str) -> Optional[Fit]:
    """FT-13: one real forward and backward pass on the longest examples, with smaller and
    smaller batches. `step(batch, longest)` returns its seconds. None = nothing fits."""
    import torch

    for batch in dict.fromkeys(micro_batches(effective, start)):
        try:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            step(batch, True)
            peak = None
            if device == "cuda":
                peak = torch.cuda.max_memory_reserved()
                total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
                if peak > 0.94 * total and batch > 1:
                    raise torch.OutOfMemoryError("too close to the limit")
            typical = step(batch, False)
            return Fit(batch, effective // batch, None if peak is None else peak / 1024**3,
                       typical * (effective // batch))
        except torch.OutOfMemoryError:
            pass
        free_memory()
    return None
