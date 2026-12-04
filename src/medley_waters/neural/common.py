"""Shared pieces of the neural tabular models (SPEC M)."""
from __future__ import annotations

import os
from typing import Any, Optional

from ..core.base import SklearnStyleEstimator

# SPEC M-4: in auto mode each model joins the candidates only up to these row counts,
# so a CPU-only run stays bounded. Above them it is skipped (and the leaderboard says so).
NEURAL_ALGORITHMS = ("tabicl", "tabm")
MAX_ROWS = {
    "tabicl": {"cpu": 3_000, "gpu": 100_000},
    "tabm": {"cpu": 20_000, "gpu": 1_000_000},
}
NEURAL_ENV = "MW_NEURAL"  # auto | on | off, used when neural is not given
MAX_ROWS_ENV = "MW_NEURAL_MAX_ROWS"  # e.g. "tabicl=10000,tabm=200000" (applies to CPU and GPU)


def max_rows(name: str, on_gpu: bool) -> int:
    limit = MAX_ROWS[name]["gpu" if on_gpu else "cpu"]
    for part in os.environ.get(MAX_ROWS_ENV, "").split(","):
        k, _, v = part.partition("=")
        if k.strip() == name and v.strip().isdigit():
            limit = int(v)
    return limit


def neural_candidates(mode: Any, n_rows: int, *, on_gpu: bool,
                      available: set[str]) -> tuple[list[str], list[dict]]:
    """SPEC M-4: which neural models join auto mode, and a note for each one left out.

    mode  None: env MW_NEURAL, else "auto". "auto": those installed and within their row limit; "on": every
          installed one, whatever the size; "off": none.
    """
    if mode is None:
        mode = os.environ.get(NEURAL_ENV) or "auto"
    mode = {True: "on", False: "off"}.get(mode, mode) if not isinstance(mode, str) else mode.lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"neural must be 'auto', 'on' or 'off', not {mode!r}")
    if mode == "off":
        return [], []
    names, skipped = [], []
    for name in NEURAL_ALGORITHMS:
        if name not in available:
            skipped.append({"algorithm": name, "error": "not installed (needs torch and "
                            f"{'tabicl' if name == 'tabicl' else 'tabm'})"})
            continue
        limit = max_rows(name, on_gpu)
        if mode == "auto" and n_rows > limit:
            skipped.append({"algorithm": f"{name} (skipped: {n_rows:,} rows > {limit:,} on "
                                         f"{'GPU' if on_gpu else 'CPU'}; --neural on to force)"})
            continue
        names.append(name)
    return names, skipped


def torch_threads() -> int:
    """The CPUs Ray assigned to this worker (all of them on the driver)."""
    try:
        import ray

        if ray.is_initialized():
            cpus = ray.get_runtime_context().get_assigned_resources().get("CPU")
            if cpus:
                return max(1, int(cpus))
    except Exception:
        pass
    return os.cpu_count() or 1


def torch_device(device: Optional[str]):
    import torch

    if device in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to this process")
        return torch.device("cuda")
    return torch.device("cpu")


def device_on_load(device: Optional[str]) -> str:
    """A model trained on a GPU predicts on one only where there is one (SPEC S-3)."""
    from ..devices import device_policy, gpu_available_here

    use_gpu = device in ("cuda", "gpu") and device_policy() != "cpu" and gpu_available_here()
    return "cuda" if use_gpu else "cpu"


class NeuralEstimator(SklearnStyleEstimator):
    """Preprocessing (dense, scaled) + a neural model that is told the task."""

    def _make(self, device: str):
        model = super()._make(device)
        inner = getattr(model, "estimator", model)  # MultiOutputClassifier wraps it
        if hasattr(inner, "task"):
            inner.task = self.task
        return model


def neural_builder(path: str):
    def builder(spec, params: dict[str, Any], **options: Any) -> NeuralEstimator:
        return NeuralEstimator(spec, path, **options, **params)

    return builder
