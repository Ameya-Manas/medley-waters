"""Medley-Waters: ML Algo Junction.

Pick the algorithm that fits your application; train and serve it on Ray.

    import medley_waters as mw

    mw.list_algorithms("classification")
    model = mw.train("classification", "lightgbm", df, target="label",
                     tune_options=mw.TuneOptions(num_samples=20))   # GPU used if present
    mw.serve(model, name="churn")   # POST /churn {"instances": [...]}
"""
from __future__ import annotations

from typing import Any, Optional

from . import algorithms as _builtin  # noqa: F401  (registers built-ins)
from .core import (REGISTRY, AlgorithmSpec, Estimator, GpuSupport, Paradigm, SklearnStyleEstimator,
                   register)
from .data.checks import check_data
from .devices import hardware
from .ray_backend import ModelDeployment, auto_train, TrainedModel, TuneOptions, compare, shutdown, train
from .ray_backend import serve_model as serve
from . import rag  # noqa: E402  (retrieval-augmented generation, SPEC Q; models load lazily)
from . import recommend  # noqa: E402  (recommendation systems, SPEC U)
from . import finetune  # noqa: E402  (LLM fine-tuning, SPEC FT)
from . import agent  # noqa: E402  (a language model proposes, plain code decides, SPEC AG)

__version__ = "0.23.0"


def list_algorithms(
    paradigm: Optional[str | Paradigm] = None, *, available_only: bool = False
) -> list[dict[str, Any]]:
    """JSON-friendly catalogue of algorithms; what a UI would render."""
    return [s.describe() for s in REGISTRY.list(paradigm, available_only=available_only)]


def get_algorithm(paradigm: str | Paradigm, name: str) -> AlgorithmSpec:
    return REGISTRY.get(paradigm, name)


load = TrainedModel.load

__all__ = [
    "AlgorithmSpec", "Estimator", "GpuSupport", "hardware", "ModelDeployment", "Paradigm", "REGISTRY",
    "SklearnStyleEstimator", "TrainedModel", "agent", "auto_train", "TuneOptions", "check_data", "compare", "finetune", "get_algorithm",
    "list_algorithms", "load", "rag", "recommend", "register", "serve", "shutdown", "train",
]
