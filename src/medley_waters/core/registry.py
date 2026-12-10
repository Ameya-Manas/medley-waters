"""Algorithm registry: the single catalogue users (and a future UI) browse (SPEC R).

An algorithm is registered as an ``AlgorithmSpec``: metadata, capability flags
and a builder that returns an ``Estimator``. Built-in algorithms register on
import. Other packages add theirs through the ``medley_waters.algorithms``
entry point group, which is how Clustering and RAG (or a user's private model)
slot in without editing this package.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, Callable, Optional

from .base import Estimator
from .paradigms import Paradigm

ENTRY_POINT_GROUP = "medley_waters.algorithms"


@dataclass(frozen=True)
class GpuSupport:
    """How an algorithm uses a GPU (SPEC H-5).

    params     extra constructor params that switch the CPU class to GPU mode
    factory    dotted path of an alternative GPU class (e.g. a cuML estimator)
    requires   modules the GPU path needs, beyond the algorithm's own
    """

    params: dict[str, Any] = field(default_factory=dict)
    factory: Optional[str] = None
    requires: tuple[str, ...] = ()

    @property
    def installed(self) -> bool:
        return all(importlib.util.find_spec(m) is not None for m in self.requires)


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    paradigm: Paradigm
    # builder(spec, params, **options) -> Estimator. Options include device and column_types.
    builder: Callable[..., Estimator]
    description: str = ""
    family: str = ""  # e.g. "linear", "tree-ensemble", "boosting", "neural"
    default_params: dict[str, Any] = field(default_factory=dict)
    # Ray Tune search space (dict of tune.* distributions). A callable, so
    # importing the registry never imports Ray.
    search_space: Optional[Callable[[], dict[str, Any]]] = None
    requires: tuple[str, ...] = ()  # importable module names
    tags: tuple[str, ...] = ()
    # Capability flags (SPEC R-1)
    needs_scaling: bool = False  # linear, kernel and neural models
    accepts_sparse: bool = False  # can take TF-IDF / one-hot sparse matrices directly
    distributed: bool = False  # supports the Ray Train distributed tier (SPEC D-6)
    native_multilabel: bool = False  # else wrapped one-model-per-label (SPEC C-2)
    gpu: Optional[GpuSupport] = None
    # Regression training loss (SPEC G-2): "squared_error", "tweedie", "huber", ...
    loss: str = ""
    # A heavy model (a language model) whose trials and refits take every CPU of a node,
    # so its threads are not capped at one (SPEC N-7)
    whole_node: bool = False
    # Gradient-boosted trees (SPEC B): the library ("lightgbm", "xgboost", "catboost") whose
    # early stopping the estimator uses (B-1); "" = none
    early_stopping: str = ""
    # Constructor param that sets the model's thread count ("n_jobs", "thread_count"). The
    # model then uses every CPU its Ray trial holds, and a single fit holds a whole node (B-2)
    threads_param: str = ""
    # Categorical columns reach the model as strings, for its own encoding (CatBoost, B-3)
    native_categorical: bool = False

    @property
    def key(self) -> str:
        return f"{self.paradigm.value}/{self.name}"

    @property
    def missing(self) -> list[str]:
        return [m for m in self.requires if importlib.util.find_spec(m) is None]

    @property
    def available(self) -> bool:
        return not self.missing

    def build(self, params: Optional[dict[str, Any]] = None, **options: Any) -> Estimator:
        if self.missing:
            pkgs = " ".join(_PIP_NAMES.get(m, m) for m in self.missing)
            raise ImportError(f"{self.key} needs {self.missing}. Install with: pip install {pkgs}")
        return self.builder(self, {**self.default_params, **(params or {})}, **options)

    def describe(self) -> dict[str, Any]:
        """Plain-JSON description, suitable for a UI or an API listing (SPEC A-4)."""
        return {
            "key": self.key,
            "name": self.name,
            "paradigm": self.paradigm.value,
            "family": self.family,
            "description": self.description,
            "default_params": {k: _json(v) for k, v in self.default_params.items()},
            "tunable": self.search_space is not None,
            "requires": list(self.requires),
            "available": self.available,
            "tags": list(self.tags),
            "gpu": self.gpu is not None,
            "gpu_installed": bool(self.gpu and self.gpu.installed and self.available),
            "distributed": self.distributed,
            "multilabel": ("native" if self.native_multilabel else "per-label")
            if self.paradigm == Paradigm.CLASSIFICATION else None,
            "accepts_sparse": self.accepts_sparse,
            "loss": self.loss or None,
            "early_stopping": bool(self.early_stopping),
            "native_categorical": self.native_categorical,
        }


_PIP_NAMES = {"sklearn": "scikit-learn", "cuml": "cuml-cu12",
              "transformers": '"medley-waters[text]"', "sentence_transformers": '"medley-waters[text]"'}


def _json(v: Any) -> Any:
    return list(v) if isinstance(v, tuple) else v


class Registry:
    def __init__(self) -> None:
        self._specs: dict[str, AlgorithmSpec] = {}
        self._plugins_loaded = False

    def add(self, spec: AlgorithmSpec, *, overwrite: bool = False) -> AlgorithmSpec:
        if spec.key in self._specs and not overwrite:
            raise KeyError(f"{spec.key} is already registered")
        self._specs[spec.key] = spec
        return spec

    def get(self, paradigm: str | Paradigm, name: str) -> AlgorithmSpec:
        self._load_plugins()
        key = f"{Paradigm.parse(paradigm).value}/{name}"
        if key not in self._specs:
            options = ", ".join(s.name for s in self.list(paradigm))
            raise KeyError(f"No algorithm {key!r}. Options: {options}")
        return self._specs[key]

    def list(
        self, paradigm: str | Paradigm | None = None, *, available_only: bool = False
    ) -> list[AlgorithmSpec]:
        self._load_plugins()
        p = Paradigm.parse(paradigm) if paradigm else None
        return [
            s
            for s in self._specs.values()
            if (p is None or s.paradigm == p) and (not available_only or s.available)
        ]

    def _load_plugins(self) -> None:
        if self._plugins_loaded:
            return
        self._plugins_loaded = True
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            hook = ep.load()  # a callable taking the registry
            hook(self)


REGISTRY = Registry()


def register(spec: AlgorithmSpec) -> AlgorithmSpec:
    return REGISTRY.add(spec)
