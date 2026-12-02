"""Pick the best algorithm automatically (SPEC L-4).

compare a shortlist on a holdout -> optionally tune the winner -> refit on all data.
"""
from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from ..core import REGISTRY, Paradigm
from .metrics import DEFAULT_METRIC, METRIC_MODES
from .model import TrainedModel
from .train import TuneOptions, _is_distributed_input, compare, train

SHORTLIST = {
    Paradigm.CLASSIFICATION: ["logistic_regression", "random_forest", "lightgbm", "xgboost"],
    Paradigm.REGRESSION: ["ridge", "random_forest", "lightgbm", "xgboost"],
}


def auto_train(
    paradigm: str | Paradigm,
    X,
    y=None,
    *,
    candidates: Optional[list[str]] = None,
    tune_samples: int = 0,
    metric: Optional[str] = None,
    **train_kwargs: Any,
) -> tuple[TrainedModel, pd.DataFrame]:
    """Return (best model refit on all data, leaderboard)."""
    paradigm = Paradigm.parse(paradigm)
    metric = metric or DEFAULT_METRIC[paradigm]
    if METRIC_MODES.get(metric) is None:
        raise ValueError(f"Unknown metric {metric!r}; options: {sorted(METRIC_MODES)}")

    distributed = train_kwargs.get("distributed") or (
        train_kwargs.get("distributed") is None and _is_distributed_input(X))
    if distributed:
        names = candidates or [s.name for s in REGISTRY.list(paradigm, available_only=True) if s.distributed]
        if not names:
            raise ValueError("No installed algorithm supports the distributed tier; "
                             'pip install "medley-waters[boosting]"')
        model = train(paradigm, names[0], X, y, **train_kwargs)
        board = pd.DataFrame([{"algorithm": names[0], **model.metrics}])
        return model, board

    available = {s.name for s in REGISTRY.list(paradigm, available_only=True)}
    names = [n for n in (candidates or SHORTLIST[paradigm]) if candidates or n in available]
    # Default hyperparameters for the comparison, so algorithms are compared fairly.
    board = compare(paradigm, X, y, algorithms=names, metric=metric, **train_kwargs)
    ok = board[board[metric].notna()] if metric in board else board.iloc[0:0]
    if ok.empty:
        errors = "; ".join(f"{r.algorithm}: {r.error}" for r in board.itertuples() if hasattr(r, "error"))
        raise RuntimeError(f"Every candidate failed. {errors}")
    winner = ok.iloc[0]["algorithm"]
    tune = TuneOptions(num_samples=tune_samples, metric=metric) if tune_samples > 1 else None
    train_kwargs.pop("refit", None)
    model = train(paradigm, winner, X, y, tune_options=tune, refit=True, **train_kwargs)
    return model, board
