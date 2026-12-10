"""Early stopping for gradient-boosted trees (SPEC B-1).

A boosted model adds trees one at a time. Too few trees underfit, too many overfit, and
the right number depends on the data and the learning rate. Instead of a fixed count,
every fit of LightGBM, XGBoost or CatBoost:

1. holds out a slice of its own training rows (10%, or 20% below 2,000 rows; stratified
   by class, so every class keeps rows on both sides),
2. adds trees, up to ``max_rounds``, until the held-out loss has not improved for
   ``patience`` rounds (about 2.5 / learning_rate, between 20 and 300),
3. refits on all its rows with the best count, scaled up by the share of rows it gains
   (rows / training rows). Above ``REFIT_MAX_ROWS`` it keeps the early-stopped model
   instead, since the held-out slice matters little there and a second fit is costly.

The held-out slice comes from the rows the fit was given, so cross-validation scores
stay honest: a fold's validation rows never pick the number of trees.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_VALID_ROWS = 30  # below this many held-out rows, keep the fixed n_estimators
SMALL_DATA_ROWS = 2_000  # below this, hold out 20% instead of 10%
REFIT_MAX_ROWS = 50_000  # above this, keep the early-stopped model (no second fit)
ROUNDS_PARAM = {"lightgbm": "n_estimators", "xgboost": "n_estimators", "catboost": "iterations"}


def valid_fraction(n_rows: int) -> float:
    return 0.2 if n_rows < SMALL_DATA_ROWS else 0.1


def patience(learning_rate: Any) -> int:
    """Rounds without improvement before stopping: smaller steps need more patience."""
    try:
        lr = float(learning_rate)
    except (TypeError, ValueError):
        lr = 0.05
    return int(min(300, max(20, round(2.5 / max(lr, 1e-4)))))


def can_early_stop(est, yt) -> bool:
    """Early stopping needs a library that supports it, enough rows for a held-out slice,
    and a model that takes the labels in one piece (not one model per label, C-2)."""
    if not getattr(est, "early_stopping", False) or not getattr(est, "es_library", ""):
        return False
    if est.task == "multilabel" and not est.native_multilabel:
        return False
    n = len(yt)
    return int(n * valid_fraction(n)) >= MIN_VALID_ROWS


def inner_split(yt, task: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(train rows, held-out rows). For single-label classification, each class sends
    floor(fraction x its count) rows to the held-out side and keeps at least one row for
    training, so the training part always has every class."""
    n = len(yt)
    frac = valid_fraction(n)
    rng = np.random.default_rng(seed)
    if task in ("binary", "multiclass"):
        codes = np.asarray(yt).ravel()
        valid = []
        for c in np.unique(codes):
            rows = np.flatnonzero(codes == c)
            k = min(int(len(rows) * frac), len(rows) - 1)
            if k > 0:
                valid.append(rng.choice(rows, size=k, replace=False))
        va = np.sort(np.concatenate(valid)) if valid else np.array([], dtype=int)
    else:
        va = np.sort(rng.choice(n, size=int(n * frac), replace=False))
    mask = np.ones(n, dtype=bool)
    mask[va] = False
    return np.flatnonzero(mask), va


def _rows(X, idx: np.ndarray):
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[idx]
    if sp.issparse(X):
        return X[idx]
    return np.asarray(X)[idx]


def fit_with_early_stopping(est, device: str, Xt, yt):
    """Fit est's library model with early stopping; returns the fitted library model and
    records the chosen number of rounds on ``est.best_rounds_``."""
    lib = est.es_library
    rounds_param = ROUNDS_PARAM[lib]
    wait = patience(est.params.get("learning_rate", 0.05))
    tr, va = inner_split(yt, est.task, seed=int(est.params.get("random_state", 0) or 0))
    X_tr, X_va, y_tr, y_va = _rows(Xt, tr), _rows(Xt, va), _rows(yt, tr), _rows(yt, va)

    if lib == "lightgbm":
        import lightgbm

        model = est._make(device, {rounds_param: est.max_rounds})
        with warnings.catch_warnings():  # LightGBM 4.7 prefers eval_X/eval_y; 4.0 needs eval_set
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                      callbacks=[lightgbm.early_stopping(wait, verbose=False)])
        best = int(getattr(model, "best_iteration_", 0) or 0) or est.max_rounds
    elif lib == "xgboost":
        model = est._make(device, {rounds_param: est.max_rounds, "early_stopping_rounds": wait})
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        best = int(getattr(model, "best_iteration", est.max_rounds - 1)) + 1
    elif lib == "catboost":
        model = est._make(device, {rounds_param: est.max_rounds})
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=wait, verbose=False)
        best = int(model.get_best_iteration() or 0) + 1
    else:
        raise ValueError(f"No early stopping for library {lib!r}")

    n = len(yt)
    est.best_rounds_ = best
    est.early_stopping_info_ = {"held_out_rows": len(va), "patience": wait, "best_rounds": best}
    if n > REFIT_MAX_ROWS:
        est.early_stopping_info_["refit"] = False
        return model
    rounds = max(1, int(round(best * n / max(len(tr), 1))))
    est.early_stopping_info_.update(refit=True, final_rounds=rounds)
    final = est._make(device, {rounds_param: rounds})
    final.fit(Xt, yt, **({"verbose": False} if lib in ("xgboost", "catboost") else {}))
    return final
