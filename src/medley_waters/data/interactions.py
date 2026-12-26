"""Target-aware engineered features, after TabPrep (SPEC F-11 .. F-14).

TabPrep (Tschalzev et al., NeurIPS 2026) showed that a few generic feature generators
close much of the gap between plain models and hand-engineered Kaggle solutions. Three of
its ideas are built here, each as a scikit-learn transformer that runs inside the model's
preprocessing, so it is fitted on the training rows of each fold only:

- ``ArithmeticFeatures`` (F-11): a + b, a - b, a x b and a / b for pairs of numeric
  columns, kept only when the new column tracks the target more closely than both of its
  parents (rank correlation). Trees split on one column at a time, so a ratio such as
  price per square foot is hard for them to build from its parts.
- ``TargetEncodedCategories`` (F-12): each category, and each pair of categories,
  replaced by the average target of its rows. During training every row's value comes
  from the other folds' rows (cross-fitting, scikit-learn's TargetEncoder), so a row's
  own label never leaks into its feature.
- ``GroupDeviation`` (F-13): how far a number sits from the average of its category,
  e.g. a house's size compared with the average size in its neighbourhood.

All three are off by default. ``auto_train`` tries each one with the feature check
(F-10) and keeps it only if it improves the cross-validated score.
"""
from __future__ import annotations

from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .limits import wide_limits

SCORE_ROWS = 20_000  # rows sampled to score candidate features
OPS = ("add", "sub", "mul", "div")


def _rank_corr(values: np.ndarray, targets: np.ndarray) -> float:
    """Largest |Spearman correlation| between values and any target column, on rows
    where the value is known. targets: (n, k), one column per class for multi-class."""
    ok = np.isfinite(values)
    if ok.sum() < 10:
        return 0.0
    v = pd.Series(values[ok]).rank().to_numpy()
    if v.std() == 0:
        return 0.0
    best = 0.0
    for j in range(targets.shape[1]):
        t = targets[ok, j]
        if t.std() == 0:
            continue
        t = pd.Series(t).rank().to_numpy()
        best = max(best, abs(float(np.corrcoef(v, t)[0, 1])))
    return best if np.isfinite(best) else 0.0


def _target_matrix(y, task: Optional[str]) -> np.ndarray:
    y = np.asarray(y)
    if task == "multiclass":
        codes = y.ravel()
        return np.column_stack([(codes == c).astype(float) for c in np.unique(codes)])
    return y.reshape(len(y), -1).astype(float)


def _apply(op: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if op == "add":
            out = a + b
        elif op == "sub":
            out = a - b
        elif op == "mul":
            out = a * b
        else:
            out = np.where(b != 0, a / b, np.nan)
    return np.where(np.isfinite(out), out, np.nan)


def _numeric(X) -> pd.DataFrame:
    return pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").astype("float64")


def _sample(n: int, seed: int = 0) -> np.ndarray:
    if n <= SCORE_ROWS:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, SCORE_ROWS, replace=False))


class _Finish:
    """Fill gaps with the training median and, for linear models, standardise. Done
    inside each generator so an empty result (no feature passed) needs no imputer."""

    def _fit_finish(self, out: np.ndarray) -> np.ndarray:
        out = np.asarray(out, dtype="float64")
        if out.shape[1] == 0:
            self.median_ = self.mean_ = self.std_ = np.zeros(0)
            return out
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(np.isfinite(out), out, np.nan), axis=0)
        self.median_ = np.where(np.isfinite(med), med, 0.0)
        filled = self._fill(out)
        self.limits_ = wide_limits(filled) if getattr(self, "limit", False) and self.scale else None
        if self.limits_ is not None:
            filled = np.clip(filled, *self.limits_)
        self.mean_ = filled.mean(axis=0)
        sd = filled.std(axis=0)
        self.std_ = np.where(sd > 0, sd, 1.0)
        return self._scale(filled)

    def _fill(self, out: np.ndarray) -> np.ndarray:
        out = np.asarray(out, dtype="float64").copy()
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = np.take(self.median_, np.nonzero(bad)[1])
        return out

    def _scale(self, out: np.ndarray) -> np.ndarray:
        return (out - self.mean_) / self.std_ if getattr(self, "scale", False) else out

    def _finish(self, out: np.ndarray) -> np.ndarray:
        out = np.asarray(out, dtype="float64")
        if out.shape[1] == 0:
            return out
        out = self._fill(out)
        limits = getattr(self, "limits_", None)  # SPEC D-3b; absent in models saved before it
        return self._scale(out if limits is None else np.clip(out, *limits))


class ArithmeticFeatures(_Finish, BaseEstimator, TransformerMixin):
    """F-11: pairwise arithmetic of the numeric columns most related to the target."""

    def __init__(self, task: Optional[str] = None, max_columns: int = 10, max_features: int = 20,
                 scale: bool = False, limit: bool = False):
        self.task = task
        self.max_columns = max_columns
        self.max_features = max_features
        self.scale = scale  # linear models: signed log of the long tails, then standardise
        self.limit = limit  # keep extreme values within wide limits (SPEC D-3b)

    def fit(self, X, y=None):
        df = _numeric(X)
        self.columns_ = list(df.columns)
        self.features_: list[tuple[str, int, int]] = []
        if y is None or df.shape[1] < 2:
            self._fit_finish(np.zeros((len(df), 0)))
            return self
        rows = _sample(len(df))
        T = _target_matrix(y, self.task)[rows]
        V = df.to_numpy()[rows]
        varied = [j for j in range(V.shape[1]) if pd.Series(V[:, j]).nunique() > 2]
        parent = {j: _rank_corr(V[:, j], T) for j in varied}
        top = sorted(varied, key=lambda j: -parent[j])[: self.max_columns]
        scored = []
        for i, j in combinations(sorted(top), 2):
            for op in OPS:
                for a, b in ((i, j), (j, i)) if op in ("sub", "div") else ((i, j),):
                    s = _rank_corr(_apply(op, V[:, a], V[:, b]), T)
                    if s > max(parent[a], parent[b]):
                        scored.append((s - max(parent[a], parent[b]), op, a, b))
        scored.sort(key=lambda t: -t[0])
        self.features_ = [(op, a, b) for _, op, a, b in scored[: self.max_features]]
        self._fit_finish(self._raw(df.to_numpy()))
        return self

    def _raw(self, V: np.ndarray) -> np.ndarray:
        if not self.features_:
            return np.zeros((len(V), 0))
        out = np.column_stack([_apply(op, V[:, a], V[:, b]) for op, a, b in self.features_])
        if self.scale:
            out = np.sign(out) * np.log1p(np.abs(out))
        return out

    def transform(self, X):
        return self._finish(self._raw(_numeric(X).to_numpy()))

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else [str(c) for c in self.columns_]
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
        return np.array([f"{names[a]}{sym[op]}{names[b]}" for op, a, b in self.features_], dtype=object)


def _as_strings(X) -> pd.DataFrame:
    df = pd.DataFrame(X).reset_index(drop=True)
    return df.astype(object).where(df.notna(), "__missing__").astype(str)


class TargetEncodedCategories(_Finish, BaseEstimator, TransformerMixin):
    """F-12: out-of-fold target encoding of each category column and of the pairs among
    the ``max_pair_columns`` columns with the most levels (2 to 1,000 levels each)."""

    def __init__(self, task: Optional[str] = None, max_pair_columns: int = 5, random_state: int = 0,
                 scale: bool = False):
        self.task = task
        self.max_pair_columns = max_pair_columns
        self.random_state = random_state
        self.scale = scale

    def _frame(self, X) -> pd.DataFrame:
        df = _as_strings(X)
        df.columns = list(range(df.shape[1]))
        cols = {str(c): df[c] for c in df.columns}
        for a, b in self.pairs_:
            cols[f"{a}&{b}"] = df[a] + "\x1f" + df[b]
        return pd.DataFrame(cols)

    def _encoder(self):
        import sklearn
        from sklearn.model_selection import KFold, StratifiedKFold
        from sklearn.preprocessing import TargetEncoder

        kind = {"regression": "continuous", "binary": "binary", "multiclass": "multiclass"}.get(
            self.task, "auto")
        major, minor = (int(p) for p in sklearn.__version__.split(".")[:2])
        if (major, minor) >= (1, 9):  # shuffle/random_state moved into the cv splitter
            split = StratifiedKFold if kind in ("binary", "multiclass") else KFold
            return TargetEncoder(target_type=kind,
                                 cv=split(5, shuffle=True, random_state=self.random_state))
        return TargetEncoder(target_type=kind, cv=5, shuffle=True, random_state=self.random_state)

    def _choose_pairs(self, X) -> None:
        df = _as_strings(X)
        levels = df.nunique()
        ok = [j for j in range(df.shape[1]) if 2 <= levels.iloc[j] <= 1000]
        top = sorted(ok, key=lambda j: -levels.iloc[j])[: self.max_pair_columns]
        self.pairs_ = list(combinations(sorted(top), 2))

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None, **_):
        self._choose_pairs(X)
        self.n_inputs_ = pd.DataFrame(X).shape[1]
        if y is None:
            self.te_ = None
            return self._fit_finish(np.zeros((len(pd.DataFrame(X)), 0)))
        frame = self._frame(X)
        self.te_ = self._encoder()
        return self._fit_finish(self.te_.fit_transform(frame, np.asarray(y).ravel()))  # cross-fitted

    def transform(self, X):
        if self.te_ is None:
            return np.zeros((len(pd.DataFrame(X)), 0))
        return self._finish(self.te_.transform(self._frame(X)))

    def get_feature_names_out(self, input_features=None):
        if self.te_ is None:
            return np.array([], dtype=object)
        names = list(input_features) if input_features is not None else [
            str(i) for i in range(self.n_inputs_)]

        def label(key: str) -> str:
            parts = key.split("&")
            return "&".join(names[int(p)] for p in parts)

        out = []
        per = len(self.te_.get_feature_names_out()) // max(len(self.te_.feature_names_in_), 1)
        for key in self.te_.feature_names_in_:
            base = f"te_{label(str(key))}"
            out += [base] if per == 1 else [f"{base}_{k}" for k in range(per)]
        return np.array(out, dtype=object)


class GroupDeviation(_Finish, BaseEstimator, TransformerMixin):
    """F-13: value minus the mean of its category, for the numeric columns most related to
    the target and the category columns with 2 to 100 levels. Unseen categories use the
    overall mean. Input: numeric columns first, then ``n_categorical`` category columns."""

    def __init__(self, task: Optional[str] = None, n_categorical: int = 0, max_numeric: int = 5,
                 max_categorical: int = 3, scale: bool = False, limit: bool = False):
        self.scale = scale
        self.limit = limit
        self.task = task
        self.n_categorical = n_categorical
        self.max_numeric = max_numeric
        self.max_categorical = max_categorical

    def _split(self, X):
        df = pd.DataFrame(X).reset_index(drop=True)
        k = df.shape[1] - self.n_categorical
        return _numeric(df.iloc[:, :k]), _as_strings(df.iloc[:, k:])

    def fit(self, X, y=None):
        nums, cats = self._split(X)
        self.names_in_ = [str(c) for c in pd.DataFrame(X).columns]
        self.pairs_: list[tuple[int, int]] = []
        self.means_: dict[tuple[int, int], dict[str, float]] = {}
        self.overall_: dict[int, float] = {}
        if y is None or nums.shape[1] == 0 or cats.shape[1] == 0:
            self._fit_finish(np.zeros((len(nums), 0)))
            return self
        rows = _sample(len(nums))
        T = _target_matrix(y, self.task)[rows]
        V = nums.to_numpy()
        score = {j: _rank_corr(V[rows, j], T) for j in range(V.shape[1])}
        top_nums = sorted(score, key=lambda j: -score[j])[: self.max_numeric]
        levels = cats.nunique()
        ok = [j for j in range(cats.shape[1]) if 2 <= levels.iloc[j] <= 100]
        top_cats = sorted(ok, key=lambda j: levels.iloc[j])[: self.max_categorical]
        for c in top_cats:
            for n in top_nums:
                means = nums.iloc[:, n].groupby(cats.iloc[:, c]).mean()
                self.means_[(n, c)] = means.dropna().to_dict()
                self.overall_[n] = float(nums.iloc[:, n].mean())
                self.pairs_.append((n, c))
        self._fit_finish(self._raw(nums, cats))
        return self

    def transform(self, X):
        return self._finish(self._raw(*self._split(X)))

    def _raw(self, nums: pd.DataFrame, cats: pd.DataFrame) -> np.ndarray:
        if not self.pairs_:
            return np.zeros((len(nums), 0))
        cols = []
        for n, c in self.pairs_:
            mean = cats.iloc[:, c].map(self.means_[(n, c)]).astype("float64")
            mean = mean.fillna(self.overall_[n])
            cols.append((nums.iloc[:, n] - mean).to_numpy())
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else self.names_in_
        k = len(names) - self.n_categorical
        return np.array([f"{names[n]}-mean_by_{names[k + c]}" for n, c in self.pairs_], dtype=object)
