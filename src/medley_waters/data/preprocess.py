"""Automatic, type-aware preprocessing (SPEC D-3).

The pipeline is fitted on training data only and saved inside the model, so
serving accepts the same raw data the model was trained on (SPEC D-5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .limits import LimitExtremes

TEXT_MAX_FEATURES = 20_000
TEXT_SVD_COMPONENTS = 128


# Module-level functions so fitted pipelines pickle cleanly.
def _as_float(X):
    return pd.DataFrame(X).astype("float64")


def _as_str(X):
    df = pd.DataFrame(X)
    return df.astype(object).where(df.notna(), "__missing__").astype(str)


def _text_1d(X):
    s = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X).ravel())
    return s.fillna("").astype(str).to_numpy()


def _datetime_parts(X):
    df = pd.DataFrame(X)
    out = {}
    for c in df.columns:
        d = pd.to_datetime(df[c], errors="coerce", format="mixed", utc=True).dt.tz_localize(None)
        out[f"{c}__year"] = d.dt.year
        out[f"{c}__month"] = d.dt.month
        out[f"{c}__day"] = d.dt.day
        out[f"{c}__dow"] = d.dt.dayofweek
        out[f"{c}__hour"] = d.dt.hour
        out[f"{c}__epoch"] = (d - pd.Timestamp("1970-01-01")).dt.total_seconds()
    return pd.DataFrame(out).astype("float64")


class SafeSVD(BaseEstimator, TransformerMixin):
    """TruncatedSVD that shrinks n_components to what the data allows."""

    def __init__(self, n_components: int = TEXT_SVD_COMPONENTS, random_state: int = 0):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        k = max(1, min(self.n_components, X.shape[1] - 1, X.shape[0] - 1))
        self.svd_ = TruncatedSVD(n_components=k, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return self.svd_.transform(X)


class SkewLog(BaseEstimator, TransformerMixin):
    """log(1 + x) for right-skewed, non-negative numeric columns (SPEC D-3a).

    Fitted on training data: a column is transformed when it has no negative values,
    more than ``min_distinct`` distinct values and skewness above ``threshold``.
    Linear, kernel and neural models get it; tree models do not need it.
    """

    def __init__(self, threshold: float = 0.75, min_distinct: int = 10):
        self.threshold = threshold
        self.min_distinct = min_distinct

    def fit(self, X, y=None):
        df = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce")
        self.n_features_in_ = df.shape[1]
        self.feature_names_in_ = np.asarray([str(c) for c in df.columns], dtype=object)
        self.log_ = np.zeros(df.shape[1], dtype=bool)
        for j, c in enumerate(df.columns):
            v = df[c].dropna()
            if len(v) < 3 or v.min() < 0 or v.nunique() <= self.min_distinct:
                continue
            self.log_[j] = bool(v.skew() > self.threshold)
        return self

    def transform(self, X):
        df = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").astype("float64")
        for j in np.flatnonzero(self.log_):
            c = df.columns[j]
            df[c] = np.log1p(df[c].clip(lower=0))
        return df

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.asarray([str(c) for c in input_features], dtype=object)

    @property
    def logged(self) -> list[str]:
        return [str(c) for c, on in zip(self.feature_names_in_, self.log_) if on]


def build_preprocessor(
    schema: dict[str, str], *, needs_scaling: bool, accepts_sparse: bool, skew_fix: bool = False,
    text_features: str = "tfidf", embedding_model: str | None = None,
    native_categorical: bool = False, task: str | None = None, arithmetic: bool = False,
    target_encoding: bool = False, group_stats: bool = False, limit_extremes: bool = False,
) -> ColumnTransformer:
    """text_features: "tfidf" (D-3), "embeddings" or "both" (SPEC N-1).
    native_categorical: categories stay strings for a model that encodes them itself
    (CatBoost, SPEC B-3); missing values become the category "__missing__".
    arithmetic / target_encoding / group_stats: the target-aware features of SPEC F-11..F-13
    (they need the labels at fit time; task is the label kind).
    limit_extremes: for models that need scaling, number columns stay within a wide range
    around the training data (SPEC D-3b)."""
    by_type: dict[str, list[str]] = {}
    for col, t in schema.items():
        by_type.setdefault(t, []).append(col)

    parts = []
    num = [SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)]
    if needs_scaling:
        if skew_fix:
            num.insert(0, SkewLog())
        if limit_extremes:
            num.append(LimitExtremes())
        num.append(StandardScaler())
    if by_type.get("numeric"):
        parts.append(("numeric", make_pipeline(*num), by_type["numeric"]))
    if by_type.get("boolean"):
        parts.append(("boolean", make_pipeline(
            FunctionTransformer(_as_float, feature_names_out="one-to-one"),
            SimpleImputer(strategy="most_frequent", keep_empty_features=True)), by_type["boolean"]))
    if by_type.get("datetime"):
        dt = [FunctionTransformer(_datetime_parts),
              SimpleImputer(strategy="median", keep_empty_features=True)]
        if needs_scaling:
            dt.append(StandardScaler())
        parts.append(("datetime", make_pipeline(*dt), by_type["datetime"]))
    if by_type.get("categorical") and native_categorical:
        parts.append(("categorical", FunctionTransformer(_as_str, feature_names_out="one-to-one"),
                      by_type["categorical"]))
    elif by_type.get("categorical"):
        if needs_scaling:
            enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                                max_categories=100, sparse_output=accepts_sparse)
        else:
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                 encoded_missing_value=-1)
        parts.append(("categorical", make_pipeline(
            FunctionTransformer(_as_str, feature_names_out="one-to-one"), enc), by_type["categorical"]))
    for col in by_type.get("text", []):
        if text_features in ("tfidf", "both"):
            steps = [FunctionTransformer(_text_1d),
                     TfidfVectorizer(max_features=TEXT_MAX_FEATURES, ngram_range=(1, 2),
                                     sublinear_tf=True, strip_accents="unicode")]
            if not accepts_sparse:
                steps.append(SafeSVD())
            parts.append((f"text_{col}", Pipeline([(f"s{i}", s) for i, s in enumerate(steps)]), [col]))
        if text_features in ("embeddings", "both"):
            from ..text.embed import SentenceEmbedder, default_model

            steps = [SentenceEmbedder(embedding_model or default_model())]
            if needs_scaling:
                steps.append(StandardScaler())
            parts.append((f"embed_{col}", Pipeline([(f"s{i}", s) for i, s in enumerate(steps)]),
                          [col]))

    from .interactions import ArithmeticFeatures, GroupDeviation, TargetEncodedCategories

    nums, cats = by_type.get("numeric", []), by_type.get("categorical", [])
    if arithmetic and len(nums) >= 2:  # SPEC F-11
        parts.append(("arithmetic", ArithmeticFeatures(task=task, scale=needs_scaling,
                                                       limit=limit_extremes), nums))
    if target_encoding and cats and task in ("regression", "binary", "multiclass"):  # F-12
        parts.append(("target_encoding", TargetEncodedCategories(task=task, scale=needs_scaling), cats))
    if group_stats and nums and cats:  # F-13
        parts.append(("group_stats", GroupDeviation(task=task, n_categorical=len(cats),
                                                    scale=needs_scaling, limit=limit_extremes),
                      nums + cats))

    return ColumnTransformer(
        parts, remainder="drop", sparse_threshold=0.3 if accepts_sparse else 0.0,
        verbose_feature_names_out=False,
    )
