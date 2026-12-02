"""Turn any supported input into a DataFrame and infer column types (SPEC D-1, D-2)."""
from __future__ import annotations

import re
import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

COLUMN_TYPES = ("numeric", "boolean", "categorical", "text", "datetime")
TEXT_COLUMN = "text"


def to_frame(X: Any, feature_names: Optional[list[str]] = None) -> pd.DataFrame | sp.spmatrix:
    """Normalise in-memory input. Sparse matrices pass through untouched."""
    if sp.issparse(X):
        return X.tocsr()
    if isinstance(X, pd.Series):
        X = X.to_frame(name=X.name if X.name is not None else TEXT_COLUMN)
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        df.columns = [str(c) for c in df.columns]
        if feature_names is not None:
            missing = [c for c in feature_names if c not in df.columns]
            if missing:
                raise ValueError(f"Missing features: {missing}")
            df = df[feature_names]
        return df
    if isinstance(X, (list, tuple)):
        if len(X) and isinstance(X[0], dict):
            return to_frame(pd.DataFrame.from_records(X), feature_names)
        if len(X) and isinstance(X[0], str):
            name = feature_names[0] if feature_names and len(feature_names) == 1 else TEXT_COLUMN
            return pd.DataFrame({name: list(X)})
        X = np.asarray(X, dtype=object if _ragged_or_mixed(X) else None)
    if isinstance(X, np.ndarray):
        if X.ndim == 1:
            X = X.reshape(-1, 1) if X.dtype.kind not in "OUS" else X
            if X.ndim == 1:
                name = feature_names[0] if feature_names and len(feature_names) == 1 else TEXT_COLUMN
                return pd.DataFrame({name: X})
        cols = feature_names or [f"x{i}" for i in range(X.shape[1])]
        if len(cols) != X.shape[1]:
            raise ValueError(f"Expected {len(cols)} features, got {X.shape[1]}")
        df = pd.DataFrame(X, columns=cols)
        if X.dtype == object:
            df = df.infer_objects()
            for c in df.columns:  # numbers that arrived as strings/objects
                if df[c].dtype == object:
                    conv = pd.to_numeric(df[c], errors="coerce")
                    if conv.notna().sum() == df[c].notna().sum():
                        df[c] = conv
        return df
    raise TypeError(f"Unsupported input type {type(X).__name__}")


def _ragged_or_mixed(rows) -> bool:
    try:
        return any(isinstance(v, str) for r in rows[:50] for v in (r if hasattr(r, "__iter__") else [r]))
    except TypeError:
        return False


def infer_column_type(s: pd.Series, sample: int = 2000) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    vals = s.dropna()
    if len(vals) > sample:
        vals = vals.sample(sample, random_state=0)
    if vals.empty:
        return "categorical"
    strs = vals.astype(str)
    if isinstance(s.dtype, pd.CategoricalDtype):
        return "categorical"
    # datetime: >=95% parse, and they look like dates (contain a digit and a separator)
    looks_datey = strs.str.contains(r"\d").mean() > 0.95 and strs.str.contains(r"[-/:T]").mean() > 0.95
    if looks_datey:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(strs, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.95:
            return "datetime"
    words = strs.str.split().str.len().mean()
    nunique = strs.nunique()
    has_space = strs.str.contains(r"\s").mean() > 0.5
    if words >= 4 or (has_space and nunique >= 20 and nunique / len(strs) >= 0.5):
        return "text"
    return "categorical"


def infer_schema(df: pd.DataFrame, overrides: Optional[dict[str, str]] = None) -> dict[str, str]:
    overrides = overrides or {}
    bad = {k: v for k, v in overrides.items() if v not in COLUMN_TYPES}
    if bad:
        raise ValueError(f"Unknown column types {bad}; valid: {COLUMN_TYPES}")
    return {c: overrides.get(c) or infer_column_type(df[c]) for c in df.columns}


_ID_NAME = re.compile(r"(^id$|^id[_\W]|[_\W]id$|[a-z]Id$|ID$|^uuid$|^guid$|^key$|^index$)")


def detect_id_columns(df: pd.DataFrame, min_unique_ratio: float = 0.95) -> list[str]:
    """Row identifiers (SPEC D-8): named like an id and (nearly) unique per row.

    They carry no signal, so they are not used as features, but predictions keep
    them so the output can be joined back or submitted as is.
    """
    if not isinstance(df, pd.DataFrame) or len(df) < 2:
        return []
    ids = []
    for col in df.columns:
        name = str(col)
        if not (_ID_NAME.search(name) or _ID_NAME.search(name.lower())):
            continue
        s = df[col]
        if pd.api.types.is_float_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        if s.nunique(dropna=True) >= min_unique_ratio * len(s):
            ids.append(name)
    return ids
