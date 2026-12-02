"""Automatic feature engineering (SPEC F-1 .. F-5).

Runs inside every model, before column typing and preprocessing, so training,
prediction, ensembles and serving all see the same features.

    Cabin  "B/0/P"   -> Cabin__0 = "B", Cabin__1 = 0, Cabin__2 = "P"
    Name   "Ann Lee" -> Name__0 = "Ann", Name__1 = "Lee"
    PassengerId "0013_01" (an id column) -> PassengerId__group_size, PassengerId__member
"""
from __future__ import annotations

import re
import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd

DELIMITERS = ("/", "|", ":", ";", "_", "-", " ")
SAMPLE = 5000
CONSISTENCY = 0.95  # share of values that must have the same number of parts
MAX_PARTS = 6
MIN_DISTINCT = 10  # small closed vocabularies stay ordinary categories


def _strings(s: pd.Series) -> pd.Series:
    vals = s.dropna()
    if len(vals) > SAMPLE:
        vals = vals.sample(SAMPLE, random_state=0)
    return vals.astype(str)


def _looks_like_date(vals: pd.Series) -> bool:
    if not (vals.str.contains(r"\d").mean() > 0.95):
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(vals.head(500), errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.95


def find_split(s: pd.Series) -> Optional[tuple[str, int]]:
    """(delimiter, number of splits) if the column is a combined value, else None."""
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return None
    vals = _strings(s)
    if len(vals) < 20 or vals.nunique() < MIN_DISTINCT or _looks_like_date(vals):
        return None
    for delim in DELIMITERS:
        counts = vals.str.count(re.escape(delim))
        mode = int(counts.mode().iloc[0])
        if mode < 1 or mode >= MAX_PARTS or (counts == mode).mean() < CONSISTENCY:
            continue
        if delim == " " and mode > 2:  # longer phrases are free text, not combined values
            continue
        parts = vals[counts == mode].str.split(delim, n=mode, expand=True)
        if (parts.apply(lambda c: c.str.strip().str.len() > 0).mean() < CONSISTENCY).any():
            continue
        return delim, mode
    return None


def _numeric_share(s: pd.Series) -> float:
    s = s.dropna()
    if s.empty:
        return 0.0
    return float(pd.to_numeric(s, errors="coerce").notna().mean())


class FeatureBuilder:
    """Learns which columns to split and which id-derived features to add."""

    def __init__(self, id_columns: Optional[list[str]] = None, split_columns: bool = True,
                 id_features: bool = True) -> None:
        self.id_columns = list(id_columns or [])
        self.split_columns = split_columns
        self.id_features = id_features

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.splits_: dict[str, dict[str, Any]] = {}
        self.id_groups_: dict[str, dict[str, Any]] = {}
        if self.split_columns:
            for col in df.columns:
                if col in self.id_columns:
                    continue
                found = find_split(df[col])
                if not found:
                    continue
                delim, n = found
                parts = df[col].astype("string").str.split(delim, n=n, expand=True)
                numeric = [_numeric_share(parts[i]) >= CONSISTENCY for i in range(n + 1)]
                # keep the whole value too when it repeats enough to be a useful category
                keep_original = df[col].nunique(dropna=True) <= 0.5 * df[col].notna().sum()
                self.splits_[col] = {"delimiter": delim, "splits": n, "numeric": numeric,
                                     "keep_original": bool(keep_original)}
        if self.id_features:
            for col in self.id_columns:
                if col not in df.columns:
                    continue
                vals = _strings(df[col])
                for delim in ("_", "-", "/", ".", ":"):
                    counts = vals.str.count(re.escape(delim))
                    if len(counts) and (counts == 1).mean() >= CONSISTENCY:
                        groups = vals.str.split(delim, n=1).str[0]
                        if groups.nunique() < len(vals):  # some ids really share a group
                            members = vals.str.split(delim, n=1).str[1]
                            self.id_groups_[col] = {"delimiter": delim,
                                                    "member_numeric": _numeric_share(members) >= CONSISTENCY}
                        break
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.drop(columns=[c for c in self.id_columns if c in df.columns])
        for col, rule in self.splits_.items():
            if col not in df.columns:
                continue
            parts = df[col].astype("string").str.split(rule["delimiter"], n=rule["splits"], expand=True)
            for i, numeric in enumerate(rule["numeric"]):
                part = parts[i] if i in parts.columns else pd.Series(pd.NA, index=df.index, dtype="string")
                part = part.str.strip()
                out[f"{col}__{i}"] = (pd.to_numeric(part, errors="coerce") if numeric
                                      else part.astype(object).where(part.notna(), np.nan))
            if not rule["keep_original"]:
                out = out.drop(columns=[col])
        for col, rule in self.id_groups_.items():
            if col not in df.columns:
                out[f"{col}__group_size"] = np.nan
                out[f"{col}__member"] = np.nan
                continue
            ids = df[col].astype("string")
            group = ids.str.split(rule["delimiter"], n=1).str[0]
            # rows sharing a group within the data being scored (SPEC F-3)
            out[f"{col}__group_size"] = group.map(group.value_counts()).astype("float64")
            member = ids.str.split(rule["delimiter"], n=1).str[1]
            out[f"{col}__member"] = (pd.to_numeric(member, errors="coerce") if rule["member_numeric"]
                                     else member.astype(object))
        return out

    def source(self, feature: str) -> str:
        """The input column an engineered feature came from (SPEC X-3)."""
        for col, rule in self.splits_.items():
            if feature == col or any(feature == f"{col}__{i}" for i in range(rule["splits"] + 1)):
                return col
        for col in self.id_groups_:
            if feature in (f"{col}__group_size", f"{col}__member"):
                return col
        return feature

    def describe(self) -> dict[str, Any]:
        return {
            "split_columns": {c: {"delimiter": r["delimiter"], "parts": r["splits"] + 1,
                                  "kept_original": r["keep_original"]}
                              for c, r in self.splits_.items()},
            "id_group_features": {c: [f"{c}__group_size", f"{c}__member"] for c in self.id_groups_},
        }
