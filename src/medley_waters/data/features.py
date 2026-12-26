"""Automatic feature engineering (SPEC F-1 .. F-5).

Runs inside every model, before column typing and preprocessing, so training,
prediction, ensembles and serving all see the same features.

    Cabin  "B/0/P"   -> Cabin__0 = "B", Cabin__1 = 0, Cabin__2 = "P"
    Name   "Ann Lee" -> Name__0 = "Ann", Name__1 = "Lee"
    PassengerId "0013_01" (an id column) -> PassengerId__group_size, PassengerId__member
    KitchenQual "Gd" (all values on one rating scale) -> KitchenQual__ord = 4, category kept
    YearBuilt, YrSold (two year columns)  -> YearBuilt__years_to_YrSold
    BsmtSF, 1stFlrSF, 2ndFlrSF (one name suffix, opt-in) -> sum_SF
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
MAX_SUM_MEMBERS = 20

# Which engineered feature groups are on by default (SPEC F-9). Sums are candidates:
# auto_train keeps them only when cross-validation says they help.
DEFAULT_GROUPS = {"split": True, "id_groups": True, "ordinal": True, "years": True,
                  "sums": False, "skew": True, "limits": True,
                  # target-aware, built in preprocessing (SPEC F-11..F-13); off by default,
                  # candidates for the feature check (F-10)
                  "arithmetic": False, "target_encoding": False, "group_stats": False}


TARGET_AWARE_GROUPS = ("arithmetic", "target_encoding", "group_stats")


def group_applies(value: Any, needs_scaling: bool) -> bool:
    """SPEC F-14: True, False, "trees" (models without scaling) or "scaled" (linear,
    kernel and neural models)."""
    if value in ("trees", "scaled"):
        return (value == "scaled") == bool(needs_scaling)
    return bool(value)


def feature_options(options: Any) -> dict[str, Any]:
    """Normalise ``feature_engineering``: True (defaults), False (all off) or a dict of
    overrides such as {"sums": True, "ordinal_skip": ["Grade"]}."""
    if options is False:
        out = {k: False for k in DEFAULT_GROUPS}
    else:
        out = dict(DEFAULT_GROUPS)
        if isinstance(options, dict):
            unknown = set(options) - set(DEFAULT_GROUPS) - {"ordinal_skip", "formulas"}
            if unknown:
                raise ValueError(f"Unknown feature_engineering keys {sorted(unknown)}; "
                                 f"options: {sorted(DEFAULT_GROUPS) + ['formulas', 'ordinal_skip']}")
            for k, v in options.items():
                if k not in DEFAULT_GROUPS:
                    continue
                if k in TARGET_AWARE_GROUPS and v in ("trees", "scaled"):
                    out[k] = v  # SPEC F-14: only for that kind of model
                else:
                    out[k] = bool(v)
    out["ordinal_skip"] = list((options or {}).get("ordinal_skip") or []) \
        if isinstance(options, dict) else []
    out["formulas"] = dict((options or {}).get("formulas") or {}) if isinstance(options, dict) else {}  # SPEC F-15
    return out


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


# ---- ordered rating scales (SPEC F-6) ------------------------------------------------
# Each scale lists its levels from lowest to highest; a level may have synonyms. A column
# is ordered only when every one of its values belongs to one scale.
ORDINAL_SCALES: list[tuple[str, list[tuple[str, ...]]]] = [
    ("quality code", [("po",), ("fa",), ("ta",), ("gd",), ("ex",)]),
    ("rating", [("very poor",), ("poor", "bad"), ("fair",), ("average", "typical", "ok", "okay"),
                ("good",), ("very good",), ("excellent",)]),
    ("level", [("very low",), ("low",), ("medium", "med", "moderate", "mid"), ("high",),
               ("very high",)]),
    ("frequency", [("never",), ("rarely", "seldom"), ("sometimes", "occasionally"),
                   ("often", "frequently"), ("always",)]),
    ("agreement", [("strongly disagree",), ("disagree",), ("neutral", "neither"), ("agree",),
                   ("strongly agree",)]),
    ("size", [("xxs",), ("xs", "extra small"), ("s", "small"), ("m", "medium"),
              ("l", "large"), ("xl", "extra large"), ("xxl",), ("xxxl",)]),
    ("tier", [("bronze",), ("silver",), ("gold",), ("platinum",), ("diamond",)]),
]
MIN_ORDINAL_LEVELS = 3  # a two-value column gains nothing from an order


def _norm_level(v: Any) -> str:
    return re.sub(r"[\s_\-]+", " ", str(v).strip().lower())


def find_scale(s: pd.Series) -> Optional[tuple[str, dict[str, int]]]:
    """(scale name, value -> rank) if every value of the column is on one known scale."""
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return None
    vals = s.dropna()
    if vals.empty:
        return None
    levels = {_norm_level(v) for v in vals.unique()}
    if len(levels) < MIN_ORDINAL_LEVELS:
        return None
    for name, scale in ORDINAL_SCALES:
        rank = {syn: i + 1 for i, level in enumerate(scale) for syn in level}
        if levels <= rank.keys():
            return name, rank
    return None


# ---- years (SPEC F-7) ------------------------------------------------------------
_YEAR_NAME = re.compile(r"(year|yr)", re.IGNORECASE)
YEAR_RANGE = (1800, 2100)


def is_year_column(name: str, s: pd.Series) -> bool:
    if not _YEAR_NAME.search(str(name)) or pd.api.types.is_bool_dtype(s) \
            or not pd.api.types.is_numeric_dtype(s):
        return False
    v = s.dropna().astype("float64")
    if v.nunique() < 2:
        return False
    ok = (np.mod(v, 1) == 0) & (v >= YEAR_RANGE[0]) & (v <= YEAR_RANGE[1])
    return bool(ok.mean() >= CONSISTENCY)


# ---- name-based sums (SPEC F-8) ---------------------------------------------------
_TOTAL_TOKENS = {"total", "tot", "sum", "all", "overall"}


def name_tokens(name: str) -> list[str]:
    """Split a column name into words: "BsmtFinSF1" -> ["Bsmt", "Fin", "SF", "1"]."""
    return re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|\b|_|$)|[A-Z]?[a-z]+|[A-Z]+|\d+", str(name))


def name_suffix(name: str) -> Optional[str]:
    words = [w for w in name_tokens(name) if not w.isdigit()]
    if len(words) < 2 or len(words[-1]) < 2:
        return None
    return words[-1]


def _numeric_share(s: pd.Series) -> float:
    s = s.dropna()
    if s.empty:
        return 0.0
    return float(pd.to_numeric(s, errors="coerce").notna().mean())


class FeatureBuilder:
    """Learns which columns to split and which id-derived features to add."""

    def __init__(self, id_columns: Optional[list[str]] = None, split_columns: bool = True,
                 id_features: bool = True, ordinal: bool = True, years: bool = True,
                 sums: bool = False, ordinal_skip: Optional[list[str]] = None,
                 formulas: Optional[dict[str, str]] = None) -> None:
        self.id_columns = list(id_columns or [])
        self.split_columns = split_columns
        self.id_features = id_features
        self.ordinal = ordinal
        self.years = years
        self.sums = sums
        self.ordinal_skip = list(ordinal_skip or [])
        self.formulas = dict(formulas or {})

    @classmethod
    def from_options(cls, id_columns, options: Any) -> "FeatureBuilder":
        """Build from the ``feature_engineering`` option: True/False or a dict (SPEC F-9)."""
        o = feature_options(options)
        return cls(id_columns, split_columns=o["split"], id_features=o["id_groups"],
                   ordinal=o["ordinal"], years=o["years"], sums=o["sums"],
                   ordinal_skip=o["ordinal_skip"], formulas=o["formulas"])

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.splits_: dict[str, dict[str, Any]] = {}
        self.id_groups_: dict[str, dict[str, Any]] = {}
        self.ordinals_: dict[str, dict[str, Any]] = {}
        self.years_: dict[str, str] = {}  # feature -> year column
        self.year_ref_: Optional[str] = None
        self.sums_: dict[str, list[str]] = {}  # feature -> member columns
        from .formulas import learn_formulas

        self.formulas_ = learn_formulas(self.formulas, df) if self.formulas else {}
        candidates = [c for c in df.columns if c not in self.id_columns]
        if self.ordinal:
            for col in candidates:
                if col in self.ordinal_skip:
                    continue
                found = find_scale(df[col])
                if found:
                    self.ordinals_[col] = {"scale": found[0], "rank": found[1]}
        if self.years:
            year_cols = [c for c in candidates if is_year_column(c, df[c])]
            if len(year_cols) >= 2:
                medians = {c: float(df[c].median()) for c in year_cols}
                ref = max(year_cols, key=lambda c: medians[c])
                for col in year_cols:
                    if col == ref:
                        continue
                    both = df[[col, ref]].dropna()
                    if len(both) and (both[ref] >= both[col]).mean() >= CONSISTENCY:
                        self.years_[f"{col}__years_to_{ref}"] = col
                if self.years_:
                    self.year_ref_ = ref
        if self.sums:
            year_cols = {c for c in candidates if is_year_column(c, df[c])}
            groups: dict[str, list[str]] = {}
            spelling: dict[str, str] = {}
            for col in candidates:
                s = df[col]
                if col in year_cols or pd.api.types.is_bool_dtype(s) \
                        or not pd.api.types.is_numeric_dtype(s):
                    continue
                suffix = name_suffix(col)
                if not suffix or s.min(skipna=True) < 0:
                    continue
                if {w.lower() for w in name_tokens(col)} & _TOTAL_TOKENS:
                    continue  # a column that is already a total would be counted twice
                groups.setdefault(suffix.lower(), []).append(col)
                spelling.setdefault(suffix.lower(), suffix)
            for key, cols in groups.items():
                name = f"sum_{spelling[key]}"
                if 2 <= len(cols) <= MAX_SUM_MEMBERS and name not in df.columns:
                    self.sums_[name] = cols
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
        for col, rule in getattr(self, "ordinals_", {}).items():
            if col in df.columns:
                out[f"{col}__ord"] = df[col].map(
                    lambda v: np.nan if pd.isna(v) else rule["rank"].get(_norm_level(v), np.nan)
                ).astype("float64")
        for feat, col in getattr(self, "years_", {}).items():
            ref = self.year_ref_
            if col in df.columns and ref in df.columns:
                out[feat] = (pd.to_numeric(df[ref], errors="coerce")
                             - pd.to_numeric(df[col], errors="coerce")).astype("float64")
            else:
                out[feat] = np.nan
        for feat, cols in getattr(self, "sums_", {}).items():
            present = [c for c in cols if c in df.columns]
            out[feat] = (df[present].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
                         .astype("float64") if present else np.nan)
        if getattr(self, "formulas_", None):
            from .formulas import add_formulas

            for feat, values in add_formulas(self.formulas_, df).items():
                out[feat] = values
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
        if feature.endswith("__ord") and feature[:-5] in getattr(self, "ordinals_", {}):
            return feature[:-5]
        if feature in getattr(self, "years_", {}):
            return self.years_[feature]
        # a sum has several sources: it is reported under its own name (SPEC X-3)
        return feature

    def describe(self) -> dict[str, Any]:
        return {
            "split_columns": {c: {"delimiter": r["delimiter"], "parts": r["splits"] + 1,
                                  "kept_original": r["keep_original"]}
                              for c, r in self.splits_.items()},
            "id_group_features": {c: [f"{c}__group_size", f"{c}__member"] for c in self.id_groups_},
            "ordinal_columns": {c: {"feature": f"{c}__ord", "scale": r["scale"]}
                                for c, r in getattr(self, "ordinals_", {}).items()},
            "year_features": ({"reference": self.year_ref_, "features": dict(self.years_)}
                              if getattr(self, "years_", None) else {}),
            "sum_features": dict(getattr(self, "sums_", {})),
            "formulas": {f: r["formula"] for f, r in (getattr(self, "formulas_", None) or {}).items()},
        }

    def groups_found(self) -> list[str]:
        """The optional groups (F-9) that produced at least one feature on this data."""
        found = []
        if getattr(self, "ordinals_", None):
            found.append("ordinal")
        if getattr(self, "years_", None):
            found.append("years")
        if getattr(self, "sums_", None):
            found.append("sums")
        return found
