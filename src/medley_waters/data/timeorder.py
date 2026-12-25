"""Time values as numbers that can be ordered (SPEC V-7, DC-4)."""
from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd


def number_format(s: pd.Series) -> Optional[str]:
    """How a number column stores dates: "%Y%m%d" (20240131), "s" or "ms" (since 1970), or
    None when it does not look like a date."""
    v = pd.to_numeric(s, errors="coerce").dropna()
    if v.empty or (v % 1 != 0).any():
        return None
    lo, hi = float(v.min()), float(v.max())
    if 19000101 <= lo and hi <= 21001231 and v.nunique() > 1:
        text = v.astype("int64").astype(str)
        if pd.to_datetime(text, format="%Y%m%d", errors="coerce").notna().all():
            return "%Y%m%d"
    if 3e8 <= lo and hi <= 4.2e9:  # 1979 to 2103
        return "s"
    if 3e11 <= lo and hi <= 4.2e12:
        return "ms"
    return None


def as_time(values: Any) -> np.ndarray:
    """Dates as seconds since 1970, numbers (a year, a step) as they are, NaN where a value is
    missing or cannot be read."""
    s = values if isinstance(values, pd.Series) else pd.Series(np.asarray(values))
    if pd.api.types.is_bool_dtype(s):
        raise ValueError("a true/false column cannot order rows in time")
    if pd.api.types.is_numeric_dtype(s):
        if number_format(s) == "%Y%m%d":
            s = s.astype("Int64").astype(str)
            return _epoch(pd.to_datetime(s, format="%Y%m%d", errors="coerce"))
        return s.to_numpy("float64", na_value=np.nan)
    if pd.api.types.is_datetime64_any_dtype(s):
        return _epoch(s)
    if isinstance(s.dtype, pd.PeriodDtype):
        return _epoch(s.dt.to_timestamp())
    text = s.astype(object).where(s.notna(), None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(text, errors="coerce", format="mixed", utc=True)
    if parsed.notna().sum() == 0:  # numbers that arrived as text
        number = pd.to_numeric(text, errors="coerce")
        if number.notna().any():
            return number.to_numpy("float64")
    return _epoch(parsed)


def _epoch(s: pd.Series) -> np.ndarray:
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    out = (s - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    return out.to_numpy("float64", na_value=np.nan)
