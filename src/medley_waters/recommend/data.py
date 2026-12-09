"""Reading interaction logs for recommendation (SPEC U-1 .. U-5).

An interactions file has one row per event: who (user), what (item), and optionally
how much (a rating, a click flag, a play count...) and when (a timestamp). This module
finds those columns, works out whether the values are explicit ratings or implicit
feedback, keeps the ids exactly as spelled in the file, and splits the data for an
honest evaluation (by time when there is a time column).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..data.io import load_dataset, read_raw_text_columns

# Column names are compared after lower-casing and dropping everything but letters and
# digits, so "movieId", "movie_id" and "Movie ID" all match "movieid".
USER_NAMES = ("userid", "user", "users", "customerid", "customer", "clientid", "client", "visitorid",
              "visitor", "memberid", "member", "accountid", "uid", "reviewerid", "reviewer",
              "personid", "playerid", "readerid", "listenerid", "viewerid", "buyerid", "sessionid")
ITEM_NAMES = ("itemid", "item", "items", "movieid", "movie", "productid", "product", "articleid",
              "article", "asin", "parentasin", "isbn", "bookid", "book", "songid", "song", "trackid",
              "track", "artistid", "artist", "sku", "contentid", "videoid", "video", "iid", "postid",
              "courseid", "gameid", "restaurantid", "businessid", "recipeid", "animeid", "jobid",
              "newsid", "docid", "pageid", "offerid")
RATING_NAMES = ("rating", "ratings", "rate", "score", "stars", "star", "starrating", "overall",
                "grade", "userrating", "review_score".replace("_", ""))
IMPLICIT_NAMES = ("click", "clicked", "clicks", "count", "counts", "plays", "playcount", "listencount",
                  "views", "viewcount", "quantity", "qty", "purchases", "purchased", "weight",
                  "duration", "watchtime", "dwelltime", "interaction", "interactions", "label",
                  "target", "event", "eventtype", "action", "liked", "like", "frequency", "amount")
TIME_NAMES = ("timestamp", "time", "datetime", "date", "ts", "eventtime", "createdat", "unixtime",
              "unixreviewtime", "tdat", "eventdate", "ratedat", "time_stamp".replace("_", ""))

FEEDBACK = ("auto", "explicit", "implicit")
SPLITS = ("auto", "time", "random", "last")


def _norm(name: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _find(columns: list[str], names: tuple[str, ...], taken: set[str]) -> Optional[str]:
    """First column whose normalised name is in ``names`` (in the order of ``names``),
    then one that ends with a name (e.g. "customer_id_hash" does not, "the_user_id" does)."""
    free = [c for c in columns if c not in taken]
    by_norm = {_norm(c): c for c in reversed(free)}
    for n in names:
        if n in by_norm:
            return by_norm[n]
    for n in names:
        if len(n) >= 4:
            for c in free:
                if _norm(c).endswith(n):
                    return c
    return None


@dataclass
class Columns:
    user: str
    item: str
    value: Optional[str] = None
    time: Optional[str] = None

    def describe(self) -> dict[str, Optional[str]]:
        return {"user": self.user, "item": self.item, "value": self.value, "time": self.time}


def detect_columns(df: pd.DataFrame, user_col: Optional[str] = None, item_col: Optional[str] = None,
                   value_col: Optional[str] = None, time_col: Optional[str] = None) -> Columns:
    """U-1: find user, item, value and time columns by name, then by position."""
    cols = [str(c) for c in df.columns]
    for given in (user_col, item_col, value_col, time_col):
        if given and given not in cols:
            raise KeyError(f"Column {given!r} not found; columns are {cols}")
    taken: set[str] = {c for c in (user_col, item_col, value_col, time_col) if c}
    user = user_col or _find(cols, USER_NAMES, taken)
    taken |= {user} if user else set()
    item = item_col or _find(cols, ITEM_NAMES, taken)
    taken |= {item} if item else set()
    rest = [c for c in cols if c not in taken]
    if user is None and rest:  # fall back to position: first two remaining columns
        user = rest.pop(0)
        taken.add(user)
    if item is None and rest:
        item = rest.pop(0)
        taken.add(item)
    if user is None or item is None:
        raise ValueError("An interactions table needs at least a user column and an item column; "
                         f"found {cols}. Name them with --user-col and --item-col")
    if time_col is None:
        time_col = _find(cols, TIME_NAMES, taken)
        if time_col is None:  # a datetime-typed column counts as time whatever its name
            for c in cols:
                if c not in taken and pd.api.types.is_datetime64_any_dtype(df[c]):
                    time_col = c
                    break
    if time_col:
        taken.add(time_col)
    if value_col is None:
        value_col = _find(cols, RATING_NAMES, taken) or _find(cols, IMPLICIT_NAMES, taken)
        if value_col is None:  # one remaining numeric column is the value
            numeric = [c for c in cols if c not in taken and pd.api.types.is_numeric_dtype(df[c])
                       and not _norm(c).endswith("id")]
            if len(numeric) == 1:
                value_col = numeric[0]
    return Columns(user=user, item=item, value=value_col, time=time_col)


def _to_seconds(s: pd.Series) -> np.ndarray:
    """Time column -> float seconds (numbers are taken as they are: unix time or steps)."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.to_numpy(dtype="float64")
    t = pd.to_datetime(s, errors="coerce", utc=True, format="mixed")
    if t.isna().mean() > 0.05:
        raise ValueError(f"Time column {s.name!r} does not parse as dates or numbers "
                         "(more than 5% of values failed); pass --time-col none to ignore it")
    out = (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype="float64")
    return out


def detect_feedback(values: Optional[pd.Series], name: Optional[str]) -> dict[str, Any]:
    """U-2: explicit ratings or implicit feedback, from the column name and its values."""
    if values is None:
        return {"feedback": "implicit", "kind": "events", "reason": "no value column: each row is one event"}
    v = values.dropna()
    if pd.api.types.is_bool_dtype(v):
        return {"feedback": "implicit", "kind": "binary", "reason": f"{name} is true/false"}
    if not pd.api.types.is_numeric_dtype(v):
        return {"feedback": "implicit", "kind": "events",
                "reason": f"{name} holds labels, not numbers: every row counts as one event"}
    uniq = np.unique(v.to_numpy(dtype="float64"))
    if len(uniq) and set(uniq.tolist()) <= {0.0, 1.0}:
        return {"feedback": "implicit", "kind": "binary", "reason": f"{name} is 0/1 (clicked or not)"}
    n = _norm(name)
    if n in RATING_NAMES or any(n.endswith(r) for r in RATING_NAMES if len(r) >= 4):
        return {"feedback": "explicit", "kind": "rating", "reason": f"{name} is named like a rating"}
    if n in IMPLICIT_NAMES or any(n.endswith(r) for r in IMPLICIT_NAMES if len(r) >= 5):
        return {"feedback": "implicit", "kind": "amount", "reason": f"{name} is named like a count or amount"}
    halves = np.all(np.isclose(uniq * 2, np.round(uniq * 2)))
    if len(uniq) <= 21 and uniq.max() <= 10 and uniq.min() >= -10 and halves:
        return {"feedback": "explicit", "kind": "rating",
                "reason": f"{name} has {len(uniq)} values on a small scale ({uniq.min():g}..{uniq.max():g})"}
    return {"feedback": "implicit", "kind": "amount",
            "reason": f"{name} looks like an amount ({len(uniq)} distinct values up to {uniq.max():g})"}


def default_threshold(lo: float, hi: float, values: Optional[np.ndarray] = None) -> float:
    """U-2: on a rating scale, a rating counts as 'liked' from 70% of the way up: the
    smallest observed rating at or above that point (4 on 1..5 and 0.5..5, 8 on 1..10)."""
    raw = lo + 0.7 * (hi - lo)
    vals = np.unique(np.asarray(values, dtype="float64")) if values is not None else \
        np.arange(lo, hi + 0.25, 0.5 if (hi - lo) <= 5 else 1.0)
    above = vals[vals >= raw - 1e-9]
    return float(above.min()) if len(above) else float(hi)


@dataclass
class Interactions:
    """Aggregated (user, item) pairs with codes into ``user_ids`` / ``item_ids``."""
    users: np.ndarray          # int32 user codes, one per pair
    items: np.ndarray          # int32 item codes
    weights: np.ndarray        # float32 training weight (implicit strength or rating)
    relevant: np.ndarray       # bool: counts as a hit in evaluation (U-2)
    times: Optional[np.ndarray]  # float64 seconds of the pair's first event, or None
    user_ids: np.ndarray       # original user ids (object), index = code
    item_ids: np.ndarray       # original item ids; may include items with no events
    columns: Columns
    feedback: dict[str, Any]
    rows: int = 0              # raw rows read
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def matrix(self, mask: Optional[np.ndarray] = None, binary: bool = False) -> sp.csr_matrix:
        m = slice(None) if mask is None else mask
        data = np.ones(len(self.users[m]), dtype=np.float32) if binary else self.weights[m]
        return sp.csr_matrix((data, (self.users[m], self.items[m])),
                             shape=(self.n_users, self.n_items), dtype=np.float32)

    def summary(self) -> dict[str, Any]:
        out = {"rows": int(self.rows), "pairs": int(len(self.users)), "users": int(self.n_users),
               "items": int(self.n_items),
               "items_with_events": int(len(np.unique(self.items))),
               "density": float(len(self.users) / max(1, self.n_users * self.n_items)),
               "columns": self.columns.describe(), **{k: v for k, v in self.feedback.items()}}
        if self.dropped:
            out["dropped_rows"] = self.dropped
        if self.times is not None and len(self.times):
            out["time_range"] = [float(self.times.min()), float(self.times.max())]
        return out


def _ids(location: Any, df: pd.DataFrame, col: str) -> pd.Series:
    """Ids exactly as written in a text file (D-4: '007' stays '007'), else as loaded."""
    if isinstance(location, (str, bytes)) or hasattr(location, "__fspath__"):
        raw = read_raw_text_columns(str(location), [col])
        if raw is not None and col in raw and len(raw) == len(df):
            return raw[col]
    return df[col]


def read_table(data: Any, memory_limit_bytes: int = 2**34) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data
    df = load_dataset(str(data), memory_limit_bytes=memory_limit_bytes, distributed=False)
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Could not read {data} into memory")
    return df


def load_interactions(data: Any, *, user_col: Optional[str] = None, item_col: Optional[str] = None,
                      value_col: Optional[str] = None, time_col: Optional[str] = None,
                      feedback: str = "auto", positive_threshold: Optional[float] = None,
                      extra_items: Optional[pd.Series] = None,
                      frame: Optional[pd.DataFrame] = None) -> Interactions:
    """Read an interactions table (file path or DataFrame) into aggregated pairs (U-1..U-3).
    ``frame`` is the table already read from ``data`` (saves a second read)."""
    if feedback not in FEEDBACK:
        raise ValueError(f"feedback must be one of {FEEDBACK}, got {feedback!r}")
    df = frame if frame is not None else read_table(data)
    no_time = time_col in ("none", "")
    no_value = value_col in ("none", "")
    cols = detect_columns(df, user_col, item_col, None if no_value else value_col,
                          None if no_time else time_col)
    if no_time:
        cols.time = None
    if no_value:
        cols.value = None
    rows = len(df)
    users = _ids(data, df, cols.user)
    items = _ids(data, df, cols.item)
    keep = users.notna().to_numpy() & items.notna().to_numpy()
    dropped: dict[str, int] = {}
    if (~keep).sum():
        dropped["missing_id"] = int((~keep).sum())

    values = df[cols.value] if cols.value else None
    fb = detect_feedback(values, cols.value)
    if feedback != "auto" and feedback != fb["feedback"]:
        fb = {"feedback": feedback, "kind": "rating" if feedback == "explicit" else "amount",
              "reason": f"set by the user (--feedback {feedback})"}
    if fb["feedback"] == "explicit" and values is None:
        raise ValueError("Explicit feedback needs a rating column (--rating-col)")

    if values is not None and fb["kind"] != "events":
        num = pd.to_numeric(values, errors="coerce") if not pd.api.types.is_bool_dtype(values) \
            else values.astype("float64")
        bad = num.isna().to_numpy() & keep
        if bad.sum():
            dropped["missing_value"] = int(bad.sum())
        keep &= ~num.isna().to_numpy()
        v = num.to_numpy(dtype="float64")
    else:
        v = np.ones(rows, dtype="float64")
    if fb["feedback"] == "implicit" and fb["kind"] in ("binary", "amount"):
        neg = (v <= 0) & keep
        if neg.sum():  # 0 = shown but not clicked; negative amounts = returns. Not positives.
            dropped["not_positive"] = int(neg.sum())
        keep &= v > 0

    t = None
    if cols.time:
        t = _to_seconds(df[cols.time])
        bad = np.isnan(t) & keep
        if bad.sum():
            dropped["missing_time"] = int(bad.sum())
        keep &= ~np.isnan(t)

    frame = pd.DataFrame({"u": users.to_numpy(dtype=object)[keep], "i": items.to_numpy(dtype=object)[keep],
                          "v": v[keep]})
    frame["t"] = t[keep] if t is not None else np.arange(len(frame), dtype="float64")
    if frame.empty:
        raise ValueError("No usable interactions after dropping rows with missing ids or values")

    if fb["feedback"] == "explicit":
        lo, hi = float(frame["v"].min()), float(frame["v"].max())
        thr = default_threshold(lo, hi, frame["v"].to_numpy()) if positive_threshold is None else float(positive_threshold)
        fb = {**fb, "scale": [lo, hi], "positive_threshold": thr}
        # One pair per (user, item): the latest rating, timed at the first event.
        frame = frame.sort_values("t", kind="stable")
        agg = frame.groupby(["u", "i"], sort=False).agg(v=("v", "last"), t=("t", "first")).reset_index()
        weight = agg["v"].to_numpy(dtype="float64")
        relevant = weight >= thr
        # Training weight: how far up the scale (0..1], so a low rating still says "watched".
        weight = (weight - lo) / max(hi - lo, 1e-9) * 0.9 + 0.1
    else:
        agg = frame.groupby(["u", "i"], sort=False).agg(v=("v", "sum"), t=("t", "min")).reset_index()
        raw = agg["v"].to_numpy(dtype="float64")
        weight = np.log1p(raw) / np.log(2)  # 1 event -> 1.0; repeats count with diminishing returns
        relevant = np.ones(len(agg), dtype=bool)
        if positive_threshold is not None:
            relevant = raw >= float(positive_threshold)
            fb = {**fb, "positive_threshold": float(positive_threshold)}

    ucodes, uniq_users = pd.factorize(agg["u"], sort=False)
    item_index = pd.Index(pd.unique(agg["i"]))
    if extra_items is not None and len(extra_items):
        key = pd.Index(item_index.map(str))
        extra = pd.Index(pd.unique(extra_items.dropna()))
        extra = extra[~extra.map(str).isin(key)]
        item_index = item_index.append(extra)
    lookup = pd.Series(np.arange(len(item_index)), index=item_index.map(str))
    icodes = lookup.reindex(agg["i"].map(str)).to_numpy()
    return Interactions(
        users=ucodes.astype(np.int32), items=icodes.astype(np.int32),
        weights=weight.astype(np.float32), relevant=relevant,
        times=agg["t"].to_numpy(dtype="float64") if cols.time else None,
        user_ids=np.asarray(uniq_users, dtype=object), item_ids=np.asarray(item_index, dtype=object),
        columns=cols, feedback=fb, rows=rows, dropped=dropped)


# ---- splitting (U-6) ------------------------------------------------------------------
@dataclass
class Split:
    train: np.ndarray   # bool mask over pairs
    test: np.ndarray
    scheme: str
    detail: dict[str, Any]


def split_interactions(inter: Interactions, *, split: str = "auto", test_size: float = 0.2,
                       seed: int = 0) -> Split:
    """U-6: time split when there is a time column (train on the past, test on the
    future), otherwise a random share of each user's pairs."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    n = len(inter.users)
    if split == "auto":
        split = "time" if inter.times is not None else "random"
    if split == "last":
        # U-6: "what next": each user's latest liked pair (2+ liked pairs) is the test
        if inter.times is None:
            raise ValueError("The 'last' split needs a time column (--time-col)")
        idx = np.where(inter.relevant)[0]
        idx = idx[np.lexsort((inter.times[idx], inter.users[idx]))]
        u = inter.users[idx]
        is_last = np.r_[u[1:] != u[:-1], True]
        count = np.bincount(u, minlength=inter.n_users)
        pick = idx[is_last & (count[u] >= 2)]
        test = np.zeros(n, dtype=bool)
        test[pick] = True
        return Split(~test, test, "last", {"test_size": float(test.mean())})
    if split == "time":
        if inter.times is None:
            raise ValueError("A time split needs a time column (--time-col)")
        cut = float(np.quantile(inter.times, 1 - test_size))
        test = inter.times >= cut
        if test.all() or not test.any():  # every event at one moment: fall back to order
            order = np.argsort(inter.times, kind="stable")
            test = np.zeros(n, dtype=bool)
            test[order[int(n * (1 - test_size)):]] = True
        return Split(~test, test, "time", {"cut": cut, "test_size": test_size})
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    users = inter.users[order]
    # rank of each pair within its user, in random order
    srt = np.argsort(users, kind="stable")
    counts = np.bincount(users, minlength=inter.n_users)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rank = np.empty(n, dtype=np.int64)
    rank[srt] = np.arange(n) - np.repeat(starts, counts)
    n_test = np.floor(counts * test_size + 0.5).astype(np.int64)
    n_test = np.where(counts >= 2, np.maximum(n_test, 1), 0)
    test_sorted = rank < n_test[users]
    test = np.zeros(n, dtype=bool)
    test[order] = test_sorted
    return Split(~test, test, "random", {"test_size": test_size, "seed": seed})
