"""The data check: is this table safe to train on? (SPEC DC)

A model can look excellent in cross-validation and fail in real use, because the table
gives the answer away. Four things do that, and each leaves a trace that plain code can
measure:

    leak      a column known only after the answer, or calculated from it. It predicts the
              answer almost alone, far better than every other column.
    formula   the answer is an exact sum or product of other columns.
    groups    several rows of one person or thing. Rows of the same patient in training
              and validation let the model recognise the patient.
    time      rows ordered in time. A random split lets the model learn from the future.

For groups and time the check does not guess from the column's name. It measures what a
random split would promise too much: the same test rows are predicted twice, by a model
that saw rows of the same group (or the same period) and by one that did not, with equally
many training rows. The difference is the false promise.

Nothing is changed or removed: whether a finding is a problem depends on what is known
when the model is used, and only the user knows that.
"""
from __future__ import annotations

import re
import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd

from .schema import detect_id_columns, infer_schema

MAX_ROWS = 10_000        # rows looked at for the single-column scores
MAX_MODEL_ROWS = 5_000   # rows used by the split tests, which train small models
MIN_ROWS = 60            # below this nothing can be measured
FOLDS = 5
GIVES_AWAY = 0.98        # strength of one column alone that is suspicious whatever the others do
STRONG = 0.70            # ... that is suspicious when it stands far above the others
GAP = 0.30               # ... by at least this much
NOTABLE = (0.50, 0.35)   # strength and lead that are worth a note, not a warning
TOO_EASY = 0.98          # all columns together: rarely true of a real question
PURE = 0.99              # a value range that names one class this surely ...
PURE_SHARE = 0.40        # ... and covers this share of that class
MIN_Z = 3.0              # a split difference must be this many standard errors
MIN_DROP = 0.02          # ... and this large in the metric
MAX_CANDIDATES = 4       # group columns (and date columns) tested with models
FORMULA_EXACT = 0.95     # share of rows that a formula must hit

_ENTITY_NAME = re.compile(
    r"(^|[_\W])(id|uid|uuid|guid|key)$|[a-z](Id|ID)$|^id[_\W]"
    r"|(^|[_\W])(user|customer|client|patient|subject|person|member|employee|household|account|device|"
    r"machine|sensor|store|shop|product|item|seller|driver|vehicle|session|email|phone)([_\W]|$)",
    re.IGNORECASE)
_ENTITY_WORDS = {"user", "customer", "client", "patient", "subject", "person", "member", "employee", "household",
                 "account", "device", "machine", "sensor", "store", "shop", "product", "item", "seller",
                 "driver", "vehicle", "session"}


# ---- scoring one column alone ---------------------------------------------------------------
class _Target:
    """The answer as numbers, with one 0-to-1 scale of predictive strength for every task."""

    def __init__(self, y: pd.Series, task: str) -> None:
        self.task = task
        if task == "regression":
            v = pd.to_numeric(y, errors="coerce").to_numpy("float64")
            self.values = v
            ranks = pd.Series(v).rank().to_numpy()  # ranks: a few huge values must not decide
            self.Y = ((ranks - ranks.mean()) / (ranks.std() or 1.0)).reshape(-1, 1)
            self.classes = None
        else:
            codes, classes = pd.factorize(y.astype(str), sort=True)
            self.values, self.classes = codes, [str(c) for c in classes]
            self.Y = np.eye(len(classes))[codes]

    @property
    def metric(self) -> str:
        return "r2" if self.classes is None else "roc_auc" if len(self.classes) == 2 else "accuracy"

    def strength(self, P: np.ndarray, rows: Any = slice(None)) -> float:
        """0 = no better than guessing, 1 = perfect. Regression: R2 on ranks. Classes: the
        Gini score (2 x AUC - 1), for several classes the average weighted by their size."""
        from sklearn.metrics import roc_auc_score

        Y = self.Y[rows]
        if self.classes is None:
            return float(1 - ((Y - P) ** 2).sum() / (Y ** 2).sum())
        n = Y.sum(axis=0)
        use = [k for k in range(Y.shape[1]) if 0 < n[k] < len(Y)]
        if Y.shape[1] == 2:
            use = use[-1:]
        gini = [2 * roc_auc_score(Y[:, k], P[:, k]) - 1 for k in use]
        return float(np.average(gini, weights=n[use])) if use else 0.0


def _folds(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(np.arange(n) % FOLDS)


def _alone(x: np.ndarray, categorical: bool, t: _Target, fold: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions of the answer from this one column."""
    P = np.zeros_like(t.Y, dtype=float)
    if categorical:
        for f in range(FOLDS):
            tr, va = fold != f, fold == f
            prior = t.Y[tr].mean(axis=0)
            k = int(x.max()) + 1
            size = np.bincount(x[tr], minlength=k)[:, None]
            total = np.stack([np.bincount(x[tr], weights=t.Y[tr, j], minlength=k)
                              for j in range(t.Y.shape[1])], axis=1)
            P[va] = ((total + 2 * prior) / (size + 2))[x[va]]
        return P
    from sklearn.tree import DecisionTreeRegressor

    leaf = max(5, len(x) // 500)
    for f in range(FOLDS):
        tr, va = fold != f, fold == f
        tree = DecisionTreeRegressor(max_depth=6, min_samples_leaf=leaf, random_state=0)
        P[va] = tree.fit(x[tr, None], t.Y[tr]).predict(x[va, None]).reshape(len(P[va]), -1)
    return P


def _purity(P: np.ndarray, t: _Target) -> tuple[float, Optional[int]]:
    """The largest share of a class that the column names (almost) without error, for
    classes that are not already the usual answer."""
    best, which = 0.0, None
    if t.classes is None:
        return best, which
    n = t.Y.sum(axis=0)
    for k in range(t.Y.shape[1]):
        if n[k] < 20 or n[k] > 0.6 * len(t.Y):
            continue
        order = np.argsort(-P[:, k], kind="stable")
        hits = np.cumsum(t.Y[order, k])
        p = P[order, k]
        last = np.append(p[1:] != p[:-1], True)  # tied rows count together
        ok = last & (hits / np.arange(1, len(p) + 1) >= PURE)
        share = float(hits[ok].max() / n[k]) if ok.any() else 0.0
        if share > best:
            best, which = share, k
    return best, which


# ---- formulas --------------------------------------------------------------------------------
def _formula(num: pd.DataFrame, y: np.ndarray) -> Optional[dict[str, Any]]:
    """Is the answer an exact weighted sum, or product, of number columns? Fitted on one
    half of the rows and tested on the other."""
    if num.shape[1] == 0 or len(y) < MIN_ROWS or np.unique(y).size < 10:
        return None
    out = []
    ok = num.notna().all(axis=1).to_numpy() & np.isfinite(y)
    positive = [c for c in num if (num[c].dropna() > 0).all()]
    for kind, cols in (("sum", list(num)), ("product", positive if (y[ok] > 0).all() else [])):
        cols = [c for c in cols if num[c].nunique() > 1]
        if not cols or ok.sum() < max(MIN_ROWS, 4 * len(cols)):
            continue
        A, b = num.loc[ok, cols].to_numpy("float64"), y[ok]
        if kind == "product":
            A, b = np.log(A), np.log(b)
        A = (A - A.mean(axis=0)) / A.std(axis=0)
        half = np.arange(len(b)) % 2 == 0

        def hits(use: list[int]) -> float:
            Z = np.column_stack([A[:, use], np.ones(len(b))])
            w = np.linalg.lstsq(Z[half], b[half], rcond=None)[0]
            err = np.abs(Z[~half] @ w - b[~half])
            return float((err <= 0.002 * b.std()).mean())

        use = list(range(len(cols)))
        if hits(use) < FORMULA_EXACT:
            continue
        for j in sorted(use, key=lambda j: abs(np.corrcoef(A[:, j], b)[0, 1])):  # leave out what is not needed
            rest = [i for i in use if i != j]
            if rest and hits(rest) >= FORMULA_EXACT:
                use = rest
        out.append({"form": kind, "columns": [cols[i] for i in use], "exact_rows": round(hits(use), 3)})
    return min(out, key=lambda r: len(r["columns"])) if out else None


# ---- what a random split promises too much -----------------------------------------------------
def _model_matrix(df: pd.DataFrame, schema: dict[str, str]) -> np.ndarray:
    cols = []
    for c, kind in schema.items():
        s = df[c]
        if kind in ("numeric", "boolean"):
            cols.append(pd.to_numeric(s, errors="coerce").to_numpy("float64", na_value=np.nan))
        elif kind == "datetime":
            cols.append(_seconds(s))
        elif kind == "categorical":
            cols.append(_codes(s).astype(float))
    return np.column_stack(cols) if cols else np.zeros((len(df), 1))


def _codes(s: pd.Series) -> np.ndarray:
    """Categories as whole numbers, most frequent first; missing is a category too."""
    v = s.astype(object).where(s.notna(), "(missing)").astype(str)
    order = {k: i for i, k in enumerate(v.value_counts().index)}
    return v.map(order).to_numpy("int64")


def _seconds(s: pd.Series) -> np.ndarray:
    from .timeorder import as_time

    return as_time(s)


def _losses(t: _Target, rows: np.ndarray, X: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Loss per test row, and the predictions, of a small boosted model."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    opts = dict(max_iter=60, learning_rate=0.1, max_leaf_nodes=15, early_stopping=False, random_state=0)
    if t.classes is None:
        p = HistGradientBoostingRegressor(**opts).fit(X[train], t.values[train]).predict(X[rows])
        return (t.values[rows] - p) ** 2, p
    m = HistGradientBoostingClassifier(**opts).fit(X[train], t.values[train])
    P = np.zeros((len(rows), len(t.classes)))
    P[:, m.classes_] = m.predict_proba(X[rows])
    return -np.log(np.clip(P[np.arange(len(rows)), t.values[rows]], 1e-3, 1)), P


def _metric(t: _Target, rows: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = t.values[rows]
    if t.classes is None:
        return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))
    if len(t.classes) == 2:
        return float(roc_auc_score(y, p[:, 1])) if 0 < y.mean() < 1 else float("nan")
    return float((p.argmax(axis=1) == y).mean())


def _promise(t: _Target, X: np.ndarray, plans: list[tuple], seed: int) -> Optional[dict[str, float]]:
    """Each plan is (test rows, near rows, other rows, unit of each test row). Near rows share
    the group or the period of the test rows. Both models get equally many training rows."""
    rng = np.random.default_rng(seed)
    usual, honest, drops, sizes = [], [], [], []
    for test, near, other, unit in plans:
        n = len(other)
        if len(test) < 20 or len(near) < 20 or n <= len(near) + 20:
            continue
        mixed = np.concatenate([near, rng.choice(other, n - len(near), replace=False)])
        if t.classes is not None and (np.unique(t.values[mixed]).size < 2 or np.unique(t.values[other]).size < 2):
            continue
        l_usual, p_usual = _losses(t, test, X, mixed)
        l_honest, p_honest = _losses(t, test, X, other)
        usual.append(_metric(t, test, p_usual))
        honest.append(_metric(t, test, p_honest))
        by = pd.Series(l_honest - l_usual).groupby(unit)
        drops += by.mean().tolist()
        sizes += by.size().tolist()
    if len(drops) < 8 or np.isnan(usual + honest).any():
        return None
    d, w = np.asarray(drops), np.asarray(sizes, dtype=float)
    mean = float(np.average(d, weights=w))
    error = float(np.sqrt(np.sum((w / w.sum()) ** 2 * (d - mean) ** 2)))
    return {"usual": round(float(np.mean(usual)), 4), "honest": round(float(np.mean(honest)), 4),
            "z": round(mean / error, 1) if error > 0 else 0.0}


def _too_good(r: Optional[dict[str, float]]) -> bool:
    return bool(r) and r["z"] >= MIN_Z and r["usual"] - r["honest"] >= MIN_DROP


def _group_promise(t: _Target, X: np.ndarray, g: np.ndarray, seed: int) -> Optional[dict[str, float]]:
    """Test rows, and near rows from the same groups; the rest are other groups."""
    rng = np.random.default_rng(seed)
    count = np.bincount(g)
    shared = np.flatnonzero(count >= 2)
    if len(shared) < 10:
        return None
    part = np.full(len(count), -1)
    part[rng.permutation(shared)] = np.arange(len(shared)) % 4  # a quarter of the groups at a time
    plans = []
    for f in range(3):
        rows = rng.permutation(np.flatnonzero(part[g] == f))
        nth = pd.Series(g[rows]).groupby(g[rows]).cumcount().to_numpy()
        test, near = rows[nth % 2 == 0], rows[nth % 2 == 1]
        plans.append((test, near, np.flatnonzero(part[g] != f), g[test]))
    return _promise(t, X, plans, seed)


def _time_promise(t: _Target, X: np.ndarray, when: np.ndarray, seed: int) -> Optional[dict[str, float]]:
    """Test rows from a period; near rows are from the same period, the others come before it."""
    rng = np.random.default_rng(seed)
    if np.unique(when).size < 10:
        return None
    plans = []
    for lo, hi in ((0.5, 0.75), (0.75, 1.0)):
        a, b = np.quantile(when, [lo, hi])
        rows = np.flatnonzero((when > a) & (when <= b))
        past = np.flatnonzero(when <= a)
        rows = rows[np.argsort(when[rows], kind="stable")]
        half = rng.permutation(len(rows)) < len(rows) // 2
        blocks = np.arange(len(rows)) * 12 // max(len(rows), 1)  # neighbours in time are not independent
        plans.append((rows[half], rows[~half], past, blocks[half]))
    return _promise(t, X, plans, seed)


# ---- the check ------------------------------------------------------------------------------------
def _finding(kind: str, level: str, columns: list[str], message: str, *, question: Optional[str] = None,
             option: Optional[dict] = None, **evidence: Any) -> dict[str, Any]:
    return {"kind": kind, "level": level, "columns": columns, "message": message, "question": question,
            "option": option, "evidence": evidence}


METRIC_NAMES = {"r2": "R2", "roc_auc": "ROC AUC", "accuracy": "accuracy"}


def check_data(data: pd.DataFrame, target: str, *, task: str = "auto", new_data: Optional[pd.DataFrame] = None,
               group_col: Optional[str] = None, time_col: Optional[str] = None,
               id_columns: Optional[list[str]] = None, column_types: Optional[dict[str, str]] = None,
               random_state: int = 0, choose_split: bool = True) -> dict[str, Any]:
    """Look for reasons why a model trained on this table would look better than it is.

    data        the table, with the target column
    target      the column to predict
    task        "auto", "regression" or "classification"
    new_data    a sample of the rows to predict later (it needs no target). It settles much
                of what the table alone cannot: columns that are not there yet, people not
                seen before, dates that come later
    group_col, time_col   already chosen, so not tested again
    choose_split          False: the way to validate is decided, so findings about groups, time
                          and copies become notes without an option

    Returns {"rows", "columns", "target", "task", "findings", "strength", "options"}. Each finding has a
    kind, a level ("warning" or "note"), its columns, a message, the question to answer, the
    ``mw train`` option that deals with it, and the numbers behind it. Nothing is changed.
    """
    from ..core.targets import infer_task

    if not isinstance(data, pd.DataFrame):
        raise TypeError("check_data needs a pandas DataFrame")
    df = data.copy(deep=False)
    df.columns = [str(c) for c in df.columns]
    target = str(target)
    if target not in df.columns:
        raise ValueError(f"Target column {target!r} not in the dataset. Columns: {list(df.columns)}")
    for name, col in (("group", group_col), ("time", time_col)):
        if col is not None and col not in df.columns:
            raise ValueError(f"The {name} column {col!r} is not in the dataset")
    findings: list[dict] = []
    missing = int(df[target].isna().sum())
    df = df[df[target].notna()].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"The target column {target!r} is empty")
    if missing:
        findings.append(_finding("target", "note", [target],
                                 f"{missing:,} rows have no answer in {target}; mw train leaves them out",
                                 missing=missing))
    task = infer_task(df[target]) if task == "auto" else task
    if task not in ("regression", "classification"):
        raise ValueError(f"Unknown task {task!r}; options: auto, regression, classification")
    if task == "regression" and pd.to_numeric(df[target], errors="coerce").isna().any():
        raise ValueError(f"Regression needs numbers in {target!r}")
    if df[target].astype(str).nunique() < 2:
        raise ValueError(f"Every row has the same answer in {target!r}: there is nothing to learn")

    X = df.drop(columns=[target])
    ids = [c for c in (detect_id_columns(X) if id_columns is None else id_columns) if c in X.columns]
    result = {"rows": len(df), "columns": X.shape[1], "target": target, "task": task, "findings": findings,
              "strength": {}}  # how well each column predicts alone, 0 to 1
    if task == "classification":
        findings += _rare_classes(df[target], target)
    findings += _simple_columns(X, ids)
    findings += _copies(df, X, ids)
    if new_data is not None:
        findings += _against_new_data(X, new_data, ids)

    if len(df) >= MIN_ROWS:
        rng = np.random.default_rng(random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _measure(df, X, target, task, ids, findings, rng, new_data, group_col, time_col, column_types,
                     random_state, result["strength"])
    else:
        findings.append(_finding("size", "note", [], f"only {len(df)} rows: too few to measure anything",
                                 rows=len(df)))
    if not choose_split:
        for f in findings:
            if f["kind"] in ("groups", "time", "copies"):
                f.update(level="note", option=None)
    findings.sort(key=lambda f: f["level"] != "warning")
    result["options"] = _options(findings)
    return result


def _measure(df, X, target, task, ids, findings, rng, new_data, group_col, time_col, column_types, seed,
             alone) -> None:
    known = {c for f in findings if f["level"] == "warning" for c in f["columns"]}
    schema = infer_schema(X, {k: v for k, v in (column_types or {}).items() if k in X.columns})
    rows = np.sort(rng.choice(len(df), MAX_ROWS, replace=False)) if len(df) > MAX_ROWS else np.arange(len(df))
    S, t = X.iloc[rows].reset_index(drop=True), _Target(df[target].iloc[rows], task)

    # ---- one column at a time -----------------------------------------------------------
    groups = _group_candidates(X, schema, ids)
    fold = _folds(len(S), seed)
    strength, pure, only_missing = {}, {}, {}
    for c, kind in schema.items():
        if c in ids or c in groups or c in known:
            continue
        s = S[c]
        gone = s.isna().to_numpy()
        # A date that predicts the answer means that the answer drifts, which the time test
        # measures. Only whether the date is filled in can give the answer away.
        if kind in ("text", "datetime") or _date_number(s, c):
            x, cat = gone.astype("int64"), True
        elif kind == "categorical":
            x, cat = _codes(s), True
            if x.max() + 1 > max(50, len(s) / 10):  # too many levels to learn one by one
                x = gone.astype("int64")
        else:
            x, cat = pd.to_numeric(s, errors="coerce").to_numpy("float64", na_value=np.nan), False
        if (x.max() == x.min()) if cat else pd.Series(x).nunique(dropna=False) < 2:
            continue
        P = _alone(x, cat, t, fold)
        strength[c], pure[c] = t.strength(P), _purity(P, t)
        if 0 < gone.mean() < 1:
            only_missing[c] = t.strength(_alone(gone.astype("int64"), True, t, fold))
    findings += _leaks(strength, pure, only_missing, t, target)
    alone.update({c: round(v, 3) for c, v in strength.items()})

    # ---- exact formulas --------------------------------------------------------------------
    if t.classes is None:
        num = S[[c for c, k in schema.items() if k == "numeric" and c not in ids and c not in known]]
        num = num.apply(pd.to_numeric, errors="coerce").astype("float64")
        f = _formula(num, t.values)
        if f:
            findings[:] = [w for w in findings if not (w["kind"] == "leak" and set(w["columns"]) <= set(f["columns"]))]
            many = len(f["columns"]) > 1
            findings.append(_finding(
                "formula", "warning", f["columns"],
                f"{target} is an exact {f['form'] if many else 'multiple'} of {_names(f['columns'])} "
                f"({f['exact_rows']:.0%} of rows)",
                question=f"Is {'every one of these' if many else 'this column'} known before {target} is?",
                option=None if many else {"drop": f["columns"]}, form=f["form"], exact_rows=f["exact_rows"]))

    # ---- would a random split promise too much? -----------------------------------------------
    leaky = {c for f in findings if f["level"] == "warning" and f["kind"] in ("leak", "formula", "not_yet_known",
                                                                              "row_number") for c in f["columns"]}
    use = {c: k for c, k in schema.items() if c not in leaky and c not in ids and k != "text"}
    if not use:
        return
    findings += _too_easy(S, t, use, strength, target, seed)
    if group_col is None:
        for c in groups[:MAX_CANDIDATES]:
            findings += _check_group(df, X, target, task, c, use, new_data, seed)
    if time_col is None:
        dates = [c for c, k in schema.items() if (k == "datetime" or _date_number(X[c], c)) and c not in leaky]
        for c in dates[:MAX_CANDIDATES]:
            findings += _check_time(df, X, target, task, c, use, new_data, seed)


def _leaks(strength, pure, only_missing, t: _Target, target: str) -> list[dict]:
    """Columns that stand far above the others. Several leaks can stand side by side, so the
    line is drawn at the largest step down among the strongest few columns."""
    if not strength:
        return []
    order = sorted(strength, key=strength.get, reverse=True)
    v = [strength[c] for c in order] + [0.0]
    most = max(1, len(order) // 4)
    step = max(range(min(most, len(order))), key=lambda i: v[i] - v[i + 1])
    above = set(order[:step + 1]) if len(order) >= 3 and v[step] - v[step + 1] >= GAP else set()
    others_pure = sorted((p for p, _ in pure.values()), reverse=True)
    out = []
    for c in order:
        share, k = pure[c]
        next_pure = next((p for p in others_pure if p < share - 0.2), 0.0)
        n_pure = sum(p >= share - 0.2 for p in others_pure)
        stands_out = share >= PURE_SHARE and n_pure <= most and next_pure < 0.2 and len(order) >= 3
        evidence = {"strength": round(strength[c], 3), "named_share": round(share, 3) if share else None}
        if strength[c] >= GIVES_AWAY:
            text = f"{c} alone predicts {target} almost perfectly"
        elif c in above and strength[c] >= STRONG:
            text = f"{c} alone predicts {target} far better than any other column"
        elif stands_out:
            text = f"some values of {c} appear almost only when {target} is {t.classes[k]} " \
                   f"({share:.0%} of those rows)"
        elif step == 0 and c == order[0] and len(order) >= 3 and v[0] >= NOTABLE[0] and v[0] - v[1] >= NOTABLE[1]:
            out.append(_finding("leak", "note", [c], f"{c} predicts {target} much better than any other column. That is "
                                                     "fine if it is known in time", **evidence,
                                question=f"Is {c} already known at the moment you want to predict {target}?"))
            continue
        else:
            continue
        if only_missing.get(c, 0) >= 0.8 * strength[c]:
            text += ", and whether it is filled in is enough"
        out.append(_finding("leak", "warning", [c], text, option={"drop": [c]},
                            question=f"Is {c} already known at the moment you want to predict {target}?", **evidence))
    return out


def _too_easy(S: pd.DataFrame, t: _Target, use: dict[str, str], strength: dict[str, float], target: str,
              seed: int) -> list[dict]:
    """Several columns can give the answer away together. The sign is a quick model that is
    almost perfect."""
    rows = np.random.default_rng(seed).permutation(len(S))[:MAX_MODEL_ROWS]
    test, train = rows[:len(rows) // 4], rows[len(rows) // 4:]
    M = _model_matrix(S, use)
    if t.classes is not None and np.unique(t.values[train]).size < 2:
        return []
    P = _losses(t, test, M, train)[1]
    if t.classes is None:
        P = pd.Series(P).rank().to_numpy()
        y = pd.Series(t.values[test]).rank().to_numpy()
        got = float(np.corrcoef(P, y)[0, 1] ** 2) if P.std() > 0 and y.std() > 0 else 0.0
    else:
        got = t.strength(P, test)
    if got < TOO_EASY:
        return []
    top = [c for c in sorted(strength, key=strength.get, reverse=True) if c in use][:3]
    return [_finding("too_easy", "note", top, f"a quick model already predicts {target} almost perfectly. Real "
                                              f"questions are rarely that easy; look at {_names(top)} first",
                     question=f"Are all columns known at the moment you want to predict {target}?",
                     strength=round(got, 3))]


def _group_candidates(X: pd.DataFrame, schema: dict[str, str], ids: list[str]) -> list[str]:
    """Columns that may name a person or thing with several rows, likeliest first."""
    out = []
    for c, kind in schema.items():
        s = X[c]
        if c in ids or kind in ("datetime", "boolean") or (kind == "numeric" and pd.api.types.is_float_dtype(s)
                                                           and not (s.dropna() % 1 == 0).all()):
            continue
        # "Age_of_Driver" describes a driver, it does not name one
        named = (bool(_ENTITY_NAME.search(c)) or c.lower() in _ENTITY_WORDS) and not re.search(r"[_\W]of[_\W]", c, re.I)
        n, filled = s.nunique(), int(s.notna().sum())
        if n < 20 or filled < 1.3 * n or (kind == "numeric" and not named):
            continue
        if not named and (n < 50 or filled / n > 100):
            continue
        out.append((not named, -n, c))
    return [c for *_, c in sorted(out)]


def _check_group(df, X, target, task, c, use, new_data, seed) -> list[dict]:
    g = _codes(X[c])
    rng = np.random.default_rng(seed)
    if len(g) > MAX_MODEL_ROWS:  # keep whole groups
        size = np.bincount(g)
        order = rng.permutation(len(size))
        keep = order[:max(10, int(np.searchsorted(np.cumsum(size[order]), MAX_MODEL_ROWS)))]
        rows = np.flatnonzero(np.isin(g, keep))
        if len(rows) > 2 * MAX_MODEL_ROWS:
            rows = np.sort(rng.choice(rows, 2 * MAX_MODEL_ROWS, replace=False))
    else:
        rows = np.arange(len(g))
    t = _Target(df[target].iloc[rows], task)
    M = _model_matrix(X.iloc[rows], use)
    r = _group_promise(t, M, pd.factorize(g[rows])[0], seed)
    n = int(X[c].nunique())
    base = f"{n:,} different values of {c} share {int(X[c].notna().sum()):,} rows"
    settled = None
    if new_data is not None and c in new_data.columns and new_data[c].notna().any():
        seen = float(new_data[c].dropna().astype(str).isin(set(X[c].dropna().astype(str))).mean())
        settled = {"seen_before": round(seen, 3)}
    if not _too_good(r):
        return []
    text = f"{base}. {_promise_text(t, r)} for a {c} the model has not seen"
    level = "warning"
    question = f"Will you predict for new values of {c}, not in this table?"
    if settled and settled["seen_before"] >= 0.95:
        level, question = "note", None
        text += ". Your new data holds the same ones, so this does not matter there"
    elif settled:
        text += f". In your new data, {1 - settled['seen_before']:.0%} of the rows have a new {c}"
    return [_finding("groups", level, [c], text, question=question,
                     option={"group_col": c} if level == "warning" else None, metric=t.metric, **r, **(settled or {}))]


def _check_time(df, X, target, task, c, use, new_data, seed) -> list[dict]:
    when = _seconds(X[c])
    rows = np.flatnonzero(~np.isnan(when))
    if len(rows) < MIN_ROWS:
        return []
    if len(rows) > MAX_MODEL_ROWS:
        rows = np.sort(np.random.default_rng(seed).choice(rows, MAX_MODEL_ROWS, replace=False))
    t = _Target(df[target].iloc[rows], task)
    r = _time_promise(t, _model_matrix(X.iloc[rows], use), when[rows], seed)
    later = None
    if new_data is not None and c in new_data.columns:
        new = _seconds(new_data[c])
        new = new[~np.isnan(new)]
        if len(new):
            later = round(float((new > np.nanmax(when)).mean()), 3)
    extra = {} if later is None else {"later_than_table": later}
    if _too_good(r):
        text = f"{_promise_text(t, r)} for dates after the table ({c})"
        if later is not None and later < 0.05:
            return [_finding("time", "note", [c], text + ". Your new data is from the same period, so this does "
                                                         "not matter there", metric=t.metric, **r, **extra)]
        if later:
            text += f". {later:.0%} of your new data is later than this table"
        return [_finding("time", "warning", [c], text, option={"time_col": c},
                         question="Will you use the model on later dates than those in this table?",
                         metric=t.metric, **r, **extra)]
    if later and later >= 0.5:
        return [_finding("time", "note", [c], f"{later:.0%} of your new data is later than this table. The test "
                                              f"found no clear loss over time, but --time-col {c} measures it "
                                              "properly", option=None, metric=t.metric, **(r or {}), **extra)]
    return [_finding("time", "note", [c], f"{c} is a date. No clear loss on later dates was found; if you will "
                                          f"predict the future, --time-col {c} still measures it properly",
                     metric=t.metric, **(r or {}), **extra)]


def _promise_text(t: _Target, r: dict[str, float]) -> str:
    return (f"A random split promises {METRIC_NAMES[t.metric]} {r['usual']:.2f} where a quick test gets "
            f"{r['honest']:.2f}")


_DATE_NAME = re.compile(r"(date|time|timestamp|datetime|day)", re.IGNORECASE)


def _date_number(s: pd.Series, name: str) -> bool:
    """A date stored as a number: 20240131, or seconds since 1970."""
    from .timeorder import number_format

    return bool(_DATE_NAME.search(name)) and pd.api.types.is_numeric_dtype(s) and number_format(s) is not None


# ---- checks that need no model -----------------------------------------------------------------------
def _rare_classes(y: pd.Series, target: str) -> list[dict]:
    n = y.astype(str).value_counts()
    rare = n[n < FOLDS]
    if rare.empty:
        return []
    names = ", ".join(f"{k} ({v})" for k, v in list(rare.items())[:5]) + (" ..." if len(rare) > 5 else "")
    return [_finding("target", "note", [target], f"answers with fewer than {FOLDS} rows cannot be tested in every "
                                                 f"fold: {names}", rare={str(k): int(v) for k, v in rare.items()})]


def _one_value(s: pd.Series) -> bool:
    first = s.iloc[0]
    return s.head(1000).astype(str).nunique() == 1 and bool((s.astype(object) == first).all() if s.dtype == object
                                                            else (s == first).all())


def _simple_columns(X: pd.DataFrame, ids: list[str]) -> list[dict]:
    out = []
    empty = [c for c in X if X[c].isna().all()]
    same = [c for c in X if c not in empty and not X[c].isna().any() and _one_value(X[c])]
    if empty or same:
        out.append(_finding("constant", "note", empty + same,
                            f"columns with nothing to learn from: {_names(empty + same)}",
                            option={"drop": empty + same}))
    for c in X:
        s = X[c]
        if c in ids or len(X) < MIN_ROWS or not pd.api.types.is_integer_dtype(s) or s.isna().any():
            continue
        v = s.to_numpy("int64")
        if (np.diff(v) == 1).all():
            out.append(_finding("row_number", "warning", [c], f"{c} only counts the rows, and the model would use it "
                                                              "as a feature", option={"drop": [c]}))
    return out


def _copies(df: pd.DataFrame, X: pd.DataFrame, ids: list[str]) -> list[dict]:
    """Exact copies of a row, ids aside. In a table with few different values they happen by
    chance, so copies count only where chance is unlikely: when shuffling the columns against
    each other would give almost none."""
    cols = [c for c in df.columns if c not in ids]
    try:
        key = pd.util.hash_pandas_object(df[cols], index=False)
    except TypeError:  # lists or other values that cannot be hashed
        return []
    share = float(key.duplicated().mean())
    if share < 0.01:
        return []
    rng = np.random.default_rng(0)
    mixed = pd.DataFrame({c: df[c].to_numpy()[rng.permutation(len(df))] for c in cols})
    chance = float(pd.util.hash_pandas_object(mixed, index=False).duplicated().mean())
    if chance > share / 4:
        return []
    return [_finding("copies", "warning" if share >= 0.05 else "note", [],
                     f"{share:.0%} of the rows are exact copies of another row. A copy in training and one in "
                     "validation make the score too good; remove the copies unless they are separate events",
                     share=round(share, 4))]


def _against_new_data(X: pd.DataFrame, new: pd.DataFrame, ids: list[str]) -> list[dict]:
    """Columns that the rows to predict do not have, or have empty: not known in time."""
    new = new.copy(deep=False)
    new.columns = [str(c) for c in new.columns]
    out = []
    absent = [c for c in X if c not in new.columns and c not in ids]
    if absent:
        out.append(_finding("not_yet_known", "warning", absent, f"your new data does not have {_names(absent)}",
                            option={"drop": absent}))
    for c in X:
        if c in absent or c in ids or c not in new.columns or new.empty:
            continue
        here, there = float(X[c].isna().mean()), float(new[c].isna().mean())
        if there >= 0.9 and here < 0.7:
            out.append(_finding("not_yet_known", "warning", [c],
                                f"{c} is empty in {there:.0%} of your new data, but only in {here:.0%} of this table",
                                option={"drop": [c]}, missing_here=round(here, 3), missing_there=round(there, 3)))
    return out


# ---- output -----------------------------------------------------------------------------------------
def _names(cols: list[str], most: int = 6) -> str:
    return ", ".join(cols[:most]) + (f" and {len(cols) - most} more" if len(cols) > most else "")


def _options(findings: list[dict]) -> dict[str, Any]:
    """The careful choice for every warning, as options of ``mw train``."""
    out: dict[str, Any] = {}
    for f in findings:
        if f["level"] != "warning" or not f["option"]:
            continue
        for k, v in f["option"].items():
            if k == "drop":
                out["drop"] = out.get("drop", []) + [c for c in v if c not in out.get("drop", [])]
            else:
                out.setdefault(k, v)
    if "time_col" in out:  # mw train takes one of the two; later dates also hold later rows of a group
        out.pop("group_col", None)
    return out


def train_flags(options: dict[str, Any]) -> list[str]:
    """``options`` as command-line flags."""
    out: list[str] = []
    if options.get("drop"):
        out += ["--drop", ",".join(options["drop"])]
    for k in ("group_col", "time_col"):
        if options.get(k):
            out += ["--" + k.replace("_", "-"), options[k]]
    return out
