"""New columns by formula, such as ``speed = distance / (minutes / 60)`` (SPEC F-15).

A formula is parsed, never executed as code: only column names, numbers, arithmetic,
comparisons and a few functions exist. That makes it safe to take one from a language model
(SPEC AG-4), and the target cannot be used because it is not among the columns.
"""
from __future__ import annotations

import ast
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

MAX_LENGTH = 400
MAX_NODES = 60
FUNCTIONS = {"log": 1, "sqrt": 1, "abs": 1, "min": 2, "max": 2}
HELP = ("allowed: column names (in `backticks` if they hold spaces or symbols), numbers, + - * / ( ), ** with a "
        "number, comparisons such as < or == \"text\", and, or, log(x), sqrt(x), abs(x), min(x, y), max(x, y)")


class FormulaError(ValueError):
    pass


def split_formula(text: str) -> tuple[str, str]:
    """``"name = expression"`` as (name, expression)."""
    name, sep, expr = str(text).partition("=")
    name, expr = name.strip().strip("`"), expr.strip()
    if not sep or not name or not expr or expr.startswith("="):
        raise FormulaError(f"{text!r} is not a formula. Write NAME = EXPRESSION, e.g. speed = distance / minutes")
    return name, expr


class Formula:
    """One parsed expression over the columns of a table."""

    def __init__(self, text: str, columns: list[str]) -> None:
        self.text = str(text).strip()
        if len(self.text) > MAX_LENGTH:
            raise FormulaError(f"the formula is longer than {MAX_LENGTH} characters")
        self._names: dict[str, str] = {}  # placeholder -> column
        source = self._with_placeholders(self.text, [str(c) for c in columns])
        try:
            self.tree = ast.parse(source, mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            raise FormulaError(f"cannot read {self.text!r}; {HELP}") from None
        if sum(1 for _ in ast.walk(self.tree)) > MAX_NODES * 2:
            raise FormulaError("the formula is too long")
        self.columns: list[str] = []
        self._check(self.tree)
        if not self.columns:
            raise FormulaError(f"{self.text!r} uses no column")

    # ---- reading -------------------------------------------------------------------------
    def _with_placeholders(self, text: str, columns: list[str]) -> str:
        """Column names may hold spaces, dots or Python keywords, so each becomes a plain word."""
        known = set(columns)

        def take(column: str) -> str:
            for k, c in self._names.items():
                if c == column:
                    return f" {k} "
            k = f"COL{len(self._names)}_"
            self._names[k] = column
            return f" {k} "

        out = []
        plain = sorted((c for c in known if c and not re.fullmatch(r"[\d.]+", c)), key=len, reverse=True)
        names = re.compile("|".join(rf"(?<![\w.]){re.escape(c)}(?!\w)" for c in plain)) if plain else None
        # Text in quotes is a value to compare with; leave it alone
        for i, part in enumerate(re.split(r"(\"[^\"]*\"|'[^']*')", text)):
            if i % 2:
                out.append(part)
                continue
            for j, piece in enumerate(re.split(r"`([^`]*)`", part)):
                if j % 2:
                    if piece not in known:
                        raise FormulaError(f"there is no column {piece!r}")
                    out.append(take(piece))
                elif names is not None:
                    out.append(names.sub(lambda m: m.group(0) if self._is_call(m) else take(m.group(0)), piece))
                else:
                    out.append(piece)
        return "".join(out).strip()

    @staticmethod
    def _is_call(m: re.Match) -> bool:
        return m.group(0) in FUNCTIONS and m.string[m.end():].lstrip().startswith("(")

    def _check(self, node: ast.AST, text_allowed: bool = False) -> None:
        if isinstance(node, ast.Name):
            if node.id not in self._names:
                raise FormulaError(f"there is no column {node.id!r}")
            if self._names[node.id] not in self.columns:
                self.columns.append(self._names[node.id])
        elif isinstance(node, ast.Constant):
            number = isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
            if not number and not (text_allowed and isinstance(node.value, str)):
                raise FormulaError(f"{node.value!r} cannot be used here; {HELP}")
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                p = node.right.operand if isinstance(node.right, ast.UnaryOp) else node.right
                if not (isinstance(p, ast.Constant) and isinstance(p.value, (int, float)) and abs(p.value) <= 4):
                    raise FormulaError("** needs a number up to 4 on its right side")
            elif not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                raise FormulaError(f"unknown operator in {self.text!r}; {HELP}")
            self._check(node.left)
            self._check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            self._check(node.operand)
        elif isinstance(node, ast.BoolOp):
            for v in node.values:
                self._check(v)
        elif isinstance(node, ast.Compare):
            equal = all(isinstance(o, (ast.Eq, ast.NotEq)) for o in node.ops)
            if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                raise FormulaError(f"unknown comparison in {self.text!r}; {HELP}")
            self._check(node.left)
            right = node.comparators[0]
            self._check(right, text_allowed=equal and isinstance(node.left, ast.Name))
        elif isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name not in FUNCTIONS or node.keywords or name in self._names:
                raise FormulaError(f"unknown function in {self.text!r}; {HELP}")
            if len(node.args) != FUNCTIONS[name] and not (name in ("min", "max") and len(node.args) > 2):
                raise FormulaError(f"{name} takes {FUNCTIONS[name]} value(s)")
            for a in node.args:
                self._check(a)
        else:
            raise FormulaError(f"cannot use {self.text!r}; {HELP}")

    # ---- calculating -----------------------------------------------------------------------
    def learn_kinds(self, df: pd.DataFrame) -> dict[str, str]:
        """How each column enters the calculation: "number", "date" (as days since 1970) or
        "text" (only for == and !=)."""
        texts = {self._names[n.left.id] for n in ast.walk(self.tree)
                 if isinstance(n, ast.Compare) and isinstance(n.comparators[0], ast.Constant)
                 and isinstance(n.comparators[0].value, str)}
        return {c: "text" if c in texts else _kind(df[c], c) for c in self.columns}

    def values(self, df: pd.DataFrame, kinds: Optional[dict[str, str]] = None) -> pd.Series:
        kinds = kinds or self.learn_kinds(df)
        data = {k: _read(df[c], kinds[c]) for k, c in self._names.items() if c in self.columns}
        with np.errstate(all="ignore"):
            v = np.asarray(self._value(self.tree, data), dtype="float64")
        v = np.broadcast_to(v, (len(df),)).copy()
        v[~np.isfinite(v)] = np.nan
        return pd.Series(v, index=df.index)

    def _value(self, node: ast.AST, data: dict[str, Any]):
        ev = lambda n: self._value(n, data)  # noqa: E731
        if isinstance(node, ast.Name):
            return data[node.id]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return np.add(a, b)
            if isinstance(node.op, ast.Sub):
                return np.subtract(a, b)
            if isinstance(node.op, ast.Mult):
                return np.multiply(a, b)
            if isinstance(node.op, ast.Div):
                return np.divide(a, b)
            return np.power(np.asarray(a, dtype="float64"), b)
        if isinstance(node, ast.UnaryOp):
            v = np.asarray(ev(node.operand), dtype="float64")
            if isinstance(node.op, ast.Not):
                return np.where(np.isnan(v), np.nan, v == 0)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BoolOp):
            parts = [np.asarray(ev(v), dtype="float64") for v in node.values]
            unknown = np.any([np.isnan(p) for p in np.broadcast_arrays(*parts)], axis=0)
            hits = [p != 0 for p in np.broadcast_arrays(*parts)]
            out = np.all(hits, axis=0) if isinstance(node.op, ast.And) else np.any(hits, axis=0)
            return np.where(unknown, np.nan, out)
        if isinstance(node, ast.Compare):
            a, b, op = ev(node.left), ev(node.comparators[0]), node.ops[0]
            if isinstance(b, str):
                same = np.array([x == b for x in a])
                missing = np.array([x is None for x in a])
                return np.where(missing, np.nan, same if isinstance(op, ast.Eq) else ~same)
            a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
            out = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal,
                   ast.Eq: np.equal, ast.NotEq: np.not_equal}[type(op)](a, b)
            return np.where(np.isnan(a) | np.isnan(b), np.nan, out)
        args = [np.asarray(ev(a), dtype="float64") for a in node.args]
        name = node.func.id
        if name in ("min", "max"):
            out = args[0]
            for a in args[1:]:
                out = np.minimum(out, a) if name == "min" else np.maximum(out, a)
            return out
        return {"log": np.log, "sqrt": np.sqrt, "abs": np.abs}[name](args[0])


def _kind(s: pd.Series, name: str) -> str:
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    known = s.dropna()
    if known.empty or pd.to_numeric(known, errors="coerce").notna().mean() > 0.9:
        return "number"
    from .timeorder import as_time

    sample = known if len(known) <= 2000 else known.sample(2000, random_state=0)
    if set(map(str, sample.unique())) <= {"True", "False"}:
        return "number"
    if np.isfinite(as_time(sample)).mean() > 0.9:
        return "date"
    raise FormulaError(f"{name} holds text, so it can only be compared, e.g. {name} == \"value\"")


def _read(s: pd.Series, kind: str):
    if kind == "text":
        return [None if pd.isna(v) else str(v) for v in s]
    if kind == "date":
        from .timeorder import as_time

        return as_time(s) / 86400.0
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.map(lambda v: {"True": 1.0, "False": 0.0}.get(str(v), v))
    return pd.to_numeric(s, errors="coerce").to_numpy("float64", na_value=np.nan)


def learn_formulas(formulas: dict[str, str], df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Check named formulas against a table. A formula may use the ones before it."""
    out: dict[str, dict[str, Any]] = {}
    table = df.copy(deep=False)
    for name, text in formulas.items():
        if name in table.columns:
            raise FormulaError(f"there is already a column {name!r}")
        f = Formula(text, list(table.columns))
        kinds = f.learn_kinds(table)
        table[name] = f.values(table, kinds)
        out[name] = {"formula": f.text, "columns": f.columns, "kinds": kinds}
    return out


def add_formulas(learned: dict[str, dict[str, Any]], df: pd.DataFrame) -> dict[str, pd.Series]:
    table = df.copy(deep=False)
    out = {}
    for name, rule in learned.items():
        for c in rule["columns"]:
            if c not in table.columns:
                table[c] = np.nan
        f = Formula(rule["formula"], list(table.columns))
        out[name] = table[name] = f.values(table, rule["kinds"])
    return out
