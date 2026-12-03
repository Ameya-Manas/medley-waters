"""SHAP explanations (SPEC X-1 .. X-8). Off by default; needs the optional ``shap`` package.

Every model is explained in the units of its own output, the same for all algorithms,
so ensembles can combine their members' explanations:

    regression      the prediction, in target units
    classification  the predicted probability of each class (each label for multi-label)

For every row, base value + the sum of the contributions equals the model's
prediction (X-2). How each model is explained:

    tree models (XGBoost, LightGBM, CatBoost, forests, HistGB)  exact TreeSHAP
    linear models (logistic, ridge, elastic net)                  exact LinearSHAP
    anything else (SVM, MLP, native multi-label models)           permutation SHAP over
                                                                  input columns, against a
                                                                  small background sample

TreeSHAP and LinearSHAP explain log-odds for most classifiers. Those values are moved
to probability units (scaled per row so they add up exactly to the probability).

Values are computed on the model's internal features (one-hot columns, TF-IDF terms,
split parts, id-group features) and summed back to the columns the user gave (X-3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

BACKGROUND_ROWS = 100      # reference rows kept in the model for explaining later
AGNOSTIC_BACKGROUND = 25   # reference rows used by permutation SHAP (cost grows with it)
PERMUTATIONS = 10          # antithetic permutations per row for permutation SHAP
IMPORTANCE_ROWS = 2000     # rows explained for global importance (exact explainers)
IMPORTANCE_ROWS_SLOW = 200  # ... and for permutation SHAP
CELLS = 20_000_000         # floats per working array, to bound memory
PROBE_ROWS = 200
TOL = 1e-3
PREFIX = "shap_"
BASE_COLUMN = "shap_base_value"
CLASS_COLUMN = "shap_class"

_TREE_MODULES = ("xgboost", "lightgbm", "catboost", "sklearn.ensemble", "sklearn.tree")
_LINEAR_MODULES = ("sklearn.linear_model",)


def require_shap():
    try:
        import shap
    except ImportError as exc:
        import sys

        # Show the real reason: "not installed" and "installed but fails to import" (a
        # broken or mismatched dependency, a different Python) need different fixes.
        raise ImportError(
            'SHAP explanations need the shap package: pip install "medley-waters[explain]". '
            f"Importing it failed with {type(exc).__name__}: {exc}. "
            f"This Python is {sys.executable}; if shap is installed, install it for this one: "
            f'"{sys.executable}" -m pip install shap') from exc
    return shap


@dataclass
class Attribution:
    """Contributions of features to the model output, plus the base value."""

    values: np.ndarray  # (rows, features, outputs)
    base: np.ndarray    # (outputs,)
    features: list[str]
    method: str

    @property
    def output(self) -> np.ndarray:
        """What the contributions add up to: the model's prediction, (rows, outputs)."""
        return self.base + self.values.sum(axis=1)

    def grouped(self, source: dict[str, str]) -> "Attribution":
        """Sum features that share a source column (SPEC X-3)."""
        cols = list(dict.fromkeys(source.get(f, f) for f in self.features))
        index = {c: i for i, c in enumerate(cols)}
        out = np.zeros((self.values.shape[0], len(cols), self.values.shape[2]))
        for j, f in enumerate(self.features):
            out[:, index[source.get(f, f)]] += self.values[:, j]
        return Attribution(out, self.base, cols, self.method)

    def aligned(self, features: list[str]) -> np.ndarray:
        index = {f: i for i, f in enumerate(self.features)}
        out = np.zeros((self.values.shape[0], len(features), self.values.shape[2]))
        for j, f in enumerate(features):
            if f in index:
                out[:, j] = self.values[:, index[f]]
        return out


# ---- sampling ------------------------------------------------------------------
def n_rows(X) -> int:
    return X.shape[0] if hasattr(X, "shape") else len(X)


def take_rows(X, n: int, seed: int = 0):
    """At most n rows of X, in their original order."""
    total = n_rows(X)
    if total <= n:
        return X
    idx = np.sort(np.random.default_rng(seed).choice(total, n, replace=False))
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[idx].reset_index(drop=True)
    if sp.issparse(X) or isinstance(X, np.ndarray):
        return X[idx]
    return [X[i] for i in idx]


# ---- which model, which output ------------------------------------------------------
class _Target:
    """A fitted model and its output in explanation units: (rows, outputs)."""

    def __init__(self, model, task: str, n_classes: int, booster: bool = False,
                 log_target: bool = False) -> None:
        self.model, self.task, self.n_classes, self.booster = model, task, n_classes, booster
        self.log_target = log_target  # model trained on log1p(y) (SPEC Y): output expm1

    def frame(self, Xt):
        if self.booster:  # Ray Train XGBoost: the booster knows its features as f0, f1, ...
            Xt = np.asarray(Xt.toarray() if sp.issparse(Xt) else Xt, dtype="float32")
            return pd.DataFrame(Xt, columns=[f"f{i}" for i in range(Xt.shape[1])])
        return Xt

    def output(self, Xt) -> np.ndarray:
        m = self.model
        if self.booster:
            import xgboost as xgb

            s = m.predict(xgb.DMatrix(self.frame(Xt)))
            if self.task == "regression":
                return s.reshape(-1, 1).astype(float)
            return s.astype(float) if s.ndim == 2 else np.column_stack([1 - s, s])
        if self.task == "regression":
            out = np.asarray(m.predict(Xt), dtype=float).reshape(-1, 1)
            return np.expm1(out) if self.log_target else out
        if hasattr(m, "predict_proba"):
            P = m.predict_proba(Xt)
            if isinstance(P, list):  # one (rows, 2) array per label
                P = np.column_stack([p[:, -1] if p.ndim == 2 else p for p in P])
            return np.asarray(P, dtype=float)
        pred = np.asarray(m.predict(Xt))
        if self.task == "multilabel":
            return pred.reshape(len(pred), -1).astype(float)
        return np.eye(self.n_classes)[pred.astype(int).ravel()]


def _targets(est) -> list[tuple[_Target, Optional[int]]]:
    """The model(s) to explain. Multi-label models without native support are one
    binary model per label: (target, label index)."""
    task = est.task
    booster = getattr(est, "booster_", None)
    if booster is not None:
        n = len(est.classes_) if est.classes_ is not None else 1
        return [(_Target(booster, task, n, booster=True), None)]
    model = est.model_
    if task == "multilabel" and type(model).__name__ == "MultiOutputClassifier":
        return [(_Target(m, "binary", 2), j) for j, m in enumerate(model.estimators_)]
    return [(_Target(model, task, len(est.classes_) if est.classes_ is not None else 1,
                     log_target=bool(getattr(est, "log_target", False))), None)]


def likely_exact(est) -> bool:
    """True when the model gets the fast exact explainers (used to size samples)."""
    members = getattr(est, "members", None)
    if members is not None:
        return all(likely_exact(m) for m in members)
    if getattr(est, "booster_", None) is not None:
        return True
    model = getattr(est, "model_", None)
    if est.task == "multilabel":
        if type(model).__name__ != "MultiOutputClassifier":
            return False
        model = model.estimators_[0]
    return type(model).__module__.startswith(_TREE_MODULES + _LINEAR_MODULES)


# ---- internal feature -> input column ----------------------------------------------
def _block_sources(name: str, pipe, cols: list[str], width: int) -> list[str]:
    if len(cols) == 1:
        return cols * width
    if name == "datetime" and width % len(cols) == 0:
        k = width // len(cols)
        return [c for c in cols for _ in range(k)]
    try:
        names = [str(n) for n in pipe.get_feature_names_out(cols)]
    except Exception:
        names = None
    if names is not None and len(names) == width:
        longest_first = sorted(cols, key=len, reverse=True)
        out = []
        for n in names:
            if n in cols:
                out.append(n)
            elif n.startswith("missingindicator_") and n[len("missingindicator_"):] in cols:
                out.append(n[len("missingindicator_"):])
            else:  # one-hot "col_value"
                out.append(next((c for c in longest_first if n.startswith(c + "_")), " + ".join(cols)))
        return out
    if width == len(cols):
        return cols
    return [" + ".join(cols)] * width


def internal_sources(est, width: int) -> list[str]:
    """For each column the model sees, the engineered feature it came from."""
    prep = getattr(est, "prep_", None)
    engineered = [str(c) for c in (est.schema_ or {})]
    if prep is None:
        return engineered if len(engineered) == width else [f"x{i}" for i in range(width)]
    out: list[Optional[str]] = [None] * width
    for name, pipe, cols in prep.transformers_:
        if name == "remainder" or name not in prep.output_indices_:
            continue
        sl = prep.output_indices_[name]
        if sl.stop > sl.start:
            out[sl] = _block_sources(name, pipe, [str(c) for c in cols], sl.stop - sl.start)
    return [o if o is not None else "unknown" for o in out]


def column_sources(est) -> dict[str, str]:
    """Engineered feature -> the input column it was derived from."""
    members = getattr(est, "members", None)
    if members is not None:
        out: dict[str, str] = {}
        for m in members:
            out.update(column_sources(m))
        return out
    builder = getattr(est, "builder_", None)
    return {str(f): (builder.source(str(f)) if builder is not None else str(f))
            for f in (est.schema_ or {})}


# ---- links between log-odds and probability ---------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def _close(a, b) -> bool:
    return a.shape == b.shape and np.allclose(a, b, atol=TOL, rtol=TOL)


def _link(f: np.ndarray, P: np.ndarray, task: str) -> Optional[str]:
    """How explainer output f relates to the model output P: identity, logit or softmax."""
    if _close(f, P):
        return "identity"
    if task == "regression":  # a log-link loss (Tweedie, SPEC G-2) explains log(prediction)
        if _close(np.exp(np.clip(f, -700, 700)), P):
            return "log"
        # a log target (SPEC Y) explains log(1 + prediction)
        return "log1p" if _close(np.expm1(np.clip(f, -700, 700)), P) else None
    if P.shape[1] == 2 and _close(_sigmoid(f[:, -1]), P[:, 1]):
        return "logit"
    if f.shape[1] == P.shape[1] and _close(_softmax(f), P):
        return "softmax"
    return None


def to_probability(v: np.ndarray, base: np.ndarray, link: str,
                   output: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """Move log-odds (or log) contributions to probability (or target) units, keeping
    exact additivity. ``output``: the model's own predictions, used by the log link so
    rows add up to them exactly (XGBoost predicts in float32)."""
    if link == "identity":
        return v, base
    if link in ("log", "log1p"):  # same secant scaling as logit, into target units
        vm, m0 = v[:, :, 0], float(base[0])
        dm = vm.sum(axis=1)
        inv = np.exp if link == "log" else np.expm1
        p, p0 = inv(m0 + dm), inv(m0)
        if output is not None:
            p = np.asarray(output, dtype=float).ravel()
        safe = np.where(np.abs(dm) > 1e-9, dm, 1.0)
        ratio = np.where(np.abs(dm) > 1e-9, (p - p0) / safe, p + (link == "log1p"))
        return (vm * ratio[:, None])[:, :, None], np.array([p0])
    if link == "logit":
        vm, m0 = v[:, :, -1], float(base[-1])
        dm = vm.sum(axis=1)
        p, p0 = _sigmoid(m0 + dm), _sigmoid(m0)
        safe = np.where(np.abs(dm) > 1e-9, dm, 1.0)
        ratio = np.where(np.abs(dm) > 1e-9, (p - p0) / safe, p * (1 - p))
        v1 = vm * ratio[:, None]
        return np.stack([-v1, v1], axis=-1), np.array([1 - p0, p0])
    # softmax: a secant (mid-point) Jacobian spreads each feature's margin change over the
    # class probabilities, then each class is scaled so the row adds up exactly.
    m0 = base
    p, p0 = _softmax(m0 + v.sum(axis=1)), _softmax(m0[None, :])[0]
    mid = (p + p0) / 2
    lin = mid[:, None, :] * (v - (v * mid[:, None, :]).sum(axis=-1, keepdims=True))
    total, dp = lin.sum(axis=1), p - p0
    safe = np.where(np.abs(total) > 1e-12, total, 1.0)
    vp = lin * np.where(np.abs(total) > 1e-12, dp / safe, 1.0)[:, None, :]
    vp += ((dp - vp.sum(axis=1)) / v.shape[1])[:, None, :]  # leftover only in degenerate rows
    return vp, p0


# ---- explainers -----------------------------------------------------------------
def _dense(M) -> np.ndarray:
    return np.asarray(M.toarray() if sp.issparse(M) else M, dtype=float)


def _group_matrix(gid: np.ndarray, G: int):
    return sp.csr_matrix((np.ones(len(gid)), (np.arange(len(gid)), gid)), shape=(len(gid), G))


def _grouped(v: np.ndarray, M) -> np.ndarray:
    """(rows, internal, outputs) -> (rows, groups, outputs)."""
    r, d, k = v.shape
    flat = v.transpose(0, 2, 1).reshape(-1, d)
    return np.asarray((M.T @ flat.T).T).reshape(r, k, -1).transpose(0, 2, 1)


def _exact(target: _Target, Bt):
    if target.task == "multilabel":
        return None
    shap = require_shap()
    module = type(target.model).__module__
    try:
        if target.booster:  # XGBoost's own TreeSHAP matches its predictions exactly
            return "TreeSHAP", _BoosterContribs(target.model)
        if module.startswith(_TREE_MODULES):
            return "TreeSHAP", shap.TreeExplainer(target.model)
        if module.startswith(_LINEAR_MODULES):
            return "LinearSHAP", shap.LinearExplainer(target.model, Bt)
    except Exception:
        return None
    return None


class _BoosterContribs:
    """xgboost.Booster.predict(pred_contribs=True) behind the shap explainer interface."""

    def __init__(self, booster) -> None:
        self.booster = booster
        self.expected_value = 0.0

    def shap_values(self, X, check_additivity: bool = False):
        import xgboost as xgb

        c = self.booster.predict(xgb.DMatrix(X), pred_contribs=True)
        if c.ndim == 3:  # (rows, classes, features + bias)
            self.expected_value = c[0, :, -1]
            return c[:, :, :-1].transpose(0, 2, 1)
        self.expected_value = float(c[0, -1])
        return c[:, :-1]


def _raw(kind: str, explainer, X) -> tuple[np.ndarray, np.ndarray]:
    if kind == "TreeSHAP":
        v = explainer.shap_values(X, check_additivity=False)
    else:
        v = explainer.shap_values(X)
    if isinstance(v, list):
        v = np.stack([np.asarray(a) for a in v], axis=-1)
    v = np.asarray(v, dtype=float)
    if v.ndim == 2:
        v = v[:, :, None]
    return v, np.ravel(np.asarray(explainer.expected_value, dtype=float))


def _explain_exact(target: _Target, Xt, Bt, M, G: int):
    found = _exact(target, Bt)
    if found is None:
        return None
    kind, explainer = found
    n, d = Xt.shape
    tree_dense = kind == "TreeSHAP" and sp.issparse(Xt)
    try:
        probe = Xt[:min(PROBE_ROWS, n)]
        v, base = _raw(kind, explainer, target.frame(_dense(probe) if tree_dense else probe))
        link = _link(base + v.sum(axis=1), target.output(probe), target.task)
        if link is None:
            return None
        step = max(1, CELLS // max(1, d * v.shape[2]))
        parts, out_base = [], None
        for i in range(0, n, step):
            chunk = Xt[i:i + step]
            v, base = _raw(kind, explainer, target.frame(_dense(chunk) if tree_dense else chunk))
            out = target.output(chunk) if link in ("log", "log1p") else None
            v, out_base = to_probability(_grouped(v, M), base, link, out)
            parts.append(v)
        return np.concatenate(parts), out_base, kind
    except Exception:
        return None


def _explain_permutation(target: _Target, Xt, Bt, groups: list[np.ndarray], seed: int = 0):
    """Permutation SHAP over groups of internal columns (one group per input feature).

    For each row and permutation, the groups are switched one at a time from background
    rows to the row's own values; each step's change in the averaged output is that
    group's contribution. Antithetic pairs (a permutation and its reverse) cut the noise.
    The contributions of every permutation add up exactly to output(row) - base.
    """
    rng = np.random.default_rng(seed)
    sparse_input = sp.issparse(Xt)
    B = _dense(take_rows(Bt, AGNOSTIC_BACKGROUND, seed))
    b, d = B.shape
    G = len(groups)

    def out(A):
        return target.output(target.frame(sp.csr_matrix(A) if sparse_input else A))

    base = out(B).mean(axis=0)
    K = base.shape[0]
    n = Xt.shape[0]
    n_perm = 1 if G == 1 else PERMUTATIONS
    perms = []
    for _ in range(n):
        ps = []
        for _ in range((n_perm + 1) // 2):
            p = rng.permutation(G)
            ps += [p, p[::-1]]
        perms.append(ps[:n_perm])
    values = np.zeros((n, G, K))
    pairs = [(i, j) for i in range(n) for j in range(n_perm)]
    per_batch = max(1, CELLS // ((G + 1) * b * d))
    for s in range(0, len(pairs), per_batch):
        batch = pairs[s:s + per_batch]
        rows = {i: _dense(Xt[i:i + 1])[0] for i in {i for i, _ in batch}}
        state = np.broadcast_to(B, (len(batch), G + 1, b, d)).copy()
        for k, (i, j) in enumerate(batch):
            x, s_k = rows[i], state[k]
            for t, g in enumerate(perms[i][j]):
                cols = groups[g]
                s_k[t + 1:, :, cols] = x[cols]
        o = out(state.reshape(-1, d)).reshape(len(batch), G + 1, b, K).mean(axis=2)
        steps = o[:, 1:] - o[:, :-1]
        for k, (i, j) in enumerate(batch):
            values[i, perms[i][j]] += steps[k] / n_perm
    return values, base, "permutation SHAP"


def _explain_single(est, X, background) -> Attribution:
    """Engineered-feature level attribution for one fitted SklearnStyleEstimator."""
    require_shap()
    Xt, Bt = est._transform(X), est._transform(background)
    if not sp.issparse(Xt):
        Xt, Bt = np.asarray(Xt, dtype=float), np.asarray(Bt, dtype=float)
    sources = internal_sources(est, Xt.shape[1])
    features = list(dict.fromkeys(sources))
    position = {f: i for i, f in enumerate(features)}
    gid = np.array([position[s] for s in sources])
    G = len(features)
    M = _group_matrix(gid, G)
    groups = [np.where(gid == g)[0] for g in range(G)]

    parts, bases, methods = [], [], []
    for target, label in _targets(est):
        found = _explain_exact(target, Xt, Bt, M, G)
        v, base, method = found if found is not None else _explain_permutation(target, Xt, Bt, groups)
        if label is not None:  # one binary model per label: keep P(label)
            v, base = v[:, :, 1:], base[1:]
        parts.append(v)
        bases.append(base)
        methods.append(method)
    return Attribution(np.concatenate(parts, axis=2), np.concatenate(bases), features,
                       " + ".join(dict.fromkeys(methods)))


def _explain_ensemble(est, X, background) -> Attribution:
    """SPEC X-6: an ensemble is the weighted combination of its members' explanations."""
    parts = [explain_features(m, X, background) for m in est.members]
    features = list(dict.fromkeys(f for a in parts for f in a.features))
    values = [a.aligned(features) for a in parts]
    method = f"{est.method} of " + ", ".join(f"{n} ({a.method})" for n, a in zip(est.names, parts))
    if est.method in ("average", "weighted"):
        w = np.asarray(est.weights, dtype=float)
        return Attribution(np.tensordot(w, np.stack(values), axes=1),
                           np.tensordot(w, np.stack([a.base for a in parts]), axes=1), features, method)
    meta = est.meta  # stacking: a linear meta-model over the members' outputs
    if est.task == "regression":
        coef = np.ravel(meta.coef_)
        v = sum(c * x for c, x in zip(coef, values))
        base = float(np.ravel(meta.intercept_)[0]) + sum(c * a.base for c, a in zip(coef, parts))
        return Attribution(v, np.atleast_1d(base), features, method)
    take = (lambda x: x[..., 1:]) if est.task == "binary" else (lambda x: x)
    Zv = np.concatenate([take(x) for x in values], axis=2)
    Z0 = np.concatenate([take(a.base) for a in parts])
    coef, intercept = np.atleast_2d(meta.coef_), np.ravel(meta.intercept_)
    vm = Zv @ coef.T
    m0 = intercept + coef @ Z0
    v, base = to_probability(vm, m0, "logit" if est.task == "binary" else "softmax")
    return Attribution(v, base, features, method)


def explain_features(est, X, background) -> Attribution:
    """Contributions per engineered feature (split parts, id-group features, columns)."""
    if getattr(est, "members", None) is not None:
        return _explain_ensemble(est, X, background)
    return _explain_single(est, X, background)


def explain(est, X, background) -> tuple[Attribution, Attribution]:
    """(per input column, per engineered feature)."""
    features = explain_features(est, X, background)
    by_column = features.grouped(column_sources(est))
    order = {c: i for i, c in enumerate(est.feature_names_ or [])}  # the user's column order
    keep = sorted(range(len(by_column.features)), key=lambda j: order.get(by_column.features[j], len(order) + j))
    by_column = Attribution(by_column.values[:, keep], by_column.base,
                            [by_column.features[j] for j in keep], by_column.method)
    return by_column, features


# ---- presenting -------------------------------------------------------------------
def _key(c):
    return c.item() if hasattr(c, "item") else c


def _class_index(classes: list, wanted) -> int:
    for i, c in enumerate(classes):
        if str(_key(c)) == str(wanted):
            return i
    raise ValueError(f"Class {wanted!r} is not one of the model's classes: {[_key(c) for c in classes]}")


def contributions(attr: Attribution, task: Optional[str], classes: Optional[list],
                  explain_class: Any = None) -> pd.DataFrame:
    """Per-row table: shap_base_value, then shap_<column> for every input column (SPEC X-4).

    regression  the prediction
    binary      P(second class), e.g. P(True); shap_class names it
    multiclass  P(predicted class) per row, or P(explain_class)
    multilabel  P(label) for every label (shap_<label>__...), or only explain_class
    """
    cols = attr.features
    n = attr.values.shape[0]
    if task == "regression" or not classes:
        df = pd.DataFrame(attr.values[:, :, 0], columns=[PREFIX + c for c in cols])
        df.insert(0, BASE_COLUMN, attr.base[0])
        return df
    classes = [_key(c) for c in classes]
    if task == "multilabel" and explain_class is None:
        frames = []
        for j, label in enumerate(classes):
            f = pd.DataFrame(attr.values[:, :, j], columns=[f"{PREFIX}{label}__{c}" for c in cols])
            f.insert(0, f"{PREFIX}{label}__base_value", attr.base[j])
            frames.append(f)
        return pd.concat(frames, axis=1)
    if explain_class is not None:
        idx = np.full(n, _class_index(classes, explain_class))
    elif task == "binary":
        idx = np.full(n, len(classes) - 1)
    else:
        idx = attr.output.argmax(axis=1)
    rows = np.arange(n)
    df = pd.DataFrame(attr.values[rows, :, idx], columns=[PREFIX + c for c in cols])
    df.insert(0, BASE_COLUMN, attr.base[idx])
    df.insert(0, CLASS_COLUMN, [classes[i] for i in idx])
    return df


def _ranking(attr: Attribution, task: Optional[str]) -> list[dict[str, Any]]:
    v = np.abs(attr.values)
    if task == "binary":
        v = v[:, :, -1:]
    mean = v.mean(axis=(0, 2))
    total = float(mean.sum()) or 1.0
    order = np.argsort(-mean, kind="stable")
    return [{"feature": attr.features[i], "mean_abs_shap": round(float(mean[i]), 6),
             "share": round(float(mean[i]) / total, 4)} for i in order]


def importance(by_column: Attribution, by_feature: Attribution, task: Optional[str],
               classes: Optional[list] = None) -> dict[str, Any]:
    """Global importance: mean |SHAP| per input column and per engineered feature (X-5)."""
    out: dict[str, Any] = {
        "units": "target" if task == "regression" else "probability",
        "rows": int(by_column.values.shape[0]),
        "method": by_column.method,
        "by_column": _ranking(by_column, task),
        "by_feature": _ranking(by_feature, task),
    }
    if task == "binary" and classes:
        out["explained_class"] = _key(classes[-1])
    return out


def save_plots(imp: dict[str, Any], directory, top: int = 20) -> list[str]:
    """Bar charts of mean |SHAP| (needs matplotlib; skipped quietly without it)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    from pathlib import Path

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    units = "probability" if imp["units"] == "probability" else "target units"
    written = []
    for key, title, name in (("by_column", "Input columns", "importance_columns.png"),
                             ("by_feature", "Engineered features", "importance_features.png")):
        rows = imp[key][:top][::-1]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(rows) + 1.3), dpi=150)
        values = [r["mean_abs_shap"] for r in rows]
        ax.barh([r["feature"] for r in rows], values, color="#257de0", height=0.6)
        for y, v in list(enumerate(values))[-3:]:  # label the top three; the CSV has the rest
            ax.text(v, y, f"  {v:.3g}", va="center", fontsize=8, color="#191919")
        ax.set_xlabel(f"mean |SHAP value| ({units})", color="#666666", fontsize=9)
        ax.set_title(f"{title}: what drives the predictions", loc="left", fontsize=11, color="#191919")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(axis="y", length=0, labelcolor="#191919", labelsize=9)
        ax.tick_params(axis="x", colors="#666666", labelsize=8)
        ax.grid(axis="x", color="#ededed", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.margins(x=0.12)
        fig.tight_layout()
        fig.savefig(directory / name)
        plt.close(fig)
        written.append(str(directory / name))
    return written
