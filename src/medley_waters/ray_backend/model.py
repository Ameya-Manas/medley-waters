"""TrainedModel: what ``train`` returns and what ``serve`` deploys (SPEC T-5)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Optional

import cloudpickle
import numpy as np

from ..core import Estimator, Paradigm

META_FILE = "medley_meta.json"
EXPLAIN_DIR = "explanations"
BACKGROUND_FILE = "background.pkl"
_VERSIONED = ("medley-waters", "ray", "scikit-learn", "xgboost", "lightgbm", "catboost", "numpy", "pandas")


def _versions() -> dict[str, str]:
    out = {}
    for pkg in _VERSIONED:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


@dataclass
class TrainedModel:
    paradigm: Paradigm
    algorithm: str
    estimator: Estimator
    params: dict[str, Any]
    metrics: dict[str, float]
    trials: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_path: Optional[str] = None
    tier: str = "in-memory"
    target: Optional[list[str]] = None  # label column name(s), for prediction output
    id_columns: list[str] = field(default_factory=list)  # SPEC D-8
    validation: Optional[dict[str, Any]] = None  # how metrics were measured (SPEC V-1)
    # Out-of-fold predictions from CV (SPEC V-4): kept in memory for ensembling, saved as oof.npy
    oof: Optional[np.ndarray] = field(default=None, repr=False)
    # SHAP (SPEC X): global importance, and reference rows for explaining new data
    explanation: Optional[dict[str, Any]] = None
    background: Any = field(default=None, repr=False)
    # Tuned decision rule (SPEC K): cutoff / per-label cutoffs / class weights
    decision: Optional[dict[str, Any]] = None
    # Regression target shape, losses tried and the selection metric (SPEC G-5)
    target_profile: Optional[dict[str, Any]] = None
    # Which optional feature groups cross-validation kept (SPEC F-10)
    feature_check: Optional[dict[str, Any]] = None
    # How free-text columns became features, and what the check compared (SPEC N-2)
    text_check: Optional[dict[str, Any]] = None
    versions: dict[str, str] = field(default_factory=_versions)
    recipe: Any = field(default=None, repr=False)  # how to train it again on other rows (AG-9); not saved

    @property
    def key(self) -> str:
        return f"{self.paradigm.value}/{self.algorithm}"

    @property
    def loss(self) -> Optional[str]:
        """Training loss of a regression model, e.g. "tweedie"; for an ensemble the
        members' losses joined with "+" (SPEC G-5)."""
        if self.paradigm != Paradigm.REGRESSION:
            return None
        from ..core import REGISTRY

        names = getattr(self.estimator, "names", None) or [self.algorithm]
        losses = []
        for name in names:
            try:
                loss = REGISTRY.get(self.paradigm, name).loss or None
            except KeyError:
                loss = None
            if loss and loss not in losses:
                losses.append(loss)
        return "+".join(losses) or None

    def predict(self, X) -> np.ndarray:
        if self.decision and self.decision.get("applied"):  # SPEC K-5
            from .threshold import apply_rule

            codes = apply_rule(self.decision, self.estimator.predict_proba(X))
            return self.estimator.target_.inverse(codes)
        return self.estimator.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.estimator.predict_proba(X)

    # ---- explanations (SPEC X) ------------------------------------------------
    def explain(self, X, *, explain_class: Any = None, background: Any = None):
        """Per-row SHAP contributions of every input column (SPEC X-4).

        Returns a DataFrame: shap_base_value plus shap_<column> per input column (and
        shap_class for classifiers), adding up to each row's prediction or probability.
        Uses the reference rows saved at training (train with explain=True); otherwise
        a sample of X itself.
        """
        from .. import explain as ex

        bg = background if background is not None else self.background
        if bg is None:
            bg = ex.take_rows(X, ex.BACKGROUND_ROWS)
        by_column, _ = ex.explain(self.estimator, X, bg)
        return ex.contributions(by_column, getattr(self.estimator, "task", None),
                                self.classes, explain_class)

    def compute_importance(self, X, *, max_rows: Optional[int] = None) -> dict[str, Any]:
        """Global SHAP importance on (a sample of) training features X (SPEC X-5).

        Also keeps a small sample of X as reference rows for explaining later.
        """
        from .. import explain as ex

        self.background = ex.take_rows(X, ex.BACKGROUND_ROWS, seed=0)
        rows = max_rows or (ex.IMPORTANCE_ROWS if ex.likely_exact(self.estimator)
                            else ex.IMPORTANCE_ROWS_SLOW)
        by_column, by_feature = ex.explain(self.estimator, ex.take_rows(X, rows, seed=1),
                                           self.background)
        self.explanation = ex.importance(by_column, by_feature,
                                         getattr(self.estimator, "task", None), self.classes)
        return self.explanation

    def predict_frame(self, df, *, keep: str | list[str] = "all", proba: bool = False,
                      label_sep: str = "|", explain: bool = False, explain_class: Any = None):
        """Predictions as a table ready to save or submit (SPEC L-8).

        keep   "all" (default): every input column, then the prediction column(s)
               "ids": only the id columns; "none"; or a list of column names
               An input column with the target's name is replaced by the prediction.
        The prediction column is named after the training target and holds labels in
        their original type, so e.g. bool targets come back as True/False.
        explain adds SHAP columns after the predictions (SPEC X-4).
        """
        import pandas as pd

        df = df.reset_index(drop=True)
        pred = self.predict(df)
        out = pd.DataFrame(index=df.index)
        target = self.target or []
        if np.ndim(pred) == 2:  # multi-label indicators: one column per label
            for j, c in enumerate(self.classes):
                out[str(c)] = pred[:, j]
        elif pred.dtype == object and len(pred) and isinstance(pred[0], list):
            out[target[0] if len(target) == 1 else "prediction"] = [
                label_sep.join(map(str, p)) for p in pred]
        else:
            out[target[0] if len(target) == 1 else "prediction"] = pred
        if proba:
            P = np.asarray(self.predict_proba(df))
            if P.ndim == 2:
                for j, c in enumerate(self.classes):
                    out[f"proba_{c}"] = P[:, j]
        if explain:
            shap_cols = self.explain(df, explain_class=explain_class)
            out = pd.concat([out, shap_cols.set_index(out.index)], axis=1)
        if keep == "all":
            cols = [c for c in df.columns if c not in out.columns]
        elif keep == "ids":
            cols = [c for c in self.id_columns if c in df.columns]
        elif keep == "none":
            cols = []
        else:
            cols = [c for c in keep if c in df.columns]
        return pd.concat([df[cols], out], axis=1)

    @property
    def classes(self) -> Optional[list]:
        c = self.estimator.classes_
        return None if c is None else np.asarray(c).tolist()

    def info(self) -> dict[str, Any]:
        return _jsonable({
            "algorithm": self.key,
            "tier": self.tier,
            "task": getattr(self.estimator, "task", None),
            "target": self.target,
            "id_columns": self.id_columns,
            "validation": self.validation,
            "ensemble": getattr(self.estimator, "summary", None),
            "threshold": self.decision,
            "loss": self.loss,
            "target_profile": self.target_profile,
            "target_transform": getattr(self.estimator, "target_transform", None)
            or _member_transform(self.estimator),
            "feature_check": self.feature_check,
            "text_features": _text_features(self.estimator),
            "text_check": self.text_check,
            "params": self.params,
            "early_stopping": _early_stopping(self.estimator),
            "metrics": self.metrics,
            "features": self.estimator.feature_names_,
            "schema": self.estimator.schema_,
            "engineered_features": _engineered(self.estimator),
            "explanation": _explanation_summary(self.explanation),
            "classes": self.classes,
            "supports_proba": self.estimator.supports_proba,
            "device_used": self.estimator.device_used_,
            "device_note": self.estimator.device_note_,
            "versions": self.versions,
        })

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        self.estimator.save(directory)
        meta = {**self.info(), "paradigm": self.paradigm.value, "name": self.algorithm,
                "trials": _jsonable(self.trials)}
        (directory / META_FILE).write_text(json.dumps(meta, indent=2))
        if self.oof is not None:
            np.save(directory / "oof.npy", self.oof)
        if self.explanation is not None:
            from ..explain import save_plots

            exp_dir = directory / EXPLAIN_DIR
            exp_dir.mkdir(exist_ok=True)
            (exp_dir / "importance.json").write_text(json.dumps(_jsonable(self.explanation), indent=2))
            import pandas as pd

            pd.DataFrame(self.explanation["by_column"]).rename(columns={"feature": "column"}).to_csv(
                exp_dir / "importance_columns.csv", index=False)
            pd.DataFrame(self.explanation["by_feature"]).to_csv(
                exp_dir / "importance_features.csv", index=False)
            save_plots(self.explanation, exp_dir)
        if self.background is not None:
            (directory / EXPLAIN_DIR).mkdir(exist_ok=True)
            with open(directory / EXPLAIN_DIR / BACKGROUND_FILE, "wb") as f:
                cloudpickle.dump(self.background, f)
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "TrainedModel":
        directory = Path(directory)
        meta = json.loads((directory / META_FILE).read_text())
        exp_dir = directory / EXPLAIN_DIR
        explanation = background = None
        if (exp_dir / "importance.json").exists():
            explanation = json.loads((exp_dir / "importance.json").read_text())
        if (exp_dir / BACKGROUND_FILE).exists():
            with open(exp_dir / BACKGROUND_FILE, "rb") as f:
                background = cloudpickle.load(f)
        return cls(
            paradigm=Paradigm.parse(meta["paradigm"]), algorithm=meta["name"],
            estimator=Estimator.load(directory), params=meta["params"],
            metrics=meta["metrics"], trials=meta.get("trials", []),
            checkpoint_path=str(directory), tier=meta.get("tier", "in-memory"),
            target=meta.get("target"), id_columns=meta.get("id_columns") or [],
            validation=meta.get("validation"),
            oof=np.load(directory / "oof.npy") if (directory / "oof.npy").exists() else None,
            explanation=explanation, background=background, decision=meta.get("threshold"),
            target_profile=meta.get("target_profile"), feature_check=meta.get("feature_check"),
            text_check=meta.get("text_check"), versions=meta.get("versions", {}),
        )


def _early_stopping(est) -> Any:
    """SPEC B-1: rounds chosen by early stopping; a list for fold averages and ensembles."""
    members = getattr(est, "members", None)
    if members is not None:
        parts = [_early_stopping(m) for m in members]
        return parts if any(p is not None for p in parts) else None
    return getattr(est, "early_stopping_info_", None)


def _member_transform(est) -> Optional[str]:
    members = getattr(est, "members", None)
    return getattr(members[0], "target_transform", None) if members else None


def _engineered(est) -> Optional[dict[str, Any]]:
    members = getattr(est, "members", None)
    builder = getattr(members[0] if members else est, "builder_", None)
    return builder.describe() if builder is not None else None


def _explanation_summary(exp: Optional[dict[str, Any]], top: int = 10) -> Optional[dict[str, Any]]:
    if not exp:
        return None
    out = {k: v for k, v in exp.items() if k not in ("by_column", "by_feature")}
    out["top_columns"] = exp["by_column"][:top]
    return out


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def _text_features(est) -> Optional[dict[str, Any]]:
    """SPEC N-5: how text columns are represented, e.g. {"features": "both", "model": ...}.
    None when the model has no free-text column."""
    members = getattr(est, "members", None)
    if members:
        parts = [p for p in (_text_features(m) for m in members) if p]
        return parts[0] if parts and all(p == parts[0] for p in parts) else (parts or None)
    lm = getattr(est, "language_model", None)
    if lm:
        return {"features": "fine-tuned language model", "model": lm}
    schema = getattr(est, "schema_", None) or {}
    if "text" not in schema.values():
        return None
    tf = getattr(est, "text_features", "tfidf")
    out = {"features": tf}
    if tf in ("embeddings", "both"):
        out["model"] = getattr(est, "embedding_model", None)
    return out
