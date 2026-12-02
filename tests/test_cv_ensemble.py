"""Acceptance tests for SPEC sections V (validation) and E (ensembling)."""
import numpy as np
import pandas as pd
import pytest
import ray
from sklearn.datasets import load_diabetes, make_classification, make_multilabel_classification

import medley_waters as mw
from medley_waters.core import Paradigm
from medley_waters.ray_backend.validation import make_splits, resolve_cv


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


# ---- V-1 / V-2 -----------------------------------------------------------------
def test_v1_auto_scheme_by_size():
    assert resolve_cv("auto", 1_000) == 5
    assert resolve_cv("auto", 60_000) == 0
    assert resolve_cv(3, 60_000) == 3
    with pytest.raises(ValueError):
        resolve_cv(1, 100)


def test_v2_stratified_and_grouped_folds():
    y = np.array([0] * 90 + [1] * 10)
    for _, va in make_splits(Paradigm.CLASSIFICATION, y, 5):
        assert y[va].sum() == 2  # stratified: 2 positives per fold
    groups = np.repeat(np.arange(20), 5)
    for tr, va in make_splits(Paradigm.CLASSIFICATION, y, 5, groups=groups):
        assert not set(groups[tr]) & set(groups[va])  # no group straddles folds


# ---- V-3 / V-4 metrics and out-of-fold predictions --------------------------------
def test_v3_cv_reports_mean_and_spread_and_oof():
    X, y = make_classification(n_samples=300, n_classes=3, n_informative=5, random_state=0)
    m = mw.train("classification", "logistic_regression", X, y, cv=4)
    assert m.validation == {"scheme": "cv", "folds": 4, "grouped": False}
    assert {"accuracy", "accuracy_std"} <= set(m.metrics)
    assert m.oof.shape == (300, 3)
    np.testing.assert_allclose(m.oof.sum(axis=1), 1, atol=1e-6)


def test_v1_cv_zero_is_holdout():
    X, y = make_classification(n_samples=200, random_state=0)
    m = mw.train("classification", "logistic_regression", X, y, cv=0)
    assert m.validation["scheme"] == "holdout" and m.oof is None
    assert "accuracy_std" not in m.metrics


def test_v2_groups_column():
    X, y = make_classification(n_samples=200, random_state=1)
    df = pd.DataFrame(X).rename(columns=str)
    df["family"] = np.repeat(np.arange(40), 5)
    m = mw.train("classification", "lightgbm", df, y, cv=5, groups="family")
    assert m.validation["grouped"] is True


# ---- E ensembling -------------------------------------------------------------------
def test_e_regression_auto_train_with_ensemble_saves_and_loads(tmp_path):
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    model, board = mw.auto_train("regression", X, y, ensemble=True)
    assert any(str(a).startswith("ensemble") for a in board["algorithm"])
    model.save(tmp_path / "m")
    loaded = mw.load(tmp_path / "m")
    np.testing.assert_allclose(loaded.predict(X.head(20)), model.predict(X.head(20)))
    if model.algorithm == "ensemble":
        assert loaded.info()["ensemble"]["method"] in {"average", "weighted", "stack"}


def test_e_classification_ensemble_object(tmp_path):
    from medley_waters.core.targets import TargetEncoder
    from medley_waters.ray_backend.ensemble import build_ensemble

    X, y = make_classification(n_samples=400, n_informative=6, random_state=3)
    labels = np.where(y == 1, "yes", "no")
    members = [mw.train("classification", a, X, labels, cv=5, refit=False)
               for a in ("logistic_regression", "random_forest", "lightgbm")]
    result = build_ensemble(Paradigm.CLASSIFICATION, members, X, labels, metric="f1_macro",
                            build_opts={"device": "cpu", "column_types": None})
    if result is None:
        pytest.skip("greedy search settled on a single model")
    ens, choice = result
    assert set(ens.predict(X[:10])) <= {"yes", "no"}
    assert ens.predict_proba(X[:10]).shape == (10, 2)
    assert ens.metrics["f1_macro"] == pytest.approx(choice["scores"]["f1_macro"])


def test_e_multilabel_ensemble():
    X, Y = make_multilabel_classification(n_samples=300, n_classes=3, random_state=0)
    model, board = mw.auto_train("classification", X, Y, candidates=["logistic_regression", "random_forest"])
    assert model.predict(X[:5]).shape == (5, 3)


def test_e_no_ensemble_flag():
    X, y = load_diabetes(return_X_y=True)
    model, board = mw.auto_train("regression", X, y, ensemble=False, candidates=["ridge", "lightgbm"])
    assert model.algorithm in {"ridge", "lightgbm"}
    assert not any(str(a).startswith("ensemble") for a in board["algorithm"])
