"""Gradient-boosted trees (SPEC B), fold-model averaging (V-6) and guided search (T-7)."""
import numpy as np
import pandas as pd
import pytest
import ray

import medley_waters as mw
from medley_waters.algorithms.boosting import inner_split, patience
from medley_waters.core import REGISTRY, Paradigm
from medley_waters.ray_backend.auto import SHORTLIST
from medley_waters.ray_backend.ensemble import FoldBagEstimator
from medley_waters.ray_backend.train import TuneOptions, make_search_alg, seed_point

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("catboost")


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "a": rng.normal(size=n), "b": rng.normal(size=n),
        "city": rng.choice(list("ABCDEFGH"), n),
        "tier": rng.choice(["low", "high", None], n),
    })
    y_cls = ((df.a + df.city.isin(list("ABC")) * 1.5 + rng.normal(scale=0.5, size=n)) > 0.7).astype(int)
    y_reg = df.a * 2 + df.city.map({c: i for i, c in enumerate("ABCDEFGH")}) + rng.normal(size=n)
    return df, y_cls, y_reg


# ---- B-1 early stopping ------------------------------------------------------------
@pytest.mark.parametrize("algorithm", ["lightgbm", "xgboost", "catboost"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_early_stopping_picks_rounds_and_refits(task, algorithm):
    df, y_cls, y_reg = _data()
    y = y_cls if task == "classification" else y_reg
    spec = REGISTRY.get(task, algorithm)
    est = spec.build().fit(df, y)
    info = est.early_stopping_info_
    assert est.best_rounds_ == info["best_rounds"] >= 1
    expected = int(len(df) * 0.2)  # 20% below 2,000 rows (rounded down per class)
    assert expected - 2 <= info["held_out_rows"] <= expected
    assert info["refit"] and info["final_rounds"] >= info["best_rounds"]
    assert info["best_rounds"] < est.max_rounds  # it stopped early
    rounds = "iterations" if algorithm == "catboost" else "n_estimators"
    params = est.model_.get_params()
    assert params[rounds] == info["final_rounds"]
    assert len(est.predict(df.head(10))) == 10


def test_early_stopping_can_be_turned_off():
    df, y, _ = _data()
    est = REGISTRY.get("classification", "lightgbm").build({"early_stopping": False}).fit(df, y)
    assert est.best_rounds_ is None
    assert est.model_.get_params()["n_estimators"] == 400
    assert "early_stopping" not in est.model_.get_params()


def test_tiny_data_keeps_fixed_rounds():
    df, y, _ = _data(n=100)
    est = REGISTRY.get("classification", "xgboost").build().fit(df, y)
    assert est.best_rounds_ is None  # 20 held-out rows are too few (B-1)


def test_one_model_per_label_skips_early_stopping_native_multilabel_uses_it():
    df, y, _ = _data()
    Y = pd.DataFrame({"l1": y, "l2": (df.b > 0).astype(int)})
    wrapped = REGISTRY.get("classification", "lightgbm").build().fit(df, Y)
    assert wrapped.best_rounds_ is None
    native = REGISTRY.get("classification", "xgboost").build().fit(df, Y)
    assert native.best_rounds_ is not None
    assert native.predict_proba(df.head(4)).shape == (4, 2)


def test_inner_split_keeps_every_class_in_training():
    y = np.array([0] * 300 + [1] * 50 + [2])  # class 2 has a single row
    tr, va = inner_split(y, "multiclass")
    assert set(y[tr]) == {0, 1, 2}
    assert 2 not in set(y[va])
    assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(y)
    assert abs((y[va] == 1).sum() - 10) <= 1  # stratified: 20% of 50


def test_patience_scales_with_learning_rate():
    assert patience(0.05) == 50
    assert patience(0.01) == 250
    assert patience(0.3) == 20
    assert patience(0.0001) == 300


# ---- B-3 CatBoost categories --------------------------------------------------------
def test_catboost_gets_categories_as_strings():
    df, y, _ = _data()
    est = REGISTRY.get("classification", "catboost").build().fit(df, y)
    assert len(est.cat_features_) == 2  # city, tier
    assert list(est.model_.get_param("cat_features")) == est.cat_features_
    new = pd.DataFrame({"a": [0.1, 0.2], "b": [0.0, 1.0], "city": ["Z", None], "tier": [None, "mid"]})
    assert len(est.predict(new)) == 2  # unseen and missing categories


def test_other_tree_models_still_get_ordinal_codes():
    df, y, _ = _data()
    est = REGISTRY.get("classification", "lightgbm").build().fit(df, y)
    assert est.cat_features_ == []


def test_catboost_in_auto_shortlist():
    for paradigm in (Paradigm.CLASSIFICATION, Paradigm.REGRESSION):
        assert "catboost" in SHORTLIST[paradigm]


# ---- B-2 threads -------------------------------------------------------------------
def test_threads_follow_ray_cpus():
    ray.init(ignore_reinit_error=True)
    from medley_waters.ray_backend.train import build_estimator

    @ray.remote(num_cpus=2)
    def build(name):
        spec = REGISTRY.get("regression", name)
        return build_estimator(spec, {}, {}).params[spec.threads_param]

    assert ray.get(build.remote("lightgbm")) == 2
    assert ray.get(build.remote("catboost")) == 2


def test_single_fit_uses_the_whole_node():
    df, y, _ = _data()
    m = mw.train("classification", "lightgbm", df, y)
    assert m.estimator.model_.get_params()["n_jobs"] == int(ray.cluster_resources()["CPU"])


# ---- V-6 fold-model averaging --------------------------------------------------------
def test_final_bag_averages_the_fold_models(tmp_path):
    df, y, _ = _data()
    m = mw.train("classification", "lightgbm", df, y, final="bag")
    est = m.estimator
    assert isinstance(est, FoldBagEstimator) and est.folds == 5
    assert m.validation["final"] == "bag"
    P = np.mean([mm.predict_proba(df.head(20)) for mm in est.members], axis=0)
    np.testing.assert_allclose(m.predict_proba(df.head(20)), P)
    assert len(m.info()["early_stopping"]) == 5
    m.save(tmp_path / "m")
    loaded = mw.TrainedModel.load(tmp_path / "m")
    np.testing.assert_allclose(loaded.predict_proba(df.head(20)), P)


def test_final_bag_regression_with_log_target():
    df, _, y = _data()
    y = y - y.min() + 1
    m = mw.train("regression", "xgboost", df, y, final="bag", metric="rmsle")
    preds = np.mean([mm.predict(df.head(5)) for mm in m.estimator.members], axis=0)
    np.testing.assert_allclose(m.predict(df.head(5)), preds)
    assert m.info()["target_transform"] == "log"


def test_final_bag_needs_cv():
    df, _, y = _data()
    m = mw.train("regression", "lightgbm", df, y, final="bag", cv=0)
    assert m.validation["final"] == "refit" and "final_note" in m.validation
    with pytest.raises(ValueError):
        mw.train("regression", "lightgbm", df, y, final="bagging")


def test_auto_train_with_bag_keeps_fold_models():
    df, y, _ = _data()
    model, board = mw.auto_train("classification", df, y, candidates=["logistic_regression", "lightgbm"],
                                 final="bag", feature_check=False)
    est = model.estimator
    members = getattr(est, "members", [])
    # a fold average, or an ensemble of fold averages
    assert isinstance(est, FoldBagEstimator) or all(isinstance(m, FoldBagEstimator) for m in members)


# ---- T-7 guided search ---------------------------------------------------------------
def test_seed_point_uses_defaults_inside_the_range():
    spec = REGISTRY.get("regression", "lightgbm")
    point = seed_point(spec.search_space(), spec.default_params)
    assert point == {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
                     "subsample": 1.0, "colsample_bytree": 1.0}
    rf = REGISTRY.get("classification", "random_forest")
    point = seed_point(rf.search_space(), rf.default_params)
    assert point["max_depth"] is None and point["class_weight"] is None  # first choice
    assert point["min_samples_leaf"] == 5  # middle of randint(1, 10)


def test_search_algorithms():
    space = REGISTRY.get("regression", "ridge").search_space()
    assert type(make_search_alg("tpe", space, {"alpha": 1.0}, "rmse", "min")).__name__ == "OptunaSearch"
    assert type(make_search_alg("random", space, {}, "rmse", "min")).__name__ == "BasicVariantGenerator"
    with pytest.raises(ValueError):
        make_search_alg("grid", space, {}, "rmse", "min")


@pytest.mark.parametrize("search", ["tpe", "random"])
def test_tuning_tries_the_defaults_first(search):
    df, _, y = _data()
    m = mw.train("regression", "catboost", df, y,
                 tune_options=TuneOptions(num_samples=3, search=search))
    configs = [t["config"] for t in m.trials]
    assert {"learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0} in configs
    assert len(configs) == 3
