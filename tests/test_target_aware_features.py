"""Target-aware engineered features (SPEC F-11 .. F-13) and their feature check (F-10)."""
import numpy as np
import pandas as pd
import pytest

import medley_waters as mw
from medley_waters.core import REGISTRY, Paradigm
from medley_waters.data.features import FeatureBuilder, feature_options
from medley_waters.data.interactions import (ArithmeticFeatures, GroupDeviation,
                                             TargetEncodedCategories)
from medley_waters.ray_backend.auto import target_aware_groups

ALL_ON = {"arithmetic": True, "target_encoding": True, "group_stats": True}


def _houses(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "area": rng.uniform(50, 300, n), "rooms": rng.integers(1, 8, n).astype(float),
        "noise": rng.normal(size=n), "hood": rng.choice(list("ABCDEFGHIJ"), n),
        "kind": rng.choice(["flat", "house", None], n),
    })
    df.loc[rng.choice(n, 50, replace=False), "rooms"] = np.nan
    price = df.area / df.rooms.fillna(3) * df.hood.map({c: i + 1 for i, c in enumerate("ABCDEFGHIJ")})
    return df, price + rng.normal(scale=5, size=n)


def test_arithmetic_keeps_only_pairs_that_beat_their_parents():
    df, y = _houses()
    gen = ArithmeticFeatures(task="regression").fit(df[["area", "rooms", "noise"]], y)
    names = list(gen.get_feature_names_out(["area", "rooms", "noise"]))
    assert "area/rooms" in names  # the true driver is area per room
    assert len(names) <= 20
    out = gen.transform(df[["area", "rooms", "noise"]].head(7))
    assert out.shape == (7, len(names)) and np.isfinite(out).all()  # gaps filled


def test_arithmetic_needs_labels_and_two_columns():
    df, y = _houses()
    assert ArithmeticFeatures().fit(df[["area", "rooms"]]).transform(df[["area", "rooms"]]).shape[1] == 0
    assert ArithmeticFeatures(task="regression").fit(df[["area"]], y).features_ == []


def test_target_encoding_is_out_of_fold_during_training():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"id_like": [f"u{i}" for i in range(400)]})  # every value unique
    y = rng.integers(0, 2, 400)
    te = TargetEncodedCategories(task="binary")
    train_out = te.fit_transform(X, y)
    # in-sample encoding would equal each row's own label; cross-fitting cannot see it
    assert abs(np.corrcoef(train_out[:, 0], y)[0, 1]) < 0.2


def test_target_encoding_pairs_and_unseen_categories():
    df, y = _houses()
    cats = df[["hood", "kind"]]
    te = TargetEncodedCategories(task="regression")
    out = te.fit_transform(cats, y)
    assert out.shape[1] == 3  # hood, kind, hood&kind
    assert list(te.get_feature_names_out(["hood", "kind"])) == ["te_hood", "te_kind", "te_hood&kind"]
    new = te.transform(pd.DataFrame({"hood": ["Z"], "kind": [None]}))
    assert np.isfinite(new).all()


def test_target_encoding_multiclass_gives_one_column_per_class():
    df, y = _houses()
    y3 = pd.qcut(y, 3, labels=False).to_numpy()
    out = TargetEncodedCategories(task="multiclass").fit_transform(df[["hood"]], y3)
    assert out.shape[1] == 3


def test_group_deviation():
    df, y = _houses()
    X = df[["area", "rooms", "hood"]]
    gd = GroupDeviation(task="regression", n_categorical=1).fit(X, y)
    names = list(gd.get_feature_names_out(["area", "rooms", "hood"]))
    assert "area-mean_by_hood" in names
    out = gd.transform(pd.DataFrame({"area": [100.0], "rooms": [2.0], "hood": ["unseen"]}))
    assert out.shape == (1, len(names)) and np.isfinite(out).all()


@pytest.mark.parametrize("algorithm", ["lightgbm", "ridge"])
def test_models_get_the_features_inside_preprocessing(algorithm):
    pytest.importorskip("lightgbm")
    df, y = _houses()
    est = REGISTRY.get("regression", algorithm).build({}, feature_engineering=ALL_ON).fit(df, y)
    names = set(est.prep_.get_feature_names_out())
    assert {"te_hood", "area-mean_by_hood"} <= names
    assert any("/" in n for n in names)
    plain = REGISTRY.get("regression", algorithm).build().fit(df, y)
    assert len(names) > len(plain.prep_.get_feature_names_out())
    assert len(est.predict(df.head(3))) == 3


def test_classification_and_multilabel():
    df, y = _houses()
    yb = (y > y.median()).astype(int)
    est = REGISTRY.get("classification", "logistic_regression").build(
        {}, feature_engineering=ALL_ON).fit(df, yb)
    assert "te_hood" in set(est.prep_.get_feature_names_out())
    Y = pd.DataFrame({"a": yb, "b": (df.noise > 0).astype(int)})
    ml = REGISTRY.get("classification", "logistic_regression").build(
        {}, feature_engineering=ALL_ON).fit(df, Y)
    names = set(ml.prep_.get_feature_names_out())
    assert not any(n.startswith("te_") for n in names)  # no target encoding for multi-label
    assert ml.predict_proba(df.head(2)).shape == (2, 2)


def test_groups_are_off_by_default_and_validated():
    o = feature_options(True)
    assert not (o["arithmetic"] or o["target_encoding"] or o["group_stats"])
    with pytest.raises(ValueError):
        feature_options({"arithmetics": True})


def test_feature_check_knows_which_groups_apply():
    df, y = _houses()
    b = FeatureBuilder.from_options([], True).fit(df)
    assert target_aware_groups(df, y, Paradigm.REGRESSION, b) == [
        "arithmetic", "target_encoding", "group_stats"]
    nums = df[["area", "rooms"]]
    b = FeatureBuilder.from_options([], True).fit(nums)
    assert target_aware_groups(nums, y, Paradigm.REGRESSION, b) == ["arithmetic"]


def test_auto_train_checks_the_groups():
    pytest.importorskip("lightgbm")
    df, y = _houses(n=800)
    model, _ = mw.auto_train("regression", df, y, candidates=["ridge", "lightgbm"], ensemble=False)
    groups = model.info()["feature_check"]["groups"]
    assert {"arithmetic", "target_encoding", "group_stats"} <= set(groups)
    # explicit settings are never overruled by the check (F-9)
    model, _ = mw.auto_train("regression", df, y, candidates=["ridge"], ensemble=False,
                             feature_engineering={"arithmetic": False})
    assert "arithmetic" not in model.info()["feature_check"]["groups"]


def test_groups_can_apply_to_one_kind_of_model():
    from medley_waters.data.features import group_applies

    assert group_applies("trees", needs_scaling=False) and not group_applies("trees", True)
    assert group_applies("scaled", needs_scaling=True) and not group_applies("scaled", False)
    assert feature_options({"arithmetic": "scaled"})["arithmetic"] == "scaled"
    df, y = _houses()
    fe = {"target_encoding": "scaled"}
    ridge = REGISTRY.get("regression", "ridge").build({}, feature_engineering=fe).fit(df, y)
    assert "te_hood" in set(ridge.prep_.get_feature_names_out())
    pytest.importorskip("lightgbm")
    tree = REGISTRY.get("regression", "lightgbm").build({}, feature_engineering=fe).fit(df, y)
    assert "te_hood" not in set(tree.prep_.get_feature_names_out())
