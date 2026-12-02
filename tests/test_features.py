"""Acceptance tests for SPEC section F (automatic feature engineering)."""
import numpy as np
import pandas as pd
import pytest
import ray

import medley_waters as mw
from medley_waters.data.features import FeatureBuilder, find_split


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


def cabins(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series([f"{rng.choice(list('ABCDEFG'))}/{rng.integers(0, 1800)}/{rng.choice(['P', 'S'])}"
                      for _ in range(n)])


@pytest.mark.parametrize("values, expected", [
    (cabins(), ("/", 2)),
    (pd.Series([f"user{i}|{i % 7}" for i in range(100)]), ("|", 1)),
    (pd.Series([f"First{i} Last{i % 30}" for i in range(100)]), (" ", 1)),
])
def test_f1_detects_combined_columns(values, expected):
    assert find_split(values) == expected


@pytest.mark.parametrize("values", [
    pd.Series(["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"] * 40),  # small vocabulary
    pd.Series(pd.date_range("2024-01-01", periods=100).astype(str)),  # dates
    pd.Series([f"this is a long sentence number {i} about things" for i in range(100)]),  # text
    pd.Series(np.arange(100.0)),  # numbers
])
def test_f1_leaves_other_columns_alone(values):
    assert find_split(values) is None


def test_f2_split_parts_are_typed_and_original_dropped():
    df = pd.DataFrame({"Cabin": cabins()})
    out = FeatureBuilder().fit(df).transform(df)
    assert list(out.columns) == ["Cabin__0", "Cabin__1", "Cabin__2"]
    assert pd.api.types.is_numeric_dtype(out["Cabin__1"])
    assert set(out["Cabin__2"]) <= {"P", "S"}


def test_f3_id_group_features():
    df = pd.DataFrame({"PassengerId": ["0001_01", "0002_01", "0002_02", "0003_01", "0003_02", "0003_03"] * 5,
                       "x": range(30)})
    fb = FeatureBuilder(id_columns=["PassengerId"]).fit(df)
    out = fb.transform(df)
    assert "PassengerId" not in out
    assert out["PassengerId__group_size"].tolist()[:6] == [5, 10, 10, 15, 15, 15]
    assert out["PassengerId__member"].tolist()[:3] == [1, 1, 2]


def test_f4_end_to_end_improves_and_predicts_without_id(tmp_path):
    rng = np.random.default_rng(0)
    rows, gid = [], 1
    while len(rows) < 1200:
        size, deck, side = rng.choice([1, 2, 3]), rng.choice(list("ABCDEF")), rng.choice(["P", "S"])
        for m in range(size):
            rows.append({"Id": f"{gid:04d}_{m + 1:02d}", "Cabin": f"{deck}/{rng.integers(0, 999)}/{side}",
                         "Age": float(rng.integers(0, 80)),
                         "y": bool((side == "S") ^ (rng.random() < 0.1))})
        gid += 1
    df = pd.DataFrame(rows)
    on = mw.train("classification", "lightgbm", df, target="y", cv=3)
    off = mw.train("classification", "lightgbm", df, target="y", cv=3, feature_engineering=False)
    assert on.metrics["accuracy"] > off.metrics["accuracy"] + 0.1
    assert on.info()["engineered_features"]["split_columns"]["Cabin"]["parts"] == 3
    no_id = df.drop(columns=["Id", "y"]).head(5)
    assert len(on.predict(no_id)) == 5  # id columns are optional at prediction time
    on.save(tmp_path / "m")
    np.testing.assert_array_equal(mw.load(tmp_path / "m").predict(df.head(20)), on.predict(df.head(20)))
