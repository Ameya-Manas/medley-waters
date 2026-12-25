"""Validation by time (SPEC V-7)."""
import json

import numpy as np
import pandas as pd
import pytest

import medley_waters as mw
from medley_waters.core import Paradigm
from medley_waters.data.timeorder import as_time
from medley_waters.ray_backend.threshold import tune
from medley_waters.ray_backend.validation import make_time_splits, scores_from_oof, time_holdout, times_from

REG, CLF = Paradigm.REGRESSION, Paradigm.CLASSIFICATION


@pytest.fixture(scope="module")
def drifting():
    """The level changes every month, so a random split sees each month and the future is new."""
    rng = np.random.default_rng(0)
    days = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 360, 900), unit="D")
    level = np.cumsum(rng.normal(0, 3, 13))[days.month - 1]
    df = pd.DataFrame({"when": days.strftime("%Y-%m-%d"), "x": rng.normal(size=900), "z": rng.normal(size=900)})
    df["y"] = 2 * df.x + level + rng.normal(0, 0.3, 900)
    df["label"] = np.where(df.x + rng.normal(0, 0.5, 900) > 0, "yes", "no")
    return df


# ---- reading times -----------------------------------------------------------------------------
@pytest.mark.parametrize("values", [
    ["2024-01-31", "2024-02-01", "2023-05-01"],
    [20240131, 20240201, 20230501],
    pd.to_datetime(["2024-01-31", "2024-02-01", "2023-05-01"]),
    pd.to_datetime(["2024-01-31", "2024-02-01", "2023-05-01"]).tz_localize("Asia/Kolkata"),
    pd.PeriodIndex(["2024-01-31", "2024-02-01", "2023-05-01"], freq="D"),
    [2024.5, 2025, 2020], ["7", "12", "3"],
])
def test_as_time_orders_dates_and_numbers(values):
    assert list(np.argsort(as_time(pd.Series(values)))) == [2, 0, 1]


def test_as_time_marks_unreadable_values():
    assert np.isnan(as_time(["2024-01-01", None, "soon"])).tolist() == [False, True, True]
    with pytest.raises(ValueError, match="true/false"):
        as_time([True, False])


# ---- splits --------------------------------------------------------------------------------------
def test_every_fold_is_tested_on_later_rows():
    t = np.random.default_rng(1).permutation(600).astype(float)
    y = np.arange(600.0)
    splits = make_time_splits(REG, y, t, 5)
    assert len(splits) == 5
    for tr, va in splits:
        assert t[tr].max() < t[va].min()
        assert len(va) == 100
    tested = np.concatenate([va for _, va in splits])
    assert len(np.unique(tested)) == 500 and t[tested].min() == 100  # the first block is never tested
    assert [len(tr) for tr, _ in splits] == [100, 200, 300, 400, 500]


def test_rows_of_one_moment_stay_together():
    t = np.repeat(np.arange(7.0), [5, 90, 3, 60, 40, 80, 22])
    for tr, va in make_time_splits(REG, np.arange(300.0), t, 3):
        assert not set(t[tr]) & set(t[va])
    tr, va = time_holdout(REG, np.arange(300.0), t, 0.2)
    assert t[tr].max() < t[va].min()


def test_too_few_moments_or_classes_say_what_to_do():
    with pytest.raises(ValueError, match="only 3 different value"):
        make_time_splits(REG, np.arange(30.0), np.repeat([1.0, 2, 3], 10), 5)
    with pytest.raises(ValueError, match="one class only"):
        make_time_splits(CLF, ["a"] * 50 + ["a", "b"] * 25, np.arange(100.0), 5)


def test_times_from_reports_problems():
    X = pd.DataFrame({"d": ["2024-01-01", "?", "2024-01-03"]})
    with pytest.raises(ValueError, match="1 of 3 rows"):
        times_from(X, "d")
    with pytest.raises(ValueError, match="not in the data"):
        times_from(X, "nope")
    with pytest.raises(ValueError, match="one value per row"):
        times_from(X, [1, 2])


# ---- rows without a prediction -------------------------------------------------------------------
def test_unpredicted_rows_do_not_count():
    enc = mw.core.targets.TargetEncoder().fit(["n", "y"] * 50, "classification")
    y = np.array(["n", "y"] * 50)
    p = np.random.default_rng(0).uniform(size=100)
    oof = np.column_stack([1 - p, p])
    oof[:20] = np.nan
    assert scores_from_oof(enc, y, oof) == scores_from_oof(enc, y[20:], oof[20:])
    a, b = tune(enc, y, oof, "f1_macro"), tune(enc, y[20:], oof[20:], "f1_macro")
    assert a["score_tuned"] == b["score_tuned"] and a["score_default"] == b["score_default"]


# ---- training --------------------------------------------------------------------------------------
def test_time_order_removes_the_false_promise(drifting):
    kw = dict(target="y", cv=4, refit=False)
    df = drifting.drop(columns="label")
    usual = mw.train("regression", "ridge", df.assign(when=pd.to_datetime(df.when).dt.month.astype(str)), **kw)
    later = mw.train("regression", "ridge", df.assign(when=pd.to_datetime(df.when).dt.month.astype(str)),
                     **{**kw, "times": pd.to_datetime(df.when)})
    assert usual.metrics["r2"] > later.metrics["r2"] + 0.1
    latest = later.validation.pop("latest")
    assert set(latest) <= set(later.metrics) and latest["rmse"] > 0
    assert later.validation == {"scheme": "cv", "folds": 4, "grouped": False, "ordered_by": "when"}
    assert usual.oof is not None and not np.isnan(usual.oof).any()
    assert 0 < np.isnan(later.oof).mean() < 0.3


def test_holdout_is_the_latest_part(drifting):
    m = mw.train("regression", "ridge", drifting.drop(columns="label"), target="y", cv=0, times="when")
    assert m.validation["scheme"] == "holdout" and m.validation["ordered_by"] == "when"
    assert m.predict(drifting.head(3)).shape == (3,)


def test_auto_ensemble_and_threshold_with_time_order(drifting, tmp_path):
    df = drifting.drop(columns="y")
    model, board = mw.auto_train("classification", df, target="label", times="when", cv=3, feature_check=False,
                                 candidates=["logistic_regression", "random_forest", "hist_gradient_boosting"], tune_threshold="f1",
                                 metric="f1")
    assert board["f1"].notna().sum() >= 3
    assert len(model.oof) == len(df) and np.isnan(model.oof).any(axis=1).sum() > 100
    model.save(tmp_path / "m")
    again = mw.TrainedModel.load(tmp_path / "m")
    assert again.validation["ordered_by"] == "when"
    assert 0.5 < again.validation["latest"]["f1"] <= 1
    assert list(again.predict(df.head(5))) == list(model.predict(df.head(5)))


def test_a_class_that_appears_later_counts_as_an_error():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = np.where(x > 0, "a", "b").astype(object)
    y[300:][x[300:] > 1] = "new"
    for cv in (3, 0):
        m = mw.train("classification", "logistic_regression", pd.DataFrame({"x": x, "w": rng.normal(size=400)}), y, cv=cv,
                     times=np.arange(400), metric="log_loss", refit=False)
        assert m.metrics["log_loss"] > 0.3 and m.metrics["accuracy"] < 1


def test_bag_falls_back_to_a_refit(drifting):
    m = mw.train("regression", "ridge", drifting.drop(columns="label"), target="y", cv=3, times="when", final="bag")
    assert m.validation["final"] == "refit" and "latest rows" in m.validation["final_note"]


def test_conflicting_choices_are_refused(drifting):
    df = drifting.drop(columns="label")
    for extra, text in (({"groups": "x"}, "not both"), ({"validation_data": (df, df.y)}, "validation_data")):
        with pytest.raises(ValueError, match=text):
            mw.train("regression", "ridge", df, target="y", times="when", **extra)
        with pytest.raises(ValueError, match=text):
            mw.auto_train("regression", df, target="y", times="when", **extra)
    with pytest.raises(NotImplementedError, match="distributed"):
        mw.train("regression", "ridge", df, target="y", times="when", distributed=True)
