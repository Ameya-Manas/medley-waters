"""Extreme values in new rows must not give wild predictions (SPEC D-3b, D-3c)."""
import numpy as np
import pandas as pd
import pytest

import medley_waters as mw
from medley_waters.data.limits import LimitExtremes, target_limits, wide_limits

SCALED = ["ridge", "elastic_net", "svr", "mlp"]


@pytest.fixture(scope="module")
def shells():
    """Like the abalone table: age from size, where a new row has a mistyped height."""
    rng = np.random.default_rng(0)
    n = 600
    height = rng.normal(0.14, 0.03, n).clip(0.02)
    weight = 25 * height + rng.normal(0, 0.4, n)
    X = pd.DataFrame({"height": height, "weight": weight, "sex": rng.choice(list("MFI"), n)})
    y = pd.Series(60 * height + weight + rng.normal(0, 1, n), name="rings")
    return X, y


def build(name, task="regression", **options):
    return mw.get_algorithm(task, name).build(**options)


def with_height(X, value):
    row = X.iloc[[0]].copy()
    row["height"] = value
    return row


@pytest.mark.parametrize("name", SCALED)
def test_wrong_value_gives_no_wild_prediction(shells, name):
    X, y = shells
    model = build(name).fit(X, y)
    room = (y.max() - y.min()) / 2
    for wrong in (1.4, 14.0, 1e6, -1e6):
        p = float(model.predict(with_height(X, wrong))[0])
        assert y.min() - room <= p <= y.max() + room


def test_without_limits_the_prediction_is_wild(shells):
    X, y = shells
    model = build("ridge", feature_engineering={"limits": False}).fit(X, y)
    assert float(model.predict(with_height(X, 14.0))[0]) > 10 * y.max()
    assert model.y_limits_ is None


def test_ordinary_rows_are_unchanged(shells):
    X, y = shells
    on = build("ridge").fit(X, y).predict(X)
    off = build("ridge", feature_engineering={"limits": False}).fit(X, y).predict(X)
    assert np.allclose(on, off)


def test_a_trend_is_still_followed():
    day = np.arange(1000)
    X, y = pd.DataFrame({"day": day}), pd.Series(5 + 0.1 * day)
    model = build("ridge").fit(X[:800], y[:800])
    assert np.allclose(model.predict(X[800:]), y[800:], rtol=0.01)


def test_trees_have_no_limits(shells):
    X, y = shells
    model = build("random_forest", params={"n_estimators": 5}).fit(X, y)
    assert model.y_limits_ is None
    assert "limitextremes" not in str(model.prep_).lower()


def test_log_target_is_limited_in_its_own_units(shells):
    X, y = shells
    model = build("ridge", target_transform="log").fit(X, y)
    low, high = model.y_limits_
    assert high == pytest.approx(y.max() + (y.max() - y.min()) / 2)
    assert float(model.predict(with_height(X, 1e6))[0]) <= high


def test_probability_moves_no_further_than_the_limit(shells):
    X, y = shells
    model = build("logistic_regression", "classification").fit(X, np.where(y > y.median(), "old", "young"))
    p = model.predict_proba(pd.concat([with_height(X, 50.0), with_height(X, 1e9)]))
    assert np.allclose(p[0], p[1])


def test_calculated_columns_are_limited_too(shells):
    X, y = shells
    options = {"arithmetic": True, "group_stats": True}
    model = build("ridge", feature_engineering=options).fit(X, y)
    parts = dict((n, t) for n, t, _ in model.prep_.transformers_)
    assert parts["arithmetic"].limits_ is not None and parts["group_stats"].limits_ is not None
    a, b = (np.asarray(model._transform(with_height(X, v))) for v in (1e6, 1e9))
    assert np.abs(b).max() < 100 and np.allclose(a, b)


def test_wide_limits():
    even = np.linspace(0, 100, 101)
    mostly_zero = np.r_[np.zeros(100), 7.0]
    low, high = wide_limits(np.column_stack([even, mostly_zero]))
    assert low == pytest.approx([-97, 0]) and high == pytest.approx([197, 7])
    t = LimitExtremes().fit(even[:, None])
    assert t.transform([[1e9], [50.0], [-1e9]]).ravel() == pytest.approx([197, 50, -97])


def test_target_limits():
    assert target_limits([0, 10, np.nan]) == (-5, 15)
    assert target_limits([3, 3]) == (3, 3)
    assert target_limits([]) is None


def test_models_saved_before_the_limits_still_predict(shells):
    X, y = shells
    model = build("ridge", feature_engineering={"limits": False, "arithmetic": True}).fit(X, y)
    before = model.predict(X)
    del model.y_limits_
    for _, t, _ in model.prep_.transformers_:
        for attribute in ("limit", "limits_"):
            t.__dict__.pop(attribute, None)
    assert np.allclose(model.predict(X), before)


def test_no_limits_on_the_command_line(shells, tmp_path):
    from medley_waters.cli import main

    X, y = shells
    X.assign(rings=y).to_csv(tmp_path / "t.csv", index=False)
    wrong = with_height(X, 14.0)
    high = {}
    for name, extra in (("on", []), ("off", ["--no-limits"])):
        assert main(["train", str(tmp_path / "t.csv"), "-t", "rings", "-a", "ridge", "--cv", "0",
                     "--no-check", "-o", str(tmp_path / name), *extra]) == 0
        high[name] = float(np.ravel(mw.load(tmp_path / name).predict(wrong))[0])
    assert high["on"] < 2 * y.max() < 10 * y.max() < high["off"]
