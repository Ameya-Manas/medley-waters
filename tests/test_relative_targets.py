"""Acceptance tests for SPEC F-6 .. F-10 (ordered scales, years, sums, feature check),
D-3a (skewed numbers), Y (log targets, rmsle) and E-6 (a linear ensemble member)."""
import json

import numpy as np
import pandas as pd
import pytest
import ray

import medley_waters as mw
from medley_waters.cli import main
from medley_waters.core.targets import profile_regression_target
from medley_waters.data.features import FeatureBuilder, feature_options, find_scale, name_suffix
from medley_waters.data.preprocess import SkewLog
from medley_waters.ray_backend.metrics import rmsle

QUALITY = ["Po", "Fa", "TA", "Gd", "Ex"]


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


def _houses(n=500, seed=0):
    """Synthetic sales: price is multiplicative in size, quality and age."""
    rng = np.random.default_rng(seed)
    q = rng.integers(0, 5, n)
    built = rng.integers(1900, 2008, n)
    sold = rng.integers(2006, 2011, n)
    first, second, bsmt = rng.gamma(4, 250, n), rng.gamma(1, 200, n) * (rng.uniform(size=n) < .5), rng.gamma(3, 200, n)
    price = np.exp(10 + 0.5 * np.log1p(first + second + bsmt) + 0.12 * q - 0.004 * (sold - built)
                   + rng.normal(0, 0.35, n))
    df = pd.DataFrame({
        "Id": np.arange(n), "KitchenQual": np.array(QUALITY, dtype=object)[q],
        "Street": rng.choice(["Pave", "Grvl", "Dirt"], n),  # not a scale
        "YearBuilt": built, "YrSold": sold, "FirstFlrSF": first, "SecondFlrSF": second,
        "BsmtSF": bsmt, "TotalSF": first + second + bsmt, "Noise": rng.normal(size=n),
        "SalePrice": price,
    })
    return df


# ---- F-6 ordered scales --------------------------------------------------------
def test_f6_scale_detection():
    assert find_scale(pd.Series(["Gd", "TA", "Ex", None, "fa"]))[0] == "quality code"
    assert find_scale(pd.Series(["Low", "High", "medium", "very_high"]))[0] == "level"
    assert find_scale(pd.Series(["Strongly Agree", "Neutral", "disagree"]))[0] == "agreement"
    # one value outside the scale: never forced into an order
    assert find_scale(pd.Series(["Gd", "TA", "Ex", "Unknown"])) is None
    # unordered categories, two-value columns and numbers are left alone
    assert find_scale(pd.Series(["red", "green", "blue"])) is None
    assert find_scale(pd.Series(["Low", "High"])) is None
    assert find_scale(pd.Series(["M", "F", "M"])) is None
    assert find_scale(pd.Series([1, 2, 3])) is None


def test_f6_ordinal_added_alongside_and_missing_kept():
    df = pd.DataFrame({"q": ["Po", "Gd", None, "Ex", "TA"] * 10, "c": ["a", "b", "c", "d", "e"] * 10})
    fb = FeatureBuilder().fit(df)
    out = fb.transform(df)
    assert "q" in out and "q__ord" in out and "c__ord" not in out
    assert out["q__ord"].tolist()[:5][0:2] == [1.0, 4.0] and np.isnan(out["q__ord"][2])
    assert fb.source("q__ord") == "q"
    assert "q__ord" not in FeatureBuilder(ordinal_skip=["q"]).fit(df).transform(df)
    assert "q__ord" not in FeatureBuilder(ordinal=False).fit(df).transform(df)
    # an unseen spelling at prediction time is missing, not an error
    assert np.isnan(fb.transform(pd.DataFrame({"q": ["Superb"], "c": ["a"]}))["q__ord"][0])


# ---- F-7 years -----------------------------------------------------------------
def test_f7_years_to_reference():
    df = _houses(50)
    fb = FeatureBuilder().fit(df)
    out = fb.transform(df)
    assert fb.year_ref_ == "YrSold"
    assert (out["YearBuilt__years_to_YrSold"] == df["YrSold"] - df["YearBuilt"]).all()
    assert fb.source("YearBuilt__years_to_YrSold") == "YearBuilt"
    # one year column alone: nothing (a fixed-date offset adds nothing)
    one = FeatureBuilder().fit(df.drop(columns=["YrSold"]))
    assert one.describe()["year_features"] == {}
    # a year-named column that does not hold years is ignored
    assert not FeatureBuilder().fit(pd.DataFrame({"YearsExp": [1, 2, 3] * 10,
                                                  "YrSold": [2001, 2002, 2003] * 10})).years_


# ---- F-8 sums ------------------------------------------------------------------
def test_f8_name_sums():
    assert name_suffix("BsmtFinSF1") == "SF" and name_suffix("3SsnPorch") == "Porch"
    assert name_suffix("price") is None
    df = _houses(50)
    assert FeatureBuilder().fit(df).describe()["sum_features"] == {}  # off by default
    fb = FeatureBuilder(sums=True).fit(df)
    sums = fb.describe()["sum_features"]
    assert sums == {"sum_SF": ["FirstFlrSF", "SecondFlrSF", "BsmtSF"]}  # TotalSF left out
    out = fb.transform(df)
    assert np.allclose(out["sum_SF"], df["TotalSF"])
    neg = pd.DataFrame({"aAmount": [-1.0, 2, 3] * 10, "bAmount": [1.0, 2, 3] * 10})
    assert FeatureBuilder(sums=True).fit(neg).describe()["sum_features"] == {}


# ---- F-9 options -----------------------------------------------------------------
def test_f9_options():
    assert feature_options(True)["sums"] is False and feature_options(True)["ordinal"] is True
    assert not any(v for k, v in feature_options(False).items() if k != "ordinal_skip")
    o = feature_options({"sums": True, "ordinal_skip": ["q"]})
    assert o["sums"] and o["ordinal"] and o["ordinal_skip"] == ["q"]
    with pytest.raises(ValueError, match="Unknown feature_engineering"):
        feature_options({"bogus": True})


# ---- D-3a skew fix -----------------------------------------------------------------
def test_d3a_skew_log_for_scaled_models_only():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"skewed": rng.lognormal(3, 1, 400), "neg": rng.normal(size=400) ** 3,
                       "flag": rng.integers(0, 2, 400), "normal": rng.normal(10, 1, 400)})
    s = SkewLog().fit(df)
    assert s.logged == ["skewed"]
    out = s.transform(pd.DataFrame({"skewed": [-5.0], "neg": [1.0], "flag": [1], "normal": [3.0]}))
    assert out["skewed"][0] == 0.0  # below-zero values count as 0
    est = mw.get_algorithm("regression", "ridge").build()
    est.fit(df, df["skewed"])
    assert "SkewLog" in repr(est.prep_)
    tree = mw.get_algorithm("regression", "random_forest").build({"n_estimators": 5})
    tree.fit(df, df["skewed"])
    assert "SkewLog" not in repr(tree.prep_)
    off = mw.get_algorithm("regression", "ridge").build(feature_engineering={"skew": False})
    assert "SkewLog" not in repr(off.fit(df, df["skewed"]).prep_)


# ---- Y log targets and rmsle -------------------------------------------------------
def test_y3_rmsle():
    assert rmsle([100, 1000], [100, 1000]) == 0
    assert np.isclose(rmsle([np.e - 1], [0]), 1.0)
    assert np.isclose(rmsle([0], [-5]), 0)  # negative predictions count as 0
    with pytest.raises(ValueError):
        rmsle([-1, 2], [1, 2])


def test_y4_right_skewed_profile():
    rng = np.random.default_rng(0)
    p = profile_regression_target(rng.lognormal(12, 0.4, 2000))
    assert p["right_skewed"] and p["log_skew"] < 0.5 < p["skew"]
    assert not profile_regression_target(rng.normal(100, 1, 2000))["right_skewed"]
    assert not profile_regression_target(rng.lognormal(0, 1, 2000) - 5)["right_skewed"]


def test_y1_log_target_trains_on_log_and_predicts_in_units():
    df = _houses(400)
    m = mw.train("regression", "ridge", df.drop(columns=["Id"]), target="SalePrice",
                 metric="rmsle", cv=3)
    assert m.estimator.target_transform == "log" and m.info()["target_transform"] == "log"
    assert m.target_profile["target_transform"] == "log" and "rmsle" in m.metrics
    pred = m.predict(df.drop(columns=["Id", "SalePrice"]))
    assert pred.min() > 0 and 0.5 < np.median(pred) / df["SalePrice"].median() < 2
    # the inner model really learnt log units
    raw = m.estimator.model_.predict(m.estimator._transform(df.drop(columns=["Id", "SalePrice"])))
    assert np.allclose(np.expm1(raw), pred)
    # explicit "none" keeps the old behaviour even with rmsle
    plain = mw.train("regression", "ridge", df.drop(columns=["Id"]), target="SalePrice",
                     metric="rmsle", target_transform="none", cv=3)
    assert plain.estimator.target_transform is None
    assert m.metrics["rmsle"] < plain.metrics["rmsle"]


def test_y1_refusals():
    X = pd.DataFrame({"a": np.arange(200.0)})
    y = pd.Series(np.arange(200.0) - 50)
    with pytest.raises(ValueError, match="negative"):
        mw.train("regression", "ridge", X, y, target_transform="log")
    with pytest.raises(ValueError, match="negative"):
        mw.train("regression", "ridge", X, y, metric="rmsle")
    with pytest.raises(ValueError, match="regression"):
        mw.train("classification", "logistic_regression", X, (y > 0), target_transform="log")


def test_y2_explanations_stay_additive_in_target_units():
    df = _houses(300).drop(columns=["Id"])
    for algo in ("lightgbm", "ridge"):
        m = mw.train("regression", algo, df, target="SalePrice", target_transform="log", cv=0)
        X = df.drop(columns=["SalePrice"]).head(20)
        shap = m.explain(X)
        total = shap["shap_base_value"] + shap.filter(like="shap_").drop(
            columns=["shap_base_value"]).sum(axis=1)
        assert np.allclose(total, m.predict(X), rtol=1e-5, atol=1e-3), algo


# ---- F-10 feature check and E-6 linear member --------------------------------------
def test_f10_feature_check_and_e6_linear_member(monkeypatch):
    import medley_waters.ray_backend.auto as auto

    seen = {}
    real = auto.build_ensemble

    def spy(paradigm, candidates, *a, **k):
        seen["members"] = [c.algorithm for c in candidates]
        return real(paradigm, candidates, *a, **k)

    monkeypatch.setattr(auto, "build_ensemble", spy)
    df = _houses(400)
    model, board = mw.auto_train("regression", df, target="SalePrice", metric="rmsle",
                                 candidates=["ridge", "lightgbm", "random_forest"],
                                 ensemble_size=1 + 1, cv=3)
    fc = model.feature_check
    # F-10 also tries the target-aware groups of F-11..F-14 (decided per model kind)
    assert fc and set(fc["groups"]) == {"ordinal", "years", "sums", "arithmetic",
                                        "target_encoding", "group_stats"}
    assert fc["reference_models"] == ["lightgbm", "ridge"]
    for g, r in fc["groups"].items():
        if g in ("arithmetic", "target_encoding", "group_stats"):
            continue  # covered in tests/test_target_aware_features.py
        assert r["tried"] != r["default"] and r["on"] == (r["tried"] if r["relative_gain"] > 0
                                                          else r["default"])
    assert model.info()["feature_check"]["chosen"]["sums"] == fc["groups"]["sums"]["on"]
    # the best linear model is a candidate even outside the top 2 (E-6)
    assert "ridge" in seen["members"]
    assert model.info()["target_transform"] == "log"
    # explicitly set groups are not checked; feature_check=False skips the check
    m2, _ = mw.auto_train("regression", df, target="SalePrice", candidates=["ridge"], cv=3,
                          feature_engineering={"sums": False}, ensemble=False)
    assert "sums" not in m2.feature_check["groups"]
    m3, _ = mw.auto_train("regression", df, target="SalePrice", candidates=["ridge"], cv=3,
                          feature_check=False, ensemble=False)
    assert m3.feature_check is None


def test_f10_no_cost_when_no_group_applies(monkeypatch):
    import medley_waters.ray_backend.auto as auto

    calls = []
    real = auto.train
    monkeypatch.setattr(auto, "train", lambda *a, **k: calls.append(a[1]) or real(*a, **k))
    rng = np.random.default_rng(0)
    # one numeric column: no ordinal, year, sum, arithmetic (needs two) or category group
    X = pd.DataFrame({"a": rng.normal(size=200)})
    y = pd.Series(X["a"] * 2 + rng.normal(size=200))
    model, _ = mw.auto_train("regression", X, y, candidates=["ridge"], cv=3, ensemble=False)
    assert model.feature_check is None and calls == ["ridge"]


# ---- CLI ---------------------------------------------------------------------------
def test_cli_rmsle_and_flags(tmp_path, capsys):
    path = tmp_path / "houses.csv"
    _houses(300).to_csv(path, index=False)
    code = main(["train", str(path), "-t", "SalePrice", "--task", "regression", "--metric", "rmsle",
                 "--candidates", "ridge,lightgbm", "--cv", "3", "--ordinal-skip", "KitchenQual",
                 "-o", str(tmp_path / "m"), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["target_transform"] == "log" and "rmsle" in out["metrics"]
    assert "KitchenQual" not in (out["engineered_features"]["ordinal_columns"] or {})
    assert out["target_profile"]["right_skewed"]
    code = main(["train", str(path), "-t", "SalePrice", "--task", "regression", "-a", "ridge",
                 "--cv", "3", "-o", str(tmp_path / "m2")])
    text = capsys.readouterr().out
    assert code == 0 and "--metric rmsle" in text and "ordered scales" in text


# ---- shap import error (Windows report) ---------------------------------------------
def test_require_shap_shows_the_real_import_error(monkeypatch):
    import builtins

    from medley_waters.explain import require_shap

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "shap":
            raise ImportError("DLL load failed while importing _cext")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError) as err:
        require_shap()
    msg = str(err.value)
    assert "DLL load failed" in msg and "-m pip install shap" in msg


def test_f8_year_columns_never_summed():
    df = pd.DataFrame({"MoSold": [1, 5, 12] * 10, "YrSold": [2006, 2007, 2008] * 10})
    for years in (True, False):
        assert FeatureBuilder(sums=True, years=years).fit(df).describe()["sum_features"] == {}
