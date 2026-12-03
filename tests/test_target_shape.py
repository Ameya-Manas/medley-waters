"""Acceptance tests for SPEC section G (regression losses for awkward targets)."""
import json

import numpy as np
import pandas as pd
import pytest
import ray

import medley_waters as mw
from medley_waters.cli import main
from medley_waters.core import REGISTRY
from medley_waters.core.targets import profile_regression_target, tail_share
from medley_waters.algorithms._helpers import huber_delta
from medley_waters.ray_backend.auto import SHORTLIST, loss_candidates
from medley_waters.ray_backend.metrics import tweedie_deviance
from medley_waters.core import Paradigm


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


def _zero_heavy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    mu = np.exp(1 + X["a"].to_numpy())
    y = np.where(rng.uniform(size=n) < 0.2, rng.gamma(2, mu * 5), 0.0)
    return X, pd.Series(y, name="y")


def _outliers(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = 1000 + 300 * X["a"].to_numpy() + rng.normal(0, 50, n)
    bad = rng.uniform(size=n) < 0.03
    y[bad] += rng.normal(0, 5000, bad.sum())
    return X, pd.Series(y, name="y")


def _plain(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    return X, pd.Series(3 * X["a"] - X["b"] + rng.normal(size=n), name="y")


# ---- G-1 shape detection -------------------------------------------------------
def test_g1_profile_flags():
    rng = np.random.default_rng(0)
    plain = profile_regression_target(rng.normal(size=5000))
    assert not plain["zero_heavy"] and not plain["heavy_tails"]
    assert not profile_regression_target(rng.exponential(size=5000))["heavy_tails"]
    assert profile_regression_target(rng.standard_t(3, 5000))["heavy_tails"]

    p = profile_regression_target(_zero_heavy()[1])
    assert p["zero_heavy"] and p["zero_share"] > 0.7 and p["tail_share_of"] == "non-zero rows"
    p = profile_regression_target(_outliers()[1])
    assert p["heavy_tails"] and not p["zero_heavy"]
    # negatives are never zero-heavy, however many zeros
    y = np.r_[np.zeros(500), rng.normal(size=500)]
    assert not profile_regression_target(y)["zero_heavy"]
    # too few rows: no flags
    small = profile_regression_target(np.r_[np.zeros(40), [1e6], np.ones(9)])
    assert not small["zero_heavy"] and not small["heavy_tails"]


def test_g1_tail_share_reference_values():
    rng = np.random.default_rng(1)
    assert 0.05 < tail_share(rng.normal(size=20000)) < 0.12
    assert tail_share(rng.standard_cauchy(20000)) > 0.9


# ---- G-2 / G-3 variants -----------------------------------------------------------
def test_g2_variants_registered_with_losses():
    for name, loss in [("lightgbm_tweedie", "tweedie"), ("xgboost_tweedie", "tweedie"),
                       ("lightgbm_huber", "huber"), ("xgboost_huber", "huber"),
                       ("lightgbm", "squared_error"), ("ridge", "squared_error")]:
        assert REGISTRY.get("regression", name).describe()["loss"] == loss
    assert loss_candidates({"zero_heavy": True}) == ["lightgbm_tweedie", "xgboost_tweedie"]
    assert loss_candidates({"heavy_tails": True}) == ["lightgbm_huber", "xgboost_huber"]
    assert loss_candidates({"zero_heavy": False, "heavy_tails": False}) == []


def test_g2_tweedie_refuses_negative_target():
    X, y = _plain()
    with pytest.raises(ValueError, match="negative"):
        mw.train("regression", "lightgbm_tweedie", X, y, cv=0)


def test_g2_tweedie_predicts_non_negative():
    X, y = _zero_heavy()
    m = mw.train("regression", "lightgbm_tweedie", X, y, cv=0)
    assert (m.predict(X) >= 0).all()
    assert m.info()["loss"] == "tweedie"
    assert "tweedie_deviance" in m.metrics


def test_g3_huber_delta_in_target_units():
    rng = np.random.default_rng(0)
    y = rng.normal(size=10000)
    assert huber_delta(y * 1000) == pytest.approx(1000 * huber_delta(y))
    assert huber_delta(np.r_[np.zeros(900), np.arange(1, 101)]) > 0  # mostly zeros
    X, y = _outliers()
    m = mw.train("regression", "lightgbm_huber", X, y, cv=0)
    assert m.params["alpha"] == "auto"
    assert m.estimator.params["alpha"] == pytest.approx(huber_delta(y), rel=0.2)


# ---- G-4 selection -------------------------------------------------------------
def test_g4_plain_target_unchanged():
    X, y = _plain()
    model, board = mw.auto_train("regression", X, y, cv=3, ensemble=False)
    assert set(board["algorithm"]) == set(SHORTLIST[Paradigm.REGRESSION])
    assert "tweedie_deviance" not in board.columns
    prof = model.info()["target_profile"]
    assert prof["extra_candidates"] == [] and prof["selection_metric"] == "rmse"
    assert model.info()["loss"] == "squared_error"


def test_g4_zero_heavy_adds_tweedie_and_reports_deviance():
    X, y = _zero_heavy()
    model, board = mw.auto_train("regression", X, y, cv=3)
    algos = set(board["algorithm"])
    assert {"lightgbm_tweedie", "xgboost_tweedie", "lightgbm", "xgboost"} <= algos
    assert board["tweedie_deviance"].notna().sum() >= 6
    assert model.info()["target_profile"]["selection_metric"] == "rmse"
    assert "tweedie" in model.info()["target_profile"]["losses_tried"]


def test_g4_heavy_tails_adds_huber_and_custom_candidates_win():
    X, y = _outliers()
    _, board = mw.auto_train("regression", X, y, cv=3, ensemble=False)
    assert {"lightgbm_huber", "xgboost_huber", "lightgbm"} <= set(board["algorithm"])
    _, board = mw.auto_train("regression", X, y, cv=3, ensemble=False, candidates=["ridge"])
    assert list(board["algorithm"]) == ["ridge"]


def test_g4_tweedie_metric():
    assert tweedie_deviance([0, 1, 2], [0.0, 1, 2]) >= 0
    assert tweedie_deviance([0, 1, 2], [0.3, 1, 2]) > tweedie_deviance([0, 1, 2], [0.01, 1, 2])
    X, y = _plain()
    with pytest.raises(ValueError, match="negative"):
        mw.auto_train("regression", X, y, cv=3, metric="tweedie_deviance")
    X, y = _zero_heavy()
    model, _ = mw.auto_train("regression", X, y, cv=3, ensemble=False,
                             candidates=["lightgbm", "lightgbm_tweedie"], metric="tweedie_deviance")
    assert model.info()["target_profile"]["selection_metric"] == "tweedie_deviance"


# ---- G-5 / G-6 recorded and printed ------------------------------------------------
def test_g5_g6_cli_prints_shape_and_loss(tmp_path, capsys):
    X, y = _zero_heavy()
    X.assign(y=y).to_csv(tmp_path / "z.csv", index=False)
    out = tmp_path / "m"
    assert main(["train", str(tmp_path / "z.csv"), "--target", "y", "-o", str(out), "--cv", "3",
                 "--candidates", "lightgbm,lightgbm_tweedie"]) == 0
    text = capsys.readouterr().out
    assert "target shape: non-negative with" in text and "zeros" in text
    assert "loss: " in text and "(selected on rmse)" in text
    meta = json.loads((out / "medley_meta.json").read_text())
    assert meta["target_profile"]["zero_heavy"] is True
    assert meta["loss"] in ("tweedie", "squared_error", "squared_error+tweedie", "tweedie+squared_error")
    assert main(["info", str(out)]) == 0
    assert "loss:" in capsys.readouterr().out
    loaded = mw.TrainedModel.load(out)
    assert loaded.target_profile["zero_heavy"] is True


# ---- SHAP on log-link losses (SPEC X-2 with G-2) ----------------------------------------
@pytest.mark.parametrize("algo", ["lightgbm_tweedie", "xgboost_tweedie", "lightgbm_huber"])
def test_g2_loss_variants_explain_exactly_in_target_units(algo):
    from medley_waters import explain as ex

    X, y = _zero_heavy()
    m = mw.train("regression", algo, X, y, cv=0)
    by_column, _ = ex.explain(m.estimator, X.head(40), X.head(100))
    assert by_column.method == "TreeSHAP"
    np.testing.assert_allclose(by_column.output, m.predict(X.head(40)).reshape(-1, 1), atol=1e-6)
