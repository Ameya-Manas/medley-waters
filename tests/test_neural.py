"""Acceptance tests for SPEC section M (neural tabular models)."""
import numpy as np
import pandas as pd
import pytest
import ray
from sklearn.datasets import make_classification, make_multilabel_classification, make_regression

import medley_waters as mw
from medley_waters.core import REGISTRY, Paradigm
from medley_waters.neural import neural_candidates
from medley_waters.neural.common import max_rows

FAST_TABM = {"max_epochs": 60, "k": 4, "d_block": 32, "n_blocks": 2, "learning_rate": 1e-2}


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


def _frame(X):
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["colour"] = np.where(X[:, 0] > 0, "red", "blue")  # a categorical column too
    return df


def _tabicl_weights_or_skip(task: str):
    """TabICL downloads its checkpoint from Hugging Face once; skip when offline."""
    from tabicl import TabICLClassifier, TabICLRegressor

    cls = TabICLRegressor if task == "regression" else TabICLClassifier
    try:
        cls(device="cpu")._load_model()
    except Exception as exc:  # pragma: no cover - depends on the network
        pytest.skip(f"TabICL checkpoint not downloadable here: {exc}")


# ---- M-1 registry ----------------------------------------------------------------------
def test_m1_registered_for_both_paradigms():
    for paradigm in (Paradigm.CLASSIFICATION, Paradigm.REGRESSION):
        for name in ("tabicl", "tabm"):
            spec = REGISTRY.get(paradigm, name)
            assert spec.family == "neural" and spec.available
            assert spec.gpu is not None and spec.whole_node
    assert REGISTRY.get("classification", "tabm").native_multilabel
    assert REGISTRY.get("classification", "tabicl").search_space is None  # pretrained
    assert REGISTRY.get("regression", "tabm").search_space is not None


# ---- M-3 TabM ----------------------------------------------------------------------------
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "multilabel"])
def test_m3_tabm_every_task_and_roundtrip(task, tmp_path):
    if task == "regression":
        X, y = make_regression(150, 5, noise=5, random_state=0)
        paradigm = "regression"
    elif task == "multilabel":
        X, y = make_multilabel_classification(150, 5, n_classes=3, random_state=0)
        paradigm = "classification"
    else:
        X, y = make_classification(150, 5, n_informative=3, n_classes=2 if task == "binary" else 3,
                                   random_state=0)
        paradigm = "classification"
    df = _frame(X)
    m = mw.train(paradigm, "tabm", df, y, cv=2, params=FAST_TABM)
    assert m.estimator.task == task
    pred = m.predict(df.head(10))
    m.save(tmp_path / "m")
    again = mw.load(tmp_path / "m")
    np.testing.assert_array_equal(again.predict(df.head(10)), pred)
    if paradigm == "classification":
        proba = again.predict_proba(df.head(4))
        n_out = 3 if task in ("multiclass", "multilabel") else 2
        assert proba.shape == (4, n_out)
    if task == "regression":
        assert m.metrics["r2"] > 0.5  # learns something within a few epochs


def test_m3_tabm_stops_within_budget():
    from medley_waters.neural.tabm_model import TabMModel

    X, y = make_regression(200, 4, random_state=0)
    m = TabMModel(time_limit=0.01, max_epochs=1000, k=4, d_block=16, task="regression").fit(X, y)
    assert m.stopped_by_ == "time_limit" and m.epochs_ < 1000


# ---- M-2 TabICL --------------------------------------------------------------------------
@pytest.mark.network
@pytest.mark.parametrize("task", ["regression", "multiclass"])
def test_m2_tabicl_fit_predict_roundtrip(task, tmp_path):
    _tabicl_weights_or_skip(task)
    if task == "regression":
        X, y = make_regression(120, 4, noise=5, random_state=0)
    else:
        X, y = make_classification(120, 4, n_informative=3, n_classes=3, n_redundant=0,
                                   random_state=0)
    paradigm = "regression" if task == "regression" else "classification"
    df = _frame(X)
    m = mw.train(paradigm, "tabicl", df, y, cv=2)
    pred = m.predict(df.head(8))
    m.save(tmp_path / "m")
    # M-5: the saved model holds the training context, not the ~100 MB of weights
    size = sum(p.stat().st_size for p in (tmp_path / "m").rglob("*") if p.is_file())
    assert size < 20 * 2**20
    again = mw.load(tmp_path / "m")
    np.testing.assert_allclose(np.asarray(again.predict(df.head(8)), dtype=float),
                               np.asarray(pred, dtype=float), rtol=1e-4, atol=1e-4)
    if task == "regression":
        assert m.metrics["r2"] > 0.8
    else:
        assert m.metrics["accuracy"] > 0.6


@pytest.mark.network
@pytest.mark.parametrize("task", ["regression", "binary"])
def test_m6_tabicl_context_cache_built_at_first_prediction_never_saved(task, tmp_path):
    _tabicl_weights_or_skip("regression" if task == "regression" else "multiclass")
    from medley_waters.neural.tabicl_model import PREDICT_CHUNK

    if task == "regression":
        X, y = make_regression(150, 4, noise=5, random_state=0)
    else:
        X, y = make_classification(150, 4, n_informative=3, n_redundant=0, random_state=0)
    df = _frame(X)
    paradigm = "regression" if task == "regression" else "classification"
    est = REGISTRY.get(paradigm, "tabicl").build(device="cpu").fit(df, y)
    inner = est.model_
    assert inner.cache_mode() == "kv"
    assert getattr(inner._model, "model_kv_cache_", None) is None  # not built by fit
    big = pd.concat([df] * (PREDICT_CHUNK // len(df) + 2), ignore_index=True)
    first = est.predict(big)  # chunked once the cache exists
    assert inner._model.model_kv_cache_ is not None
    assert len(first) == len(big)
    est.save(tmp_path / "m")
    size = sum(p.stat().st_size for p in (tmp_path / "m").rglob("*") if p.is_file())
    assert size < 5 * 2**20  # the cache is not saved
    again = type(est).load(tmp_path / "m")
    np.testing.assert_allclose(np.asarray(again.predict(df), dtype=float),
                               np.asarray(first[: len(df)], dtype=float), rtol=1e-4, atol=1e-4)
    off = REGISTRY.get(paradigm, "tabicl").build({"kv_cache": False}, device="cpu").fit(df, y)
    off.predict(df.head(3))
    assert getattr(off.model_._model, "model_kv_cache_", None) is None


@pytest.mark.network
def test_m6_more_classes_than_tabicl_can_cache(tmp_path):
    _tabicl_weights_or_skip("multiclass")
    r = np.random.default_rng(0)
    y = np.repeat([f"kind {i}" for i in range(12)], 12)
    df = _frame(np.column_stack([np.repeat(np.arange(12), 12), np.repeat(np.arange(12) % 4, 12)]) + r.normal(0, .05, (144, 2)))
    est = REGISTRY.get("classification", "tabicl").build(device="cpu").fit(df, y)
    assert (est.predict(df) == y).mean() > .9
    assert getattr(est.model_._model, "model_kv_cache_", None) is None
    est.save(tmp_path / "m")
    assert (type(est).load(tmp_path / "m").predict(df) == y).mean() > .9


def test_m6_cache_mode_by_size():
    from medley_waters.neural.tabicl_model import TabICLModel

    m = TabICLModel(device="cpu")
    for rows, mode in ((3_000, "kv"), (10_000, "repr"), (50_000, None)):
        m._rows = rows
        assert m.cache_mode() == mode
    assert TabICLModel(kv_cache=False).cache_mode() is None


# ---- M-4 auto mode -----------------------------------------------------------------------
def test_m4_candidates_respect_mode_and_row_limits(monkeypatch):
    avail = {"tabicl", "tabm"}
    names, notes = neural_candidates("auto", 1_000, on_gpu=False, available=avail)
    assert names == ["tabicl", "tabm"] and notes == []
    names, notes = neural_candidates("auto", 10_000, on_gpu=False, available=avail)
    assert names == ["tabm"] and "skipped" in notes[0]["algorithm"]
    assert neural_candidates("auto", 10_000, on_gpu=True, available=avail)[0] == ["tabicl", "tabm"]
    assert neural_candidates("on", 10**7, on_gpu=False, available=avail)[0] == ["tabicl", "tabm"]
    assert neural_candidates("off", 100, on_gpu=False, available=avail) == ([], [])
    names, notes = neural_candidates("auto", 100, on_gpu=False, available={"tabm"})
    assert names == ["tabm"] and "not installed" in notes[0]["error"]
    monkeypatch.setenv("MW_NEURAL_MAX_ROWS", "tabicl=50")
    assert max_rows("tabicl", False) == 50 and max_rows("tabm", False) == 20_000
    monkeypatch.setenv("MW_NEURAL", "off")
    assert neural_candidates(None, 100, on_gpu=False, available=avail) == ([], [])
    with pytest.raises(ValueError):
        neural_candidates("sometimes", 100, on_gpu=False, available=avail)


def test_m4_auto_train_includes_neural_models(monkeypatch):
    monkeypatch.setenv("MW_NEURAL_MAX_ROWS", "tabicl=10")  # skip TabICL: keeps the test fast
    X, y = make_classification(160, 5, n_informative=3, random_state=0)
    df = _frame(X)
    model, board = mw.auto_train("classification", df, y, cv=3, neural="auto", ensemble=False,
                                 feature_check=False)
    algos = board["algorithm"].tolist()
    assert "tabm" in algos
    assert any(a.startswith("tabicl (skipped") for a in algos)
    _, board_off = mw.auto_train("classification", df, y, cv=3, neural="off", ensemble=False,
                                 feature_check=False)
    assert not any(str(a).startswith("tab") for a in board_off["algorithm"])


@pytest.mark.network
def test_m2_nothing_to_tune_runs_one_trial():
    _tabicl_weights_or_skip("regression")
    X, y = make_regression(80, 3, noise=5, random_state=0)
    m = mw.train("regression", "tabicl", X, y, cv=2, refit=False,
                 tune_options=mw.TuneOptions(num_samples=4))
    assert len(m.trials) == 1
