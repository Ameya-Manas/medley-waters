import numpy as np
import pytest
import ray
import requests
from sklearn.datasets import make_classification, make_regression

import medley_waters as mw
from medley_waters.core import AlgorithmSpec, Paradigm, Registry
from medley_waters.algorithms._helpers import sklearn_style


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield
    mw.shutdown()
    ray.shutdown()


def test_catalogue_lists_both_paradigms():
    names = {a["key"] for a in mw.list_algorithms()}
    assert "regression/xgboost" in names and "classification/lightgbm" in names
    assert all(a["paradigm"] in {"regression", "classification"} for a in mw.list_algorithms())


def test_unknown_algorithm_lists_options():
    with pytest.raises(KeyError, match="Options"):
        mw.get_algorithm("regression", "nope")


def test_registry_accepts_future_paradigms():
    reg = Registry()
    reg.add(AlgorithmSpec(name="kmeans", paradigm=Paradigm.CLUSTERING,
                          builder=sklearn_style("sklearn.cluster.KMeans")))
    assert reg.get("clustering", "kmeans").build({"n_clusters": 3}).params == {"n_clusters": 3}


@pytest.mark.parametrize("algo", ["ridge", "hist_gradient_boosting", "xgboost", "lightgbm"])
def test_regression_single_fit(algo):
    X, y = make_regression(n_samples=300, n_features=8, noise=5, random_state=0)
    m = mw.train("regression", algo, X, y)
    assert m.metrics["r2"] > 0.7
    assert m.predict(X[:5]).shape == (5,)


@pytest.mark.parametrize("algo", ["logistic_regression", "random_forest", "xgboost", "lightgbm"])
def test_classification_single_fit(algo):
    X, y = make_classification(n_samples=300, n_features=10, n_classes=3, n_informative=5,
                               random_state=0)
    m = mw.train("classification", algo, X, y)
    assert m.metrics["accuracy"] > 0.6
    assert m.predict_proba(X[:4]).shape == (4, 3)


def test_tuning_runs_multiple_trials_and_save_load(tmp_path):
    X, y = make_classification(n_samples=300, random_state=1)
    m = mw.train("classification", "lightgbm", X, y, tune_options=mw.TuneOptions(num_samples=4))
    assert len(m.trials) == 4
    m.save(tmp_path / "m")
    loaded = mw.load(tmp_path / "m")
    np.testing.assert_array_equal(loaded.predict(X[:10]), m.predict(X[:10]))


def test_serve_http_roundtrip():
    X, y = make_classification(n_samples=200, n_features=5, random_state=2)
    m = mw.train("classification", "logistic_regression", X, y)
    mw.serve(m, name="clf-test")
    url = "http://127.0.0.1:8000/clf-test"
    assert requests.get(url, timeout=30).json()["algorithm"] == "classification/logistic_regression"
    r = requests.post(url, json={"instances": X[:3].tolist(), "return_proba": True}, timeout=30).json()
    assert len(r["predictions"]) == 3 and len(r["probabilities"][0]) == 2


# ---- Python API ------------------------------------------------------------------------
@pytest.mark.parametrize("package", ["rag", "recommend", "finetune", "ray_backend"])
def test_a_module_never_replaces_the_function_of_the_same_name(package):
    """Importing pkg/serve.py sets pkg.serve to that module, so a function pkg.serve() that
    imported it lazily worked only once."""
    import importlib
    import pkgutil
    import types

    pkg = importlib.import_module(f"medley_waters.{package}")
    for name in {m.name for m in pkgutil.iter_modules(pkg.__path__)} & set(pkg.__all__):
        importlib.import_module(f"{pkg.__name__}.{name}")
        assert not isinstance(getattr(pkg, name), types.ModuleType), f"{package}.{name}"
