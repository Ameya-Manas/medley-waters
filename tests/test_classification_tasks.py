"""Acceptance tests for SPEC section C: binary, multi-class and multi-label."""
import numpy as np
import pandas as pd
import pytest
import ray
import requests
from sklearn.datasets import make_classification, make_multilabel_classification

import medley_waters as mw
from medley_waters.core.targets import TargetEncoder, label_format

ALL_CLASSIFIERS = ["logistic_regression", "random_forest", "hist_gradient_boosting",
                   "xgboost", "lightgbm", "svc", "mlp"]


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield
    mw.shutdown()


def multilabel_data(n=400, seed=0):
    X, Y = make_multilabel_classification(n_samples=n, n_features=12, n_classes=4, n_labels=2,
                                          allow_unlabeled=False, random_state=seed)
    return X, Y


# ---- C-1 detection -----------------------------------------------------------
@pytest.mark.parametrize("y, fmt, task", [
    (["a", "b", "a"], "single", "binary"),
    ([0, 1, 2, 1], "single", "multiclass"),
    ([["a", "b"], ["c"], []], "sets", "multilabel"),
    (np.array([[1, 0, 1], [0, 1, 0]]), "indicator", "multilabel"),
    (pd.DataFrame({"x": [1, 0], "y": [0, 1]}), "indicator", "multilabel"),
    ([[1, 0], [0, 1], [1, 1]], "indicator", "multilabel"),
])
def test_c1_task_detection(y, fmt, task):
    assert label_format(y) == fmt
    assert TargetEncoder().fit(y, "classification").task_ == task


# ---- binary and multi-class -----------------------------------------------
@pytest.mark.parametrize("n_classes", [2, 5])
def test_binary_and_multiclass(n_classes):
    X, y = make_classification(n_samples=400, n_features=10, n_informative=6,
                               n_classes=n_classes, random_state=0)
    labels = np.array([f"class_{i}" for i in range(n_classes)])[y]
    m = mw.train("classification", "lightgbm", X, labels)
    assert m.info()["task"] == ("binary" if n_classes == 2 else "multiclass")
    assert m.predict_proba(X[:3]).shape == (3, n_classes)
    assert set(m.predict(X)) <= set(labels)


# ---- C-2 multi-label on every classifier ------------------------------------
@pytest.mark.parametrize("algo", ALL_CLASSIFIERS)
def test_c2_multilabel_indicator_every_algorithm(algo):
    X, Y = multilabel_data()
    m = mw.train("classification", algo, X, Y)
    assert m.info()["task"] == "multilabel"
    assert m.metrics["f1_micro"] > 0.6, m.metrics
    assert {"hamming_loss", "f1_samples", "accuracy"} <= set(m.metrics)
    pred = m.predict(X[:5])
    assert pred.shape == (5, 4) and set(np.unique(pred)) <= {0, 1}
    assert m.predict_proba(X[:5]).shape == (5, 4)


def test_c3_label_sets_round_trip_with_text_and_tags():
    rng = np.random.default_rng(0)
    topics = {"sports": "match goal team", "tech": "chip software code", "money": "bank stock price"}
    rows, tags = [], []
    for _ in range(500):
        chosen = [t for t in topics if rng.random() < 0.4] or ["tech"]
        rows.append(" ".join(topics[t] for t in chosen) + " today")
        tags.append(chosen)
    df = pd.DataFrame({"headline": rows, "tags": tags})
    m = mw.train("classification", "logistic_regression", df, target="tags")
    assert m.metrics["f1_micro"] > 0.95
    out = m.predict(["bank stock price and match goal team today"])
    assert sorted(out[0]) == ["money", "sports"]
    assert m.classes == ["money", "sports", "tech"]


def test_c1_target_columns_list_is_multilabel():
    X, Y = multilabel_data()
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    for i, name in enumerate(["red", "green", "blue", "gold"]):
        df[name] = Y[:, i]
    m = mw.train("classification", "xgboost", df, target=["red", "green", "blue", "gold"])
    assert m.classes == ["red", "green", "blue", "gold"]
    assert m.metrics["f1_micro"] > 0.6


def test_c4_tuning_and_save_load_multilabel(tmp_path):
    X, Y = multilabel_data()
    m = mw.train("classification", "random_forest", X, Y,
                 tune_options=mw.TuneOptions(num_samples=3, metric="f1_micro"))
    assert len(m.trials) == 3
    m.save(tmp_path / "ml")
    np.testing.assert_array_equal(mw.load(tmp_path / "ml").predict(X[:10]), m.predict(X[:10]))


def test_c3_multilabel_serving():
    df = pd.DataFrame({"text": ["red apple", "green pear", "red green apple pear"] * 40,
                       "tags": [["red"], ["green"], ["red", "green"]] * 40})
    m = mw.train("classification", "logistic_regression", df, target="tags")
    mw.serve(m, name="tags-test")
    r = requests.post("http://127.0.0.1:8000/tags-test",
                      json={"instances": [{"text": "red apple"}], "return_proba": True}, timeout=30).json()
    assert r["predictions"] == [["red"]]
    assert r["classes"] == ["green", "red"] and len(r["probabilities"][0]) == 2


def test_c5_distributed_rejects_multilabel():
    X, Y = multilabel_data(100)
    with pytest.raises(ValueError, match="multi-label"):
        mw.train("classification", "xgboost", X, Y, distributed=True)
