"""Acceptance tests for SPEC sections D (data) and H (hardware)."""
import numpy as np
import pandas as pd
import pytest
import ray
import scipy.sparse as sp

import medley_waters as mw
from medley_waters import devices as hardware
from medley_waters.core import AlgorithmSpec, GpuSupport, Paradigm
from medley_waters.algorithms._helpers import sklearn_style
from medley_waters.data import infer_schema


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


def mixed_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    words_pos = ["great", "excellent", "loved", "fast", "reliable", "happy"]
    words_neg = ["broken", "slow", "awful", "refund", "late", "angry"]
    label = rng.integers(0, 2, n)
    review = [" ".join(rng.choice(words_pos if l else words_neg, 6)) + " product arrived" for l in label]
    return pd.DataFrame({
        "price": rng.normal(50, 10, n).round(2),
        "qty": np.where(rng.random(n) < 0.1, np.nan, rng.integers(1, 5, n)),
        "member": rng.random(n) < 0.3,
        "city": rng.choice(["paris", "pune", "lima", None], n),
        "signup": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
        "review": review,
        "label": np.where(label == 1, "good", "bad"),
    })


# ---- D-2 column typing -------------------------------------------------------
def test_d2_schema_inference():
    schema = infer_schema(mixed_frame().drop(columns=["label"]))
    assert schema == {"price": "numeric", "qty": "numeric", "member": "boolean",
                      "city": "categorical", "signup": "datetime", "review": "text"}


def test_d2_overrides():
    schema = infer_schema(mixed_frame()[["city"]], {"city": "text"})
    assert schema["city"] == "text"


# ---- D-1/D-3/D-4 mixed data, string labels, every algorithm family ----------
@pytest.mark.parametrize("algo", ["logistic_regression", "random_forest", "hist_gradient_boosting",
                                  "xgboost", "lightgbm", "svc"])
def test_d3_mixed_data_with_text_and_string_labels(algo):
    df = mixed_frame()
    m = mw.train("classification", algo, df, target="label")
    assert m.metrics["accuracy"] > 0.9, m.metrics  # the text column carries the signal
    pred = m.predict(df.drop(columns=["label"]).head(5))
    assert set(pred) <= {"good", "bad"}  # D-4: original labels come back
    assert m.info()["schema"]["review"] == "text"


def test_d1_plain_text_list():
    df = mixed_frame()
    m = mw.train("classification", "logistic_regression", df["review"].tolist(), df["label"])
    assert m.predict(["great excellent loved product arrived"])[0] == "good"


def test_d1_sparse_matrix_and_numpy():
    rng = np.random.default_rng(1)
    X = sp.random(300, 50, density=0.1, random_state=1, format="csr")
    y = np.asarray(X.sum(axis=1)).ravel() + rng.normal(0, 0.01, 300)
    assert mw.train("regression", "ridge", X, y).metrics["r2"] > 0.9
    assert mw.train("regression", "xgboost", X.toarray(), y).metrics["r2"] > 0.5


def test_d5_raw_records_after_save(tmp_path):
    df = mixed_frame()
    m = mw.train("classification", "lightgbm", df, target="label")
    m.save(tmp_path / "m")
    loaded = mw.load(tmp_path / "m")
    records = df.drop(columns=["label"]).head(3).to_dict(orient="records")
    np.testing.assert_array_equal(loaded.predict(records), m.predict(records))


def test_regression_on_mixed_data():
    df = mixed_frame()
    df["spend"] = df["price"] * df["qty"].fillna(1) + df["member"] * 20
    m = mw.train("regression", "hist_gradient_boosting", df.drop(columns=["label"]), target="spend")
    assert m.metrics["r2"] > 0.8


# ---- D-6 distributed tier --------------------------------------------------
def test_d6_distributed_xgboost_from_parquet(tmp_path):
    df = mixed_frame(2000)
    path = tmp_path / "data.parquet"
    df.to_parquet(path)
    m = mw.train("classification", "xgboost", str(path), target="label", num_workers=2)
    assert m.tier == "distributed"
    assert m.metrics["accuracy"] > 0.9
    assert set(m.predict(df.drop(columns=["label"]).head(4))) <= {"good", "bad"}


def test_d6_unsupported_algorithm_names_alternatives():
    with pytest.raises(ValueError, match="xgboost"):
        mw.train("classification", "svc", mixed_frame(), target="label", distributed=True)


# ---- H hardware ------------------------------------------------------------
def test_h1_hardware_report_is_json():
    import json

    report = mw.hardware()
    json.dumps(report)
    assert {"local_gpus", "cluster_gpus", "backends", "install_hint"} <= set(report)


def test_h2_env_override(monkeypatch):
    monkeypatch.setenv("MW_DEVICE", "cpu")
    assert hardware.device_policy("gpu") == "cpu"


def test_h2_gpu_required_but_missing_raises():
    if mw.hardware()["cluster_gpus"]:
        pytest.skip("machine has a GPU")
    with pytest.raises(RuntimeError, match="no GPUs"):
        mw.train("regression", "xgboost", np.random.rand(50, 3), np.random.rand(50), device="gpu")


def test_h4_gpu_failure_falls_back_to_cpu(monkeypatch):
    """Pretend a GPU is present and give the model a GPU param it rejects."""
    import medley_waters.devices as hw

    monkeypatch.setattr(hw, "gpu_available_here", lambda: True)
    spec = AlgorithmSpec(name="fake", paradigm=Paradigm.REGRESSION,
                         builder=sklearn_style("sklearn.linear_model.Ridge"),
                         gpu=GpuSupport(params={"not_a_real_param": 1}))
    est = spec.build().fit(np.random.rand(30, 2), np.random.rand(30))
    assert est.device_used_ == "cpu"
    assert "fell back to CPU" in est.device_note_


def test_i4_missing_dependency_reports_install_command():
    spec = AlgorithmSpec(name="ghost", paradigm=Paradigm.REGRESSION,
                         builder=sklearn_style("ghostlib.Model"), requires=("ghostlib",))
    assert spec.describe()["available"] is False
    with pytest.raises(ImportError, match="pip install ghostlib"):
        spec.build()
