"""Acceptance tests for SPEC section L (command-line interface)."""
import json

import numpy as np
import pandas as pd
import pytest
import ray
from sklearn.datasets import load_breast_cancer, load_diabetes

from medley_waters.cli import main
from medley_waters.core.targets import infer_task
from medley_waters.data.io import load_dataset


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    load_diabetes(as_frame=True).frame.to_csv(d / "diabetes.csv", index=False)
    b = load_breast_cancer(as_frame=True).frame
    b["target"] = np.where(b["target"] == 1, "benign", "malignant")
    b.to_parquet(d / "cancer.parquet")
    (d / "parts").mkdir()
    b.iloc[:300].to_csv(d / "parts" / "a.csv", index=False)
    b.iloc[300:].to_csv(d / "parts" / "b.csv", index=False)
    news = pd.DataFrame({"id": range(200),
                         "headline": ["bank stock price", "match goal team", "bank stock match goal"] * 66 + ["chip code"] * 2,
                         "tags": ["money", "sports", "money|sports"] * 66 + ["tech"] * 2})
    news.to_csv(d / "news.csv", index=False)
    return d


def run(capsys, *argv):
    code = main(list(map(str, argv)))
    out = capsys.readouterr()
    return code, out.out, out.err


# ---- L-2 loading ---------------------------------------------------------------
def test_l2_loads_files_folders_and_globs(files):
    assert len(load_dataset(str(files / "cancer.parquet"), memory_limit_bytes=2**31)) == 569
    assert len(load_dataset(str(files / "parts"), memory_limit_bytes=2**31)) == 569
    assert len(load_dataset(str(files / "parts" / "*.csv"), memory_limit_bytes=2**31)) == 569


def test_l2_large_or_remote_goes_distributed(files):
    assert load_dataset(str(files / "cancer.parquet"), memory_limit_bytes=10) == str(files / "cancer.parquet")
    assert load_dataset("s3://bucket/data.parquet", memory_limit_bytes=2**31) == "s3://bucket/data.parquet"


# ---- L-3 task inference ----------------------------------------------------------
@pytest.mark.parametrize("y, task", [
    (np.random.default_rng(0).normal(size=100), "regression"),
    (np.arange(100), "regression"),
    ([0, 1, 2, 1, 0] * 10, "classification"),
    (["a", "b"] * 10, "classification"),
    ([["a"], ["b", "c"]], "classification"),
])
def test_l3_infer_task(y, task):
    assert infer_task(y) == task


# ---- L-1/L-4 train with only data + target ---------------------------------------
def test_l1_train_regression_with_only_data_and_target(files, tmp_path, capsys):
    code, out, _ = run(capsys, "train", files / "diabetes.csv", "--target", "target",
                       "--out", tmp_path / "m", "--json")
    assert code == 0
    report = json.loads(out)
    assert report["task"] == "regression"
    assert len(report["leaderboard"]) >= 2  # several algorithms were compared
    assert (tmp_path / "m" / "leaderboard.csv").exists()
    assert (tmp_path / "m" / "report.json").exists()


def test_l1_train_classification_then_predict_and_info(files, tmp_path, capsys):
    code, out, _ = run(capsys, "train", files / "cancer.parquet", "-t", "target",
                       "--task", "classification", "-a", "lightgbm", "-o", tmp_path / "m")
    assert code == 0 and "Best: classification/lightgbm" in out
    code, _, _ = run(capsys, "predict", tmp_path / "m", files / "cancer.parquet",
                     "--proba", "-o", tmp_path / "p.csv")
    assert code == 0
    preds = pd.read_csv(tmp_path / "p.csv")
    assert {"prediction", "proba_benign", "proba_malignant"} <= set(preds.columns)
    assert (preds["prediction"] == preds["target"]).mean() > 0.95
    code, out, _ = run(capsys, "info", tmp_path / "m", "--json")
    assert json.loads(out)["task"] == "binary"


def test_l5_multilabel_with_label_separator(files, tmp_path, capsys):
    code, _, _ = run(capsys, "train", files / "news.csv", "-t", "tags", "--label-sep", "|",
                     "--drop", "id", "-a", "logistic_regression", "-o", tmp_path / "m")
    assert code == 0
    code, out, _ = run(capsys, "predict", tmp_path / "m", files / "news.csv", "-o", "-",
                       "--keep-columns", "id")
    rows = out.strip().splitlines()
    assert rows[0] == "id,prediction"
    assert rows[3].endswith("money|sports")


def test_l4_tune_flag(files, tmp_path, capsys):
    code, out, _ = run(capsys, "train", files / "diabetes.csv", "-t", "target", "-a", "ridge",
                       "--tune", "3", "-o", tmp_path / "m", "--json")
    assert code == 0 and len(json.loads(out)["leaderboard"]) == 1


def test_l6_distributed_flag(files, tmp_path, capsys):
    code, out, _ = run(capsys, "train", files / "cancer.parquet", "-t", "target",
                       "--task", "classification", "--distributed", "--workers", "1",
                       "-o", tmp_path / "m", "--json")
    assert code == 0 and json.loads(out)["tier"] == "distributed"


# ---- L-7 errors are one line, exit code 1 -------------------------------------------
@pytest.mark.parametrize("argv, message", [
    (["train", "missing.csv", "-t", "y"], "No dataset"),
    (["train", "{d}/diabetes.csv", "-t", "nope"], "not in the dataset"),
    (["train", "{d}/diabetes.csv", "-t", "target", "-a", "nope"], "No algorithm"),
])
def test_l7_errors(files, capsys, argv, message):
    argv = [a.format(d=files) for a in argv]
    code, _, err = run(capsys, *argv)
    assert code == 1 and err.startswith("error:") and message in err


def test_algorithms_and_doctor_json(capsys):
    code, out, _ = run(capsys, "algorithms", "--json")
    assert code == 0 and any(a["key"] == "regression/xgboost" for a in json.loads(out))
    code, out, _ = run(capsys, "doctor", "--json")
    assert code == 0 and "backends" in json.loads(out)
