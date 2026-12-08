"""Acceptance tests for SPEC section L (command-line interface)."""
import json
import re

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


# Ray forwards log lines of its own background actors (for example the placement group
# cleaner left by an earlier distributed run) to stderr, prefixed "(ActorName pid=...)".
# They are not mw's output, so they are left out of what the tests check.
_RAY_LINE = re.compile(r"^(\x1b\[[0-9;]*m)?\(\w+ pid=\d+")


def run(capsys, *argv):
    code = main(list(map(str, argv)))
    out = capsys.readouterr()
    err = "".join(l for l in out.err.splitlines(keepends=True) if not _RAY_LINE.match(l))
    return code, out.out, err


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
    inputs = [c for c in pd.read_parquet(files / "cancer.parquet").columns if c != "target"]
    # every input column, then the prediction named after the target, then probabilities
    assert list(preds.columns) == inputs + ["target", "proba_benign", "proba_malignant"]
    truth = pd.read_parquet(files / "cancer.parquet")["target"]
    assert (preds["target"] == truth).mean() > 0.95
    code, out, _ = run(capsys, "info", tmp_path / "m", "--json")
    assert json.loads(out)["task"] == "binary"


def test_l5_multilabel_with_label_separator(files, tmp_path, capsys):
    code, _, _ = run(capsys, "train", files / "news.csv", "-t", "tags", "--label-sep", "|",
                     "--drop", "id", "-a", "logistic_regression", "-o", tmp_path / "m")
    assert code == 0
    code, out, _ = run(capsys, "predict", tmp_path / "m", files / "news.csv", "-o", "-",
                       "--keep-columns", "id")
    rows = out.strip().splitlines()
    assert rows[0] == "id,tags"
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


# ---- D-8 / L-8 submission-ready predictions (Kaggle Spaceship Titanic shape) -----
@pytest.fixture(scope="module")
def spaceship(tmp_path_factory):
    d = tmp_path_factory.mktemp("spaceship")
    rng = np.random.default_rng(0)

    def make(n, start, with_target):
        idx = np.arange(start, start + n)
        df = pd.DataFrame({
            "PassengerId": [f"{i // 2 + 1:04d}_{i % 2 + 1:02d}" for i in idx],
            "HomePlanet": rng.choice(["Earth", "Europa", "Mars"], n),
            "CryoSleep": rng.choice([True, False], n),
            "Age": rng.integers(0, 80, n).astype(float),
            "Spa": rng.exponential(200, n).round(),
        })
        if with_target:
            df["Transported"] = df["CryoSleep"] | (rng.random(n) < 0.2)
        return df

    make(600, 0, True).to_csv(d / "train.csv", index=False)
    make(200, 600, False).to_csv(d / "test.csv", index=False)
    return d


def test_d8_id_column_detected_and_not_a_feature(spaceship, tmp_path, capsys):
    code, out, _ = run(capsys, "train", spaceship / "train.csv", "-t", "Transported",
                       "-a", "lightgbm", "-o", tmp_path / "m", "--json")
    info = json.loads(out)
    assert code == 0 and info["id_columns"] == ["PassengerId"]
    assert "PassengerId" not in info["schema"]  # not used as a feature
    assert info["target"] == ["Transported"]


def test_l8_predict_writes_kaggle_ready_file(spaceship, tmp_path, capsys):
    run(capsys, "train", spaceship / "train.csv", "-t", "Transported", "-a", "lightgbm",
        "-o", tmp_path / "m")
    code, _, _ = run(capsys, "predict", tmp_path / "m", spaceship / "test.csv",
                     "--ids-only", "-o", tmp_path / "submission.csv")
    assert code == 0
    lines = (tmp_path / "submission.csv").read_text().splitlines()
    assert lines[0] == "PassengerId,Transported"
    assert len(lines) == 201
    ids = pd.read_csv(spaceship / "test.csv")["PassengerId"].tolist()
    assert [l.split(",")[0] for l in lines[1:]] == ids  # same ids, same order
    assert {l.split(",")[1] for l in lines[1:]} <= {"True", "False"}  # exact spelling


def test_d8_id_columns_none_keeps_them_as_features(spaceship, tmp_path, capsys):
    code, out, _ = run(capsys, "train", spaceship / "train.csv", "-t", "Transported",
                       "-a", "logistic_regression", "--id-columns", "none",
                       "-o", tmp_path / "m", "--json")
    assert code == 0 and "PassengerId" in json.loads(out)["features"]


@pytest.mark.parametrize("spelling", [("TRUE", "FALSE"), ("true", "false"), ("Yes", "No"), ("1", "0")])
def test_d4_labels_keep_training_file_spelling(spaceship, tmp_path, capsys, spelling):
    df = pd.read_csv(spaceship / "train.csv")
    df["Transported"] = np.where(df["Transported"], spelling[0], spelling[1])
    df.to_csv(tmp_path / "train.csv", index=False)
    run(capsys, "train", tmp_path / "train.csv", "-t", "Transported", "--task", "classification",
        "-a", "lightgbm", "-o", tmp_path / "m")
    run(capsys, "predict", tmp_path / "m", spaceship / "test.csv", "--ids-only", "-o", tmp_path / "p.csv")
    values = {l.split(",")[1] for l in (tmp_path / "p.csv").read_text().splitlines()[1:]}
    assert values and values <= set(spelling)


def test_l8_predict_keeps_all_input_columns_by_default(spaceship, tmp_path, capsys):
    run(capsys, "train", spaceship / "train.csv", "-t", "Transported", "-a", "lightgbm",
        "-o", tmp_path / "m")
    code, _, _ = run(capsys, "predict", tmp_path / "m", spaceship / "test.csv", "-o", tmp_path / "p.csv")
    assert code == 0
    test = pd.read_csv(spaceship / "test.csv")
    preds = pd.read_csv(tmp_path / "p.csv")
    assert list(preds.columns) == list(test.columns) + ["Transported"]
    pd.testing.assert_frame_equal(preds[test.columns], test)  # inputs unchanged, same order
