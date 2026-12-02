"""Acceptance tests for SPEC section X (SHAP explanations)."""
import json

import numpy as np
import pandas as pd
import pytest
import ray
import requests

shap = pytest.importorskip("shap")

import medley_waters as mw  # noqa: E402
from medley_waters import explain as ex  # noqa: E402
from medley_waters.cli import main  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


def passengers(n=500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "PassengerId": [f"{i // 2 + 1:04d}_{i % 2 + 1:02d}" for i in range(n)],
        "Home": rng.choice(["Earth", "Mars", "Europa"], n),
        "Cryo": rng.choice([True, False], n),
        "Cabin": [f"{rng.choice(list('ABCDEF'))}/{rng.integers(0, 400)}/{rng.choice(['P', 'S'])}"
                  for _ in range(n)],
        "Age": rng.integers(0, 80, n).astype(float),
        "Noise": rng.normal(size=n),
    })
    df["Transported"] = df["Cryo"] | (df["Cabin"].str.endswith("S") & (rng.random(n) < 0.6))
    df["Spend"] = 3 * df["Age"] + 40 * df["Cryo"] + rng.normal(0, 2, n)
    df["Tier"] = np.where(df["Age"] > 55, "gold", np.where(df["Home"] == "Mars", "silver", "bronze"))
    return df


FEATURES = ["PassengerId", "Home", "Cryo", "Cabin", "Age", "Noise"]


def model_output(m, X):
    return m.predict(X).reshape(-1, 1) if m.estimator.task == "regression" else m.predict_proba(X)


# ---- X-1 / X-2 every algorithm family, contributions add up to the prediction --------
@pytest.mark.parametrize("task, target, algo, method", [
    ("classification", "Transported", "lightgbm", "TreeSHAP"),
    ("classification", "Transported", "random_forest", "TreeSHAP"),
    ("classification", "Transported", "logistic_regression", "LinearSHAP"),
    ("classification", "Transported", "svc", "permutation SHAP"),
    ("classification", "Tier", "xgboost", "TreeSHAP"),
    ("classification", "Tier", "logistic_regression", "LinearSHAP"),
    ("classification", "Tier", "mlp", "permutation SHAP"),
    ("regression", "Spend", "hist_gradient_boosting", "TreeSHAP"),
    ("regression", "Spend", "ridge", "LinearSHAP"),
    ("regression", "Spend", "svr", "permutation SHAP"),
])
def test_x2_contributions_add_up_for_every_family(task, target, algo, method):
    df = passengers()
    X = df[FEATURES]
    m = mw.train(task, algo, X, df[target], cv=0)
    by_column, by_feature = ex.explain(m.estimator, X.head(40), X.head(100))
    assert by_column.method == method
    np.testing.assert_allclose(by_column.output, model_output(m, X.head(40)), atol=1e-6)
    np.testing.assert_allclose(by_feature.output, by_column.output, atol=1e-9)


# ---- X-3 back to the user's columns -----------------------------------------------------
def test_x3_values_are_per_input_column_and_per_engineered_feature():
    df = passengers()
    m = mw.train("classification", "lightgbm", df[FEATURES], df["Transported"], cv=0)
    table = m.explain(df[FEATURES].head(20))
    # the user's columns in their order; split parts and id features folded back
    assert [c for c in table.columns if c not in (ex.CLASS_COLUMN, ex.BASE_COLUMN)] == \
        ["shap_" + c for c in FEATURES]
    _, by_feature = ex.explain(m.estimator, df[FEATURES].head(20), df[FEATURES].head(50))
    assert {"Cabin__2", "PassengerId__group_size"} <= set(by_feature.features)


def test_x3_signal_is_found():
    df = passengers(800)
    m = mw.train("classification", "lightgbm", df[FEATURES], df["Transported"], cv=0)
    imp = m.compute_importance(df[FEATURES])
    top2 = [r["feature"] for r in imp["by_column"][:2]]
    assert set(top2) == {"Cryo", "Cabin"}
    assert imp["by_feature"][1]["feature"] == "Cabin__2"  # the side, not deck or number
    assert imp["units"] == "probability" and imp["explained_class"] is True


def test_x3_text_column_is_one_value():
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 300)
    df = pd.DataFrame({
        "review": [" ".join(rng.choice(["great", "loved", "fast"] if l else ["broken", "slow", "late"], 5))
                   + " product arrived" for l in label],
        "price": rng.normal(50, 10, 300),
        "label": np.where(label == 1, "good", "bad"),
    })
    m = mw.train("classification", "logistic_regression", df, target="label", cv=0)
    imp = m.compute_importance(df.drop(columns=["label"]))
    assert imp["by_column"][0]["feature"] == "review"
    assert {r["feature"] for r in imp["by_column"]} == {"review", "price"}


# ---- X-4 which class is explained ---------------------------------------------------------
def test_x4_multiclass_explains_predicted_class_or_the_one_asked_for():
    df = passengers()
    m = mw.train("classification", "lightgbm", df[FEATURES], df["Tier"], cv=0)
    X = df[FEATURES].head(30)
    table = m.explain(X)
    assert list(table[ex.CLASS_COLUMN]) == list(m.predict(X))
    shap_cols = [c for c in table.columns if c.startswith("shap_") and c != ex.CLASS_COLUMN]
    P = pd.DataFrame(m.predict_proba(X), columns=m.classes)
    picked = [P.loc[i, c] for i, c in enumerate(table[ex.CLASS_COLUMN])]
    np.testing.assert_allclose(table[shap_cols].sum(axis=1), picked, atol=1e-6)
    gold = m.explain(X, explain_class="gold")
    assert set(gold[ex.CLASS_COLUMN]) == {"gold"}
    np.testing.assert_allclose(gold[shap_cols].sum(axis=1), P["gold"], atol=1e-6)
    with pytest.raises(ValueError, match="not one of"):
        m.explain(X, explain_class="platinum")


def test_x4_multilabel_explains_every_label():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    y = [[t for t, on in (("x", a > 0), ("y", b > 0)) if on] for a, b in zip(df["a"], df["b"])]
    for algo in ("logistic_regression", "random_forest"):  # one model per label / native
        m = mw.train("classification", algo, df, y, cv=0)
        table = m.explain(df.head(10))
        assert {"shap_x__base_value", "shap_x__a", "shap_y__b"} <= set(table.columns)
        P = m.predict_proba(df.head(10))
        for j, label in enumerate(m.classes):
            cols = [c for c in table.columns if c.startswith(f"shap_{label}__")]
            np.testing.assert_allclose(table[cols].sum(axis=1), P[:, j], atol=1e-6)


# ---- X-6 ensembles ------------------------------------------------------------------------
@pytest.mark.parametrize("task, target", [("classification", "Transported"), ("classification", "Tier"),
                                          ("regression", "Spend")])
def test_x6_ensembles_are_explained_and_add_up(task, target):
    from medley_waters.ray_backend.ensemble import EnsembleEstimator

    df = passengers()
    X, y = df[FEATURES], df[target]
    algos = ["lightgbm", "logistic_regression" if task == "classification" else "ridge"]
    members = [mw.train(task, a, X, y, cv=0).estimator for a in algos]
    encoder = members[0].target_
    for method in ("weighted", "stack"):
        if method == "weighted":
            meta, w = None, np.array([0.7, 0.3])
        else:
            from medley_waters.ray_backend.ensemble import _meta_model, _stack_features
            from medley_waters.ray_backend.validation import fold_predictions

            Z = _stack_features([fold_predictions(e, X, encoder) for e in members], encoder.task_)
            meta, w = _meta_model(encoder.task_).fit(Z, encoder.transform(y)), None
        ens = EnsembleEstimator(members, algos, method, w, meta, encoder)
        by_column, _ = ex.explain(ens, X.head(25), X.head(80))
        out = ens.predict_proba(X.head(25)) if task == "classification" else \
            ens.predict(X.head(25)).reshape(-1, 1)
        np.testing.assert_allclose(by_column.output, out, atol=1e-6)


# ---- X-5 / L: the command line ----------------------------------------------------------------
@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("explain")
    df = passengers(600)
    df[FEATURES + ["Transported"]].to_csv(d / "train.csv", index=False)
    df[FEATURES].tail(100).to_csv(d / "test.csv", index=False)
    return d


def run(capsys, *argv):
    code = main(list(map(str, argv)))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_x5_train_explain_saves_importance_and_charts(files, tmp_path, capsys):
    code, out, _ = run(capsys, "train", files / "train.csv", "-t", "Transported", "-a", "lightgbm",
                       "--explain", "-o", tmp_path / "m", "--json")
    assert code == 0
    report = json.loads(out)
    assert report["importance"]["by_column"][0]["feature"] in ("Cryo", "Cabin")
    assert report["explanation"]["units"] == "probability"
    exp = tmp_path / "m" / "explanations"
    for name in ("importance.json", "importance_columns.csv", "importance_features.csv",
                 "importance_columns.png", "background.pkl"):
        assert (exp / name).exists(), name
    code, out, _ = run(capsys, "info", tmp_path / "m", "--json")
    assert json.loads(out)["explanation"]["top_columns"]


def test_x1_off_by_default(files, tmp_path, capsys):
    code, out, _ = run(capsys, "train", files / "train.csv", "-t", "Transported", "-a", "lightgbm",
                       "-o", tmp_path / "m", "--json")
    assert code == 0 and "importance" not in json.loads(out)
    assert not (tmp_path / "m" / "explanations").exists()
    run(capsys, "predict", tmp_path / "m", files / "test.csv", "-o", tmp_path / "p.csv")
    assert not any(c.startswith("shap_") for c in pd.read_csv(tmp_path / "p.csv").columns)


def test_x4_predict_explain_adds_columns_after_predictions(files, tmp_path, capsys):
    run(capsys, "train", files / "train.csv", "-t", "Transported", "-a", "lightgbm", "--explain",
        "-o", tmp_path / "m")
    code, _, _ = run(capsys, "predict", tmp_path / "m", files / "test.csv", "--explain", "--proba",
                     "-o", tmp_path / "p.csv")
    assert code == 0
    p = pd.read_csv(tmp_path / "p.csv")
    assert list(p.columns) == FEATURES + ["Transported", "proba_False", "proba_True", "shap_class",
                                          "shap_base_value"] + ["shap_" + c for c in FEATURES]
    shap_cols = ["shap_base_value"] + ["shap_" + c for c in FEATURES]
    np.testing.assert_allclose(p[shap_cols].sum(axis=1), p["proba_True"], atol=1e-5)
    code, _, err = run(capsys, "predict", tmp_path / "m", files / "test.csv", "--explain-class", "maybe")
    assert code == 1 and "not one of the classes" in err


# ---- X-7 serving ------------------------------------------------------------------------------
def test_x7_serving_returns_explanations_on_request():
    df = passengers(300)
    m = mw.train("regression", "ridge", df[FEATURES], df["Spend"], cv=0)
    m.compute_importance(df[FEATURES])
    mw.serve(m, name="explain-test")
    url = "http://127.0.0.1:8000/explain-test"
    records = json.loads(df[FEATURES].head(3).to_json(orient="records"))
    plain = requests.post(url, json={"instances": records}, timeout=60).json()
    assert "explanations" not in plain
    r = requests.post(url, json={"instances": records, "explain": True}, timeout=60).json()
    assert len(r["explanations"]) == 3
    row = r["explanations"][0]
    total = row["shap_base_value"] + sum(v for k, v in row.items() if k.startswith("shap_") and k != "shap_base_value")
    assert abs(total - r["predictions"][0]) < 1e-6


# ---- X-8 distributed tier -------------------------------------------------------------------------
def test_x8_distributed_model_is_explained(tmp_path):
    df = passengers(1500)
    path = tmp_path / "train.parquet"
    df[FEATURES + ["Transported"]].to_parquet(path)
    m = mw.train("classification", "xgboost", str(path), target="Transported", num_workers=1, explain=True)
    assert m.tier == "distributed" and m.explanation["method"] == "TreeSHAP"
    table = m.explain(df[FEATURES].head(10))
    shap_cols = [c for c in table.columns if c.startswith("shap_") and c != ex.CLASS_COLUMN]
    np.testing.assert_allclose(table[shap_cols].sum(axis=1), m.predict_proba(df[FEATURES].head(10))[:, 1],
                               atol=1e-4)


def test_x1_missing_shap_names_the_install_command(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "shap":
            raise ImportError("no shap")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match=r"medley-waters\[explain\]"):
        ex.require_shap()
