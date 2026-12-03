"""Acceptance tests for SPEC section K (decision threshold tuning)."""
import json

import numpy as np
import pandas as pd
import pytest
import ray
import requests
from sklearn import metrics as skm
from sklearn.datasets import load_diabetes, make_classification, make_multilabel_classification

import medley_waters as mw
from medley_waters.cli import main
from medley_waters.ray_backend.threshold import (apply_rule, default_rule, label_scores, resolve_metric,
                                                 search)


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


def imbalanced(n=600, seed=0):
    X, y = make_classification(n_samples=n, n_features=8, n_informative=4, weights=[0.88],
                               flip_y=0.03, class_sep=0.6, random_state=seed)
    return X, np.where(y == 1, "yes", "no")


# ---- metrics used by the search match scikit-learn (C-4) --------------------------------
def test_label_scores_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 4, 500), rng.integers(0, 4, 500)
    s = label_scores("multiclass", y, p, 4)
    assert s["accuracy"] == pytest.approx(skm.accuracy_score(y, p))
    assert s["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(y, p))
    assert s["f1_macro"] == pytest.approx(skm.f1_score(y, p, average="macro"))
    Y, P = rng.integers(0, 2, (300, 5)), rng.integers(0, 2, (300, 5))
    s = label_scores("multilabel", Y, P, 5)
    for avg in ("micro", "macro", "samples"):
        assert s[f"f1_{avg}"] == pytest.approx(skm.f1_score(Y, P, average=avg, zero_division=0))
    assert s["hamming_loss"] == pytest.approx(skm.hamming_loss(Y, P))
    assert s["accuracy"] == pytest.approx(skm.accuracy_score(Y, P))


# ---- K-1 opt-in, classification only, checked before training ---------------------------
def test_k1_off_by_default_and_regression_refused():
    X, y = imbalanced(200)
    assert mw.train("classification", "logistic_regression", X, y).decision is None
    d = load_diabetes()
    with pytest.raises(ValueError, match="classification only"):
        mw.train("regression", "ridge", d.data, d.target, tune_threshold=True)
    with pytest.raises(ValueError, match="classification only"):
        mw.auto_train("regression", d.data, d.target, tune_threshold=True)


def test_k3_metric_resolution():
    assert resolve_metric("binary", True, "accuracy") == ("accuracy", None)
    metric, note = resolve_metric("binary", True, "roc_auc")
    assert metric == "f1_macro" and "roc_auc" in note
    assert resolve_metric("multilabel", "hamming_loss", "f1_macro")[0] == "hamming_loss"
    with pytest.raises(ValueError):
        resolve_metric("binary", "hamming_loss", "f1_macro")
    with pytest.raises(ValueError, match="Cannot tune"):  # refused before any training
        mw.train("classification", "logistic_regression", *imbalanced(100), tune_threshold="r2")


# ---- K-2 the rule per task ------------------------------------------------------------
def test_k2_binary_cutoff_moves_toward_minority():
    rng = np.random.default_rng(1)
    Y = (rng.random(2000) < 0.1).astype(int)
    p1 = np.clip(0.25 * Y + rng.normal(0.15, 0.08, 2000), 0, 1)  # positives rarely pass 0.5
    P = np.column_stack([1 - p1, p1])
    rule = search("binary", "f1_macro", Y, P)
    assert rule["threshold"] < 0.5
    tuned = label_scores("binary", Y, apply_rule(rule, P), 2)["f1_macro"]
    assert tuned > label_scores("binary", Y, apply_rule(default_rule("binary", 2), P), 2)["f1_macro"]


def test_k2_multiclass_weights_and_multilabel_cutoffs_shapes():
    rng = np.random.default_rng(2)
    P = rng.dirichlet(np.ones(3), 500)
    Y = P.argmax(axis=1)
    Y[:40] = 2
    rule = search("multiclass", "f1_macro", Y, P)
    assert rule["kind"] == "multiclass" and len(rule["class_weights"]) == 3
    assert max(rule["class_weights"]) == pytest.approx(1.0)
    PL = rng.random((300, 4))
    YL = (PL > 0.3).astype(int)
    rule = search("multilabel", "f1_micro", YL, PL)
    assert len(rule["thresholds"]) == 4
    assert all(0.2 < t < 0.4 for t in rule["thresholds"])


# ---- K-3/K-4/K-5 end to end: binary ------------------------------------------------------
def test_k5_binary_rule_is_saved_and_used_everywhere(tmp_path):
    X, y = imbalanced()
    m = mw.train("classification", "logistic_regression", X, y, tune_threshold="f1_macro")
    d = m.decision
    assert d["kind"] == "binary" and d["metric"] == "f1_macro"
    assert {"score_default", "score_tuned", "score_tuned_in_sample", "applied"} <= set(d)
    json.dumps(m.info())  # A-4
    expected = np.where(m.predict_proba(X)[:, 1] >= d["threshold"], "yes", "no") if d["applied"] \
        else m.estimator.predict(X)
    np.testing.assert_array_equal(m.predict(X), expected)
    m.save(tmp_path / "m")
    loaded = mw.load(tmp_path / "m")
    assert loaded.decision == json.loads(json.dumps(d))
    np.testing.assert_array_equal(loaded.predict(X), m.predict(X))
    frame = loaded.predict_frame(pd.DataFrame(X).add_prefix("x"))
    np.testing.assert_array_equal(frame["prediction"], m.predict(X))


def test_k5_rule_changes_predictions_when_applied():
    # forced rule: makes sure predict really uses it, whatever the data's tuning outcome
    X, y = imbalanced(300)
    m = mw.train("classification", "logistic_regression", X, y)
    m.decision = {"kind": "binary", "threshold": 0.05, "applied": True}
    assert (m.predict(X) == "yes").sum() > (m.estimator.predict(X) == "yes").sum()


def test_k4_default_kept_when_no_gain():
    # perfectly separable: the default rule is already perfect, nothing can strictly beat it
    X = np.r_[np.zeros((100, 2)), np.ones((100, 2)) * 10]
    y = np.r_[np.zeros(100, int), np.ones(100, int)]
    m = mw.train("classification", "logistic_regression", X, y, tune_threshold=True)
    assert m.decision["applied"] is False and "default" in m.decision["note"]
    np.testing.assert_array_equal(m.predict(X), m.estimator.predict(X))


def test_k7_holdout_keeps_default_with_reason():
    X, y = imbalanced(300)
    m = mw.train("classification", "logistic_regression", X, y, cv=0, tune_threshold=True)
    assert m.decision["applied"] is False and "cross-validation" in m.decision["note"]


# ---- multi-class and multi-label --------------------------------------------------------
def test_k2_multiclass_end_to_end():
    X, y = make_classification(n_samples=600, n_classes=3, n_informative=5, weights=[0.7, 0.2, 0.1],
                               random_state=3)
    m = mw.train("classification", "logistic_regression", X, y, tune_threshold=True)
    assert m.decision["kind"] == "multiclass" and len(m.decision["class_weights"]) == 3
    if m.decision["applied"]:
        w = np.asarray(m.decision["class_weights"])
        np.testing.assert_array_equal(m.predict(X), (m.predict_proba(X) * w).argmax(axis=1))


def test_k2_multilabel_end_to_end():
    X, Y = make_multilabel_classification(n_samples=400, n_classes=4, random_state=4)
    Y = pd.DataFrame(Y, columns=["a", "b", "c", "d"])
    m = mw.train("classification", "logistic_regression", X, Y, tune_threshold="f1_micro")
    assert m.decision["kind"] == "multilabel" and len(m.decision["thresholds"]) == 4
    pred = m.predict(X)
    assert pred.shape == (400, 4)
    if m.decision["applied"]:
        t = np.asarray(m.decision["thresholds"])
        np.testing.assert_array_equal(pred, (m.predict_proba(X) >= t).astype(int))


# ---- K-6 ensembles ---------------------------------------------------------------------
def test_k6_auto_train_tunes_final_model_including_ensembles():
    X, y = imbalanced(500, seed=5)
    m, board = mw.auto_train("classification", X, y, candidates=["logistic_regression", "random_forest",
                                                                 "lightgbm"], tune_threshold=True)
    assert m.decision is not None and m.oof is not None and "score_tuned" in m.decision
    assert board["algorithm"].str.contains("tuned threshold").any()


def test_k6_stack_ensemble_keeps_oof():
    from medley_waters.core.targets import TargetEncoder
    from medley_waters.ray_backend.ensemble import choose_combiner

    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 300)
    oofs = [np.column_stack([1 - p, p]) for p in (np.clip(y * 0.4 + rng.random(300) * 0.6, 0, 1)
                                                  for _ in range(3))]
    choice = choose_combiner(TargetEncoder().fit(y, "classification"), y, oofs, "f1_macro")
    assert choice["oof"].shape == (300, 2)


# ---- K-5 serving and CLI -----------------------------------------------------------------
def test_k5_serving_applies_rule():
    X, y = imbalanced(300)
    m = mw.train("classification", "logistic_regression", X, y)
    m.decision = {"kind": "binary", "threshold": 0.05, "applied": True}
    mw.serve(m, name="threshold-test")
    r = requests.post("http://127.0.0.1:8000/threshold-test",
                      json={"instances": X[:50].tolist()}, timeout=30).json()
    assert r["predictions"] == m.predict(X[:50]).tolist()


def test_k1_cli(tmp_path, capsys):
    X, y = imbalanced(400)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]).assign(churned=y)
    df.to_csv(tmp_path / "d.csv", index=False)
    code = main(["train", str(tmp_path / "d.csv"), "--target", "churned", "-a", "logistic_regression",
                 "--tune-threshold", "-o", str(tmp_path / "m")])
    out = capsys.readouterr().out
    assert code == 0 and "threshold tuning" in out
    info = json.loads((tmp_path / "m" / "report.json").read_text())
    assert info["threshold"]["metric"] == "f1_macro"
    assert main(["predict", str(tmp_path / "m"), str(tmp_path / "d.csv"), "-o", str(tmp_path / "p.csv")]) == 0
    p = pd.read_csv(tmp_path / "p.csv")
    np.testing.assert_array_equal(p["churned"].to_numpy(), mw.load(tmp_path / "m").predict(df).astype(str))

    load_diabetes(as_frame=True).frame.to_csv(tmp_path / "r.csv", index=False)
    capsys.readouterr()
    assert main(["train", str(tmp_path / "r.csv"), "--target", "target", "--tune-threshold"]) == 1
    assert "classification" in capsys.readouterr().err
