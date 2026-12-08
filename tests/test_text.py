"""Acceptance tests for SPEC section N (text: sentence embeddings, fine-tuned language models).

The models are tiny and randomly initialised, built locally (tests/_tiny_text_models.py),
so these tests need no download. They check the contracts, not accuracy.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import ray

import medley_waters as mw
from medley_waters.cli import main
from medley_waters.core import REGISTRY, Paradigm
from medley_waters.data import build_preprocessor
from medley_waters.ray_backend.auto import text_check

sys.path.insert(0, str(Path(__file__).parent))
import _tiny_text_models as tiny  # noqa: E402

needs_text = pytest.mark.skipif(
    not (__import__("importlib").util.find_spec("sentence_transformers")
         and __import__("importlib").util.find_spec("transformers")),
    reason='needs the "text" extra')


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    pytest.importorskip("sentence_transformers")
    return tiny.build(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="module")
def tweets():
    return tiny.tweets(160)


# ---- N-1 representations; D-3 unchanged by default --------------------------------------
def test_n1_default_preprocessing_is_tfidf_only():
    prep = build_preprocessor({"t": "text", "x": "numeric"}, needs_scaling=True, accepts_sparse=True)
    assert [p[0] for p in prep.transformers] == ["numeric", "text_t"]


@needs_text
def test_n1_embeddings_and_both(models):
    _, st = models
    for tf, parts in (("embeddings", ["embed_t"]), ("both", ["text_t", "embed_t"])):
        prep = build_preprocessor({"t": "text"}, needs_scaling=False, accepts_sparse=False,
                                  text_features=tf, embedding_model=st)
        assert [p[0] for p in prep.transformers] == parts
    df = pd.DataFrame({"t": ["fire on the road", "happy sunny day", "fire", None]})
    out = build_preprocessor({"t": "text"}, needs_scaling=False, accepts_sparse=False,
                             text_features="embeddings", embedding_model=st).fit_transform(df)
    assert out.shape == (4, 32) and np.isfinite(out).all()


def test_n1_unknown_option_refused():
    from medley_waters.text.embed import resolve_text_features

    with pytest.raises(ValueError, match="text_features"):
        resolve_text_features("bert")


def test_n1_without_the_extra_text_stays_tfidf(monkeypatch, tweets):
    import medley_waters.text.embed as embed

    monkeypatch.setattr(embed, "embeddings_installed", lambda: False)
    with pytest.raises(ImportError, match=r"medley-waters\[text\]"):
        embed.resolve_text_features("both")
    X, y = tweets.drop(columns="target"), tweets["target"]
    tf, report = text_check(Paradigm.CLASSIFICATION, X, y, metric="f1_macro",
                            available={"lightgbm", "logistic_regression"}, train_kwargs={})
    assert tf == "tfidf" and "medley-waters[text]" in report["note"]


# ---- N-2 the check ----------------------------------------------------------------------
def test_n2_no_text_column_costs_nothing(monkeypatch):
    import medley_waters.ray_backend.auto as auto

    monkeypatch.setattr(auto, "train", lambda *a, **k: pytest.fail("no training expected"))
    X = pd.DataFrame({"a": np.arange(50.0), "b": ["x", "y"] * 25})
    assert text_check(Paradigm.CLASSIFICATION, X, np.arange(50) % 2, metric="f1_macro",
                      available={"lightgbm", "logistic_regression"}, train_kwargs={}) == ("tfidf", None)


@needs_text
def test_n2_check_scores_variants_and_records_choice(models, tweets):
    _, st = models
    model, board = mw.auto_train("classification", tweets, target="target", embedding_model=st,
                                 candidates=["logistic_regression", "lightgbm"], ensemble=False)
    tc = model.info()["text_check"]
    assert tc["text_columns"] == ["text"]
    assert set(tc["scores"]) == {"tfidf", "both", "embeddings"}
    assert tc["chosen"] in ("tfidf", "both", "embeddings")
    gains = {k: v for k, v in tc["gains"].items()}
    assert (tc["chosen"] == "tfidf") == all(g <= 0 for g in gains.values())
    assert model.info()["text_features"]["features"] == tc["chosen"]
    json.dumps(model.info())  # A-4


@needs_text
def test_n2_explicit_choice_skips_the_check(models, tweets):
    _, st = models
    model, _ = mw.auto_train("classification", tweets, target="target", embedding_model=st,
                             text_features="both", candidates=["logistic_regression"],
                             ensemble=False)
    assert model.info()["text_check"] is None
    assert model.info()["text_features"] == {"features": "both", "model": st}


# ---- N-3 cache ---------------------------------------------------------------------------
@needs_text
def test_n3_each_text_is_encoded_once(models, monkeypatch):
    import medley_waters.text.embed as embed

    _, st = models
    embed.clear_cache()
    calls = []
    model = embed._model(st)
    real = model.encode
    monkeypatch.setattr(model, "encode", lambda texts, **k: calls.append(list(texts)) or real(texts, **k))
    a = embed.embed(["fire on the road", "happy day", "fire on the road"], st)
    b = embed.embed(["happy day", "fire on the road"], st)
    assert calls == [["fire on the road", "happy day"]]
    assert np.allclose(a[0], b[1]) and np.allclose(a[0], a[2])
    snap = embed.prime(["rain in the city"], st)
    embed.clear_cache()
    embed.install(snap)
    embed.embed(["rain in the city"], st)
    assert len(calls) == 2  # primed: no new encode


# ---- N-4 serving / persistence ------------------------------------------------------------
@needs_text
def test_n4_embedding_model_saves_and_predicts_raw_rows(models, tweets, tmp_path):
    _, st = models
    m = mw.train("classification", "logistic_regression", tweets, target="target",
                 text_features="both", embedding_model=st, explain=True)
    cols = {r["feature"] for r in m.explanation["by_column"]}
    assert "text" in cols  # X-3: TF-IDF terms and embedding dimensions sum back to "text"
    m.save(tmp_path / "m")
    loaded = mw.load(tmp_path / "m")
    X = tweets.drop(columns="target").head(7)
    assert list(loaded.predict(X)) == list(m.predict(X))


# ---- N-6 fine-tuned language model --------------------------------------------------------
def test_n6_rows_as_text():
    from medley_waters.text.finetune import rows_as_text

    df = pd.DataFrame({"text": ["big fire", "nice day"], "keyword": ["fire", None], "n": [1, 2]})
    assert rows_as_text(df, ["text", "keyword", "n"]) == [
        "text: big fire | keyword: fire | n: 1", "text: nice day | n: 2"]
    assert rows_as_text(df, ["text"]) == ["big fire", "nice day"]


def test_n6_registered_and_declared():
    for p in ("classification", "regression"):
        spec = REGISTRY.get(p, "text_transformer")
        assert spec.whole_node and spec.gpu is not None and spec.native_multilabel
    assert "text_transformer" not in mw.ray_backend.auto.SHORTLIST[Paradigm.CLASSIFICATION]


@needs_text
def test_n6_text_transformer_binary_saves_and_serves_labels(models, tweets, tmp_path):
    lm, _ = models
    data = tweets.assign(target=np.where(tweets["target"] == 1, "yes", "no"))
    m = mw.train("classification", "text_transformer", data, target="target", cv=3,
                 params={"model_name": lm, "epochs": 3, "learning_rate": 1e-3})
    assert m.info()["text_features"] == {"features": "fine-tuned language model", "model": lm}
    assert m.oof is not None and m.oof.shape == (len(data), 2)
    assert m.estimator.device_used_ == "cpu"
    X = data.drop(columns="target").head(6)
    p = m.predict_proba(X)
    assert p.shape == (6, 2) and np.allclose(p.sum(axis=1), 1)
    assert set(m.predict(X)) <= {"yes", "no"}
    m.save(tmp_path / "lm")
    loaded = mw.load(tmp_path / "lm")
    assert np.allclose(loaded.predict_proba(X), p, atol=1e-5)
    # D-5: records without the id column
    recs = X.drop(columns="id").to_dict(orient="records")
    assert len(loaded.predict(recs)) == 6


@needs_text
def test_n6_text_transformer_regression_and_multilabel(models, tweets):
    lm, _ = models
    y = tweets["target"] * 10.0 + np.arange(len(tweets)) % 3
    m = mw.train("regression", "text_transformer", tweets.drop(columns="target"), y, cv=0,
                 params={"model_name": lm, "epochs": 1})
    assert m.predict(tweets.drop(columns="target").head(3)).dtype.kind == "f"
    labels = [["a", "b"] if t else ["c"] for t in tweets["target"]]
    m = mw.train("classification", "text_transformer", tweets[["text"]], labels, cv=0,
                 params={"model_name": lm, "epochs": 1})
    assert m.info()["task"] == "multilabel"
    assert m.predict_proba(tweets[["text"]].head(4)).shape == (4, 3)


@needs_text
def test_n6_opt_in_candidate_competes(models, tweets):
    lm, st = models
    model, board = mw.auto_train("classification", tweets, target="target", text_model=lm,
                                 embedding_model=st, text_features="tfidf", metric="f1",
                                 candidates=["logistic_regression"], ensemble_size=2)
    assert "text_transformer" in set(board["algorithm"])
    row = board[board["algorithm"] == "text_transformer"].iloc[0]
    assert 0 <= row["f1"] <= 1


# ---- N-7 resources ------------------------------------------------------------------------
def test_n7_language_model_takes_a_whole_node():
    from medley_waters.ray_backend.train import refit_resources, trial_cpus

    lm = REGISTRY.get("classification", "text_transformer")
    # Earlier tests' workers can take a moment to hand their CPUs back (seen on Windows CI),
    # so wait for an idle node rather than compare two readings of a moving value.
    import time

    deadline = time.monotonic() + 30
    while ray.available_resources().get("CPU", 0) < 4 and time.monotonic() < deadline:
        time.sleep(0.2)
    free = int(ray.available_resources().get("CPU", 0))
    assert trial_cpus(lm) == max(1, min(4, free))  # every free CPU of the node, at most 4 here
    assert trial_cpus(REGISTRY.get("classification", "logistic_regression")) == 1
    assert refit_resources(lm, {"device": "auto"}) == {"num_gpus": 0, "num_cpus": trial_cpus(lm)}

    @ray.remote(num_cpus=1)
    class Busy:  # e.g. a serving replica holding a CPU: the trial must still fit
        def ping(self):
            return 1

    busy = Busy.remote()
    ray.get(busy.ping.remote())
    assert trial_cpus(lm) <= max(1, int(ray.available_resources().get("CPU", 0)))
    ray.kill(busy)


# ---- binary f1 (C-4) ----------------------------------------------------------------------
def test_c4_binary_f1_and_refusal_for_multiclass():
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=300, random_state=0)
    m = mw.train("classification", "logistic_regression", X, np.where(y == 1, "pos", "neg"),
                 metric="f1")
    from sklearn.metrics import f1_score

    assert 0 < m.metrics["f1"] <= 1 and "f1" in m.metrics
    pred = m.predict(X)
    assert f1_score(y == 1, pred == "pos") > 0
    with pytest.raises(ValueError, match="binary"):
        mw.train("classification", "logistic_regression", X, np.arange(300) % 3, metric="f1")


# ---- L: CLI --------------------------------------------------------------------------------
def test_cli_text_model_needs_auto(tmp_path, tweets, capsys):
    path = tmp_path / "t.csv"
    tweets.to_csv(path, index=False)
    code = main(["train", str(path), "-t", "target", "-a", "logistic_regression", "--text-model"])
    assert code == 1 and "--algorithm text_transformer" in capsys.readouterr().err


@needs_text
def test_cli_text_features_and_summary(tmp_path, tweets, models, capsys):
    _, st = models
    path = tmp_path / "t.csv"
    tweets.to_csv(path, index=False)
    code = main(["train", str(path), "-t", "target", "--candidates", "logistic_regression,lightgbm",
                 "--embedding-model", st, "--no-ensemble", "-o", str(tmp_path / "m")])
    out = capsys.readouterr().out
    assert code == 0 and "text check (text):" in out
    info = json.loads((tmp_path / "m" / "report.json").read_text())
    assert info["text_check"]["chosen"] == (info["text_features"] or {}).get("features", "tfidf")
