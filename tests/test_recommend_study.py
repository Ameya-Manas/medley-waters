"""Acceptance tests for SPEC U-31 .. U-35: scoring on later events, learning from recent events, a
second stage taught on an earlier period, and the study with its locked part."""
import json

import numpy as np
import pandas as pd
import pytest

from medley_waters.recommend import load_recommender, make_model, run_study, score_later, train_recommender
from medley_waters.recommend import recommender as recommender_module
from medley_waters.recommend.data import load_interactions
from medley_waters.recommend.periods import take_period
from medley_waters.recommend.study import StudyError, _compare, why_not

DAY = 86_400


def events(n_users=260, n_items=80, per_user=14, turn=None, seed=0):
    """Each user likes one of four groups of items. With ``turn`` (a share of the time), the items that
    belong together are shuffled at that moment, so older events mislead."""
    rng = np.random.default_rng(seed)
    old, new = rng.permutation(n_items) % 4, rng.permutation(n_items) % 4
    rows = []
    for u in range(n_users):
        t = np.sort(rng.uniform(0, 1, per_user))
        seen = set()
        for x in t:
            group = new if turn is not None and x > turn else old
            pool = [i for i in range(n_items) if i not in seen and (group[i] == u % 4 or rng.random() < 0.1)]
            i = int(rng.choice(pool))
            seen.add(i)
            rows.append((f"u{u}", f"i{i}", int(1_700_000_000 + x * 300 * DAY)))
    return pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp"]).sort_values("timestamp", ignore_index=True)


def test_u31_later_events_are_scored_like_the_split_in_training():
    df = events()
    whole = train_recommender(df, algorithm="item_knn", stage2="off", repeats="off")
    cut = whole.report["validation"]["cut"]
    early = train_recommender(df[df.timestamp < cut], algorithm="item_knn", stage2="off", repeats="off")
    later = score_later(early, df[df.timestamp >= cut])
    assert later.detail["users"] == whole.report["validation"]["eval_users"]
    for m in ("ndcg@10", "recall@10", "hit_rate@10", "coverage@10"):
        assert later.metrics[m] == pytest.approx(whole.report["metrics"][m], abs=1e-6)
    assert later.per_user["ndcg"].mean() == pytest.approx(later.metrics["ndcg@10"])
    # what they already had is no hit, somebody new is counted apart, and an unknown item is a miss
    more = pd.DataFrame({"user_id": ["u0", "u0", "nobody"], "item_id": [df.item_id[df.user_id == "u0"].iloc[0], "unknown", "i1"],
                         "timestamp": int(cut) + DAY})
    r = score_later(early, more)
    assert (r.detail["users"], r.detail["liked_pairs"], r.detail["liked_pairs_on_new_items"], r.detail["new_users"]) == (1, 1, 1, 1)
    assert r.metrics["ndcg@10"] == 0


def test_u32_recent_learns_from_the_latest_events_only():
    df = events(turn=0.5)
    inter = load_interactions(df)
    X, T = inter.matrix(), take_period(inter, repeats=False).times["first"]
    p = take_period(inter, repeats=False)
    keep = p.times["first"].data >= np.quantile(p.times["first"].data, 0.75)
    new = p.X.copy()
    new.data = new.data * keep
    new.eliminate_zeros()
    a = make_model("item_knn", {"recent": 0.25}).fit(p.X, p.times["first"])
    b = make_model("item_knn").fit(new)
    assert np.allclose(a.score(p.X[:20]), b.score(p.X[:20])) and a.params["recent"] == 0.25
    assert "recent" not in b.params
    for name in ("als", "bpr", "ease", "recent_popularity"):
        m = make_model(name, {"recent": 0.5}).fit(p.X, p.times["first"])
        assert np.isfinite(m.score(p.X[:20], np.arange(20))).all()
    with pytest.raises(ValueError, match="time column"):
        make_model("ease", {"recent": 0.5}).fit(X)
    with pytest.raises(ValueError, match="recent must be"):
        make_model("ease", {"recent": 0})
    assert T is not None


@pytest.mark.parametrize("repeats", [False, True])
def test_u25_the_period_before_ends_where_the_test_begins(repeats):
    df = events()
    if repeats:
        df = pd.concat([df, df.assign(timestamp=df.timestamp + 5 * DAY)], ignore_index=True)
    inter = load_interactions(df)
    test = take_period(inter, repeats=repeats)
    before = take_period(test.learn, repeats=repeats, split="time")
    assert before.detail["cut"] < test.detail["cut"]
    latest = test.learn.event_times if repeats else test.learn.times
    assert latest.max() < test.detail["cut"]
    assert (before.learn.event_times if repeats else before.learn.times).max() < before.detail["cut"]
    assert before.X.shape == test.X.shape and before.truth.nnz and before.X.nnz < test.X.nnz


def test_u25_second_stage_learns_before_the_period_that_judges_it():
    rec = train_recommender(events(), candidates=["item_knn", "ease", "als"], stage2="blend", repeats="off")
    assert rec.report["stage2"]["estimates"]["how"] == "learned on the period before the test"
    last = train_recommender(events(), candidates=["item_knn", "ease"], stage2="blend", split="last", repeats="off")
    assert "halves of the users" in last.report["stage2"]["estimates"]["how"]


def test_u33_study_keeps_what_helps_and_locks_the_latest_events(tmp_path, monkeypatch):
    df = events(turn=0.38, n_users=400, per_user=30, n_items=120)
    seen = []
    real = recommender_module.train_recommender

    def spy(interactions, **kw):
        seen.append((interactions.timestamp.max(), kw.get("configs")))
        return real(interactions, **kw)

    monkeypatch.setattr(recommender_module, "train_recommender", spy)
    r = run_study(df, folder=tmp_path / "s", neural="off", repeats="off")
    cut = np.quantile(df.timestamp, 0.8)
    assert [t < cut for t, _ in seen] == [True] * (len(seen) - 1) + [False]     # all but the last training
    kept = {e["algorithm"]: e["params"] for e in r["kept"]}
    assert any("recent" in p for p in kept.values()), r["experiments"]
    assert r["test"]["users"] > 100 and r["test"]["difference"] > 0 and r["delivered"] == "study"
    assert r["test"]["study"] > r["test"]["popular"]
    low, high = r["test"]["study_interval"]
    assert low < r["test"]["study"] < high
    for e in r["experiments"]:
        assert e["verdict"] != "kept" or (e["z"] > 2 and e["before"]["gain_pct"] > 0)
    rec = load_recommender(tmp_path / "s" / "model")
    assert len(rec.user_ids) == 400 and rec.report["study"]["verdict"] == r["verdict"]
    text = (tmp_path / "s" / "report.md").read_text(encoding="utf-8")
    assert r["verdict"] in text and "Just what is popular" in text and "--configs" in text
    log = [json.loads(line)["event"] for line in (tmp_path / "s" / "log.jsonl").read_text().splitlines()]
    assert log[0] == "started" and log.index("test") > log.index("mixed") > log.index("tried") and log[-1] == "finished"
    # the saved recommender is made of the settings that were scored, with the same weights
    parts = r["recipe"]["configs"]
    assert rec.report["algorithm"].startswith("blend(") and len(parts) == len(rec.model.components)
    assert np.allclose(rec.model.weights, [w for *_, w in parts], atol=1e-3)
    # the same events again: the report says that the locked part is no longer unseen
    from medley_waters.recommend.study import StudySettings, _Study

    assert _Study(df, None, None, StudySettings(), tmp_path / "s2", print)._earlier_tests() == 1


def test_u34_study_says_why_it_cannot_start(tmp_path):
    df = events(n_users=30)
    with pytest.raises(StudyError, match="needs at least 100"):
        run_study(df, folder=tmp_path / "a")
    with pytest.raises(StudyError, match="when each event was"):
        run_study(df.drop(columns="timestamp"), folder=tmp_path / "a")
    with pytest.raises(StudyError, match="no_such"):
        run_study(df, folder=tmp_path / "a", ideas=[{"algorithm": "no_such"}])
    with pytest.raises(StudyError, match="Unknown parameters"):
        run_study(df, folder=tmp_path / "a", ideas=[{"algorithm": "ease", "params": {"rge": 3}}])
    with pytest.raises(StudyError, match="one by one"):
        run_study(df, folder=tmp_path / "a", metric="coverage@10")
    assert not (tmp_path / "a").exists()
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "x").write_text("mine")
    with pytest.raises(StudyError, match="not empty"):
        run_study(df, folder=tmp_path / "b")
    names = dict(user_col="user_id", item_col="item_id")
    assert "users have events" in why_not(df, time_col="timestamp", **names)
    assert why_not(df, time_col=None, **names) == "there is no time column"
    assert why_not(events(), time_col="timestamp", **names) is None


def test_u33_a_gain_is_measured_per_user():
    old = np.array([0.1, 0.2, 0.3, 0.4])
    c = _compare(old + 0.1, old)
    assert c["gain_pct"] == 40.0 and _compare(old, old)["z"] == 0
    assert abs(_compare(old + np.array([0.3, -0.3, 0.3, -0.3]), old)["z"]) < 2


def test_u36_a_blend_with_given_weights():
    df = events()
    rec = train_recommender(df, configs=[("item_knn", {}, 3), ("ease", {"reg": 50}, 1)], repeats="off")
    assert rec.report["algorithm"] == "blend(item_knn+ease)" and list(rec.model.weights) == [0.75, 0.25]
    assert rec.report["metrics"]["ndcg@10"] > 0 and len(rec.recommend(user="u1")) == 10
    with pytest.raises(ValueError, match="two or more"):
        train_recommender(df, configs=[("ease", {}, 1)])
    with pytest.raises(ValueError, match="for all of them"):
        train_recommender(df, configs=[("ease", {}, 1), ("als", {})])


def test_u33_mix_adds_a_model_only_when_it_helps():
    from medley_waters.recommend.stage2 import Shortlist, mix
    import scipy.sparse as sp

    n = 60
    truth = sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) % 5)), shape=(n, 20))
    urow, items = np.repeat(np.arange(n), 20), np.tile(np.arange(20), n)
    hit = (items == urow % 5).astype(float)
    noise = np.random.default_rng(0).normal(size=(2, len(items)))
    good, half, bad = hit * 9, hit * 9 * (urow % 2), noise[0]
    def shortlist(*z):
        F = np.stack([c for s in z for c in (s, s)], axis=1).astype(np.float32)
        return Shortlist(urow, items, F, hit, truth, np.arange(n), np.ones(n), None)
    assert mix(shortlist(bad, good, half), "ndcg", 10).tolist() == [0, 1, 0]
    a, b = hit * 9 * (urow % 2) + noise[0], hit * 9 * (urow % 2 == 0) + noise[1]
    assert (mix(shortlist(a, b, bad), "ndcg", 10)[:2] > 0).all()


def test_u35_command_and_configs(tmp_path, capsys):
    from medley_waters.cli import main

    events().to_csv(tmp_path / "e.csv", index=False)
    assert main(["recommend", "study", str(tmp_path / "e.csv"), "-o", str(tmp_path / "s"), "--neural", "off", "--json",
                 "--try", '[["ease", {"reg": 50}]]', "--max-hours", "0.05"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert any(e["algorithm"] == "ease" and e["params"] == {"reg": 50} for e in r["experiments"])
    assert main(["recommend", "predict", str(tmp_path / "s" / "model"), "--user", "u1", "--json"]) == 0
    capsys.readouterr()
    assert main(["recommend", "train", str(tmp_path / "e.csv"), "-o", str(tmp_path / "m"), "--json", "--stage2", "off",
                 "--configs", '[["ease", {"reg": 50}], ["item_knn", {"recent": 0.5}]]']) == 0
    board = json.loads(capsys.readouterr().out)["leaderboard"]
    assert sorted((b["algorithm"], tuple(b["params"].items())) for b in board) == [
        ("ease", (("reg", 50),)), ("item_knn", (("recent", 0.5),))]
    assert main(["recommend", "train", str(tmp_path / "e.csv"), "--configs", '{"ease": 1}']) != 0
    with pytest.raises(ValueError, match="leave algorithm"):
        train_recommender(events(), configs=[("ease", {})], tune=3)
