"""Acceptance tests for SPEC section U (recommendation) and L-12 (`mw recommend`)."""
import asyncio
import json

import numpy as np
import pandas as pd
import pytest
import ray
import scipy.sparse as sp

from medley_waters.cli import main
from medley_waters.recommend import (Recommender, detect_columns, detect_feedback, load_interactions,
                                     load_recommender, make_model, ranking_metrics, split_interactions,
                                     train_recommender)
from medley_waters.recommend.data import default_threshold
from medley_waters.recommend.evaluate import top_k
from medley_waters.recommend.models import ALGORITHMS, MODELS

GENRES = ["space", "western", "romance", "horror"]


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


def make_log(n_users=240, n_items=80, per_user=14, seed=0, ratings=True):
    """Users each like one genre (items are dealt round-robin to the 4 genres); 85% of
    their events are in their genre. Ratings: 4-5 in genre, 1-2 outside."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        g = u % 4
        own = [i for i in range(n_items) if i % 4 == g]
        other = [i for i in range(n_items) if i % 4 != g]
        n_own = int(per_user * 0.85)
        picks = list(rng.choice(own, n_own, replace=False)) + list(rng.choice(other, per_user - n_own, replace=False))
        for j, it in enumerate(picks):
            liked = it % 4 == g
            rows.append({"customerId": f"c{u:03d}", "product_code": f"p{it:03d}",
                         "stars": int(rng.integers(4, 6) if liked else rng.integers(1, 3)),
                         "event_time": 1_700_000_000 + int(rng.integers(0, 10_000_000))})
    df = pd.DataFrame(rows)
    if not ratings:
        df = df.drop(columns="stars")
    return df


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("rec")
    log = make_log()
    log.to_csv(d / "ratings.csv", index=False)
    items = pd.DataFrame({"product_code": [f"p{i:03d}" for i in range(84)],
                          "title": [f"{GENRES[i % 4]} story number {i}" for i in range(84)],
                          "genre": [GENRES[i % 4] for i in range(84)]})
    items.to_csv(d / "items.csv", index=False)  # p080..p083 have no events: cold items
    users = pd.DataFrame({"customerId": [f"c{u:03d}" for u in range(260)],
                          "favourite": [GENRES[u % 4] for u in range(260)]})
    users.to_csv(d / "users.csv", index=False)
    clicks = make_log(ratings=False)
    clicks["clicked"] = 1
    clicks.loc[clicks.index % 7 == 0, "clicked"] = 0
    clicks.to_csv(d / "clicks.csv", index=False)
    return d


# ---- U-1 columns -------------------------------------------------------------------------------
def test_u1_detects_columns_by_name_and_position():
    df = pd.DataFrame({"Movie ID": [1], "rating": [4.0], "UserId": [3], "time_stamp": [5]})
    c = detect_columns(df)
    assert (c.user, c.item, c.value, c.time) == ("UserId", "Movie ID", "rating", "time_stamp")
    df2 = pd.DataFrame({"a": ["x"], "b": ["y"], "when": pd.to_datetime(["2024-01-01"]), "plays": [3]})
    c2 = detect_columns(df2)
    assert (c2.user, c2.item, c2.time, c2.value) == ("a", "b", "when", "plays")
    with pytest.raises(KeyError):
        detect_columns(df, user_col="nope")


def test_u1_drops_rows_with_missing_ids(tmp_path):
    df = pd.DataFrame({"user": ["a", None, "b", "a"], "item": ["x", "y", None, "z"]})
    inter = load_interactions(df)
    assert len(inter.users) == 2 and inter.dropped == {"missing_id": 2}


# ---- U-2 feedback ------------------------------------------------------------------------------
@pytest.mark.parametrize("values, name, feedback", [
    (None, None, "implicit"),
    ([1, 2, 3, 4, 5] * 3, "rating", "explicit"),
    ([0.5, 1.5, 3.0, 4.5], "x", "explicit"),
    ([0, 1, 1, 0], "rating", "implicit"),          # 0/1 is a click, whatever its name
    ([True, False], "liked", "implicit"),
    ([1, 3, 250, 17, 4000], "x", "implicit"),     # amounts
    ([1, 2, 3], "plays", "implicit"),
    (["view", "cart"], "event", "implicit"),
])
def test_u2_explicit_or_implicit(values, name, feedback):
    s = None if values is None else pd.Series(values, name=name)
    assert detect_feedback(s, name)["feedback"] == feedback


def test_u2_default_threshold():
    assert default_threshold(1, 5, np.arange(1, 6)) == 4 and default_threshold(0.5, 5) == 4 and default_threshold(1, 10) == 8
    assert default_threshold(1, 10, np.array([1, 3.5, 7.5, 10])) == 7.5


def test_u2_liked_pairs_and_zero_clicks(files):
    inter = load_interactions(files / "ratings.csv")
    assert inter.feedback["feedback"] == "explicit" and inter.feedback["positive_threshold"] == 4
    assert inter.relevant.sum() < len(inter.relevant)          # 1-2 star ratings are not liked
    clicks = load_interactions(files / "clicks.csv")
    assert clicks.feedback["feedback"] == "implicit" and clicks.dropped["not_positive"] > 0
    assert clicks.relevant.all()


# ---- U-3 aggregation ---------------------------------------------------------------------------
def test_u3_aggregates_repeats():
    df = pd.DataFrame({"user": ["a", "a", "a", "b"], "item": ["x", "x", "x", "x"], "ts": [3, 1, 2, 5]})
    inter = load_interactions(df)
    assert len(inter.users) == 2
    a = inter.user_ids.tolist().index("a")
    w = inter.weights[inter.users == a][0]
    assert w == pytest.approx(2.0)  # log2(1 + 3)
    assert inter.times[inter.users == a][0] == 1
    r = pd.DataFrame({"user": ["a", "a"], "item": ["x", "x"], "rating": [2, 5], "ts": [1, 2]})
    ri = load_interactions(r)
    assert ri.relevant.tolist() == [True]  # the latest rating (5) counts


# ---- U-4 ids ------------------------------------------------------------------------------------
def test_u4_ids_keep_their_spelling(tmp_path):
    rows = [(f"{u:03d}", f"{i:04d}") for u in range(30) for i in range(u % 5, u % 5 + 6)]
    pd.DataFrame(rows, columns=["user_id", "item_id"]).to_csv(tmp_path / "log.csv", index=False)
    rec = train_recommender(tmp_path / "log.csv", algorithm="item_knn", split="random")
    out = rec.recommend("007", k=3)
    assert out.columns.tolist() == ["user_id", "rank", "item_id", "score"]
    assert out["user_id"].iloc[0] == "007" and all(len(i) == 4 for i in out["item_id"])
    assert out.attrs["source"] == "history"
    assert rec.recommend(7, k=3).attrs["source"] == "popular"   # 7 is not "007": text compare


# ---- U-6 split ----------------------------------------------------------------------------------
def test_u6_time_split_tests_on_the_future(files):
    inter = load_interactions(files / "ratings.csv")
    s = split_interactions(inter)
    assert s.scheme == "time"
    assert inter.times[s.train].max() < inter.times[s.test].min()
    assert 0.15 < s.test.mean() < 0.25


def test_u6_random_split_per_user():
    df = make_log().drop(columns="event_time")
    inter = load_interactions(df)
    s = split_interactions(inter, seed=1)
    assert s.scheme == "random"
    per_user = np.bincount(inter.users[s.test], minlength=inter.n_users)
    assert (per_user >= 1).all() and (per_user <= 4).all()


# ---- U-7 algorithms ----------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(MODELS))
def test_u7_every_model_scores_histories(name, monkeypatch):
    df = make_log(ratings=False)
    inter = load_interactions(df.drop(columns="event_time"))
    X = inter.matrix()
    times = sp.csr_matrix((np.arange(X.nnz, dtype=float), X.indices, X.indptr), shape=X.shape)
    seq = {"epochs": 40, "dim": 32, "max_len": 20, "lr": 0.005, "dropout": 0.1}
    fast = {"sasrec": seq, "hstu": {**seq, "epochs": 100},
            "two_tower": {"epochs": 15}}.get(name, {})
    m = make_model(name, fast).fit(X, times if ALGORITHMS[name].get("needs_time") else None)
    S = m.score(X[:8], np.arange(8))
    assert S.shape == (8, inter.n_items) and np.isfinite(S).all()
    # sequential models learn order, not genres, from this log (U-18 / U-28 tests cover them)
    if name not in ("popularity", "recent_popularity") and not ALGORITHMS[name].get("needs_time"):
        # fold-in: a history from one genre ranks that genre first
        code = {v: i for i, v in enumerate(inter.item_ids)}
        hist = [code[f"p{i:03d}"] for i in (0, 4, 8, 12, 16)]
        H = sp.csr_matrix((np.ones(5, np.float32), (np.zeros(5, int), hist)), shape=(1, inter.n_items))
        s = m.score(H)[0]
        s[hist] = -np.inf
        best = [inter.item_ids[i] for i in np.argsort(-s)[:5]]
        assert sum(int(b[1:]) % 4 == 0 for b in best) >= 4, (name, best)


def test_u7_unknown_algorithm_and_params():
    with pytest.raises(ValueError, match="options"):
        make_model("svd++")
    with pytest.raises(ValueError, match="valid"):
        make_model("als", {"factorz": 3})


# ---- U-8 metrics --------------------------------------------------------------------------------
def test_u8_ranking_metrics_by_hand():
    truth = sp.csr_matrix(np.array([[1, 0, 0, 1, 0], [0, 0, 1, 0, 0]], dtype=np.float32))
    top = np.array([[0, 1], [3, 4]])
    m = ranking_metrics(top, truth, 2, n_allowed=5)
    assert m["recall@2"] == pytest.approx(0.25)          # user 0: 1 of min(2, 2); user 1: 0
    assert m["precision@2"] == pytest.approx(0.25)
    assert m["hit_rate@2"] == pytest.approx(0.5)
    assert m["ndcg@2"] == pytest.approx((1 / (1 + 1 / np.log2(3))) / 2)
    assert m["coverage@2"] == pytest.approx(4 / 5)
    idx, vals = top_k(np.array([[0.1, 0.9, -np.inf, 0.5]]), 2)
    assert idx.tolist() == [[1, 3]]


# ---- U-9, U-14 auto mode, outputs ----------------------------------------------------------------
@pytest.fixture(scope="module")
def trained(files, tmp_path_factory):
    rec = train_recommender(files / "ratings.csv", items=files / "items.csv", users=files / "users.csv",
                            item_text="tfidf", cold_weight=1.0)
    out = tmp_path_factory.mktemp("model") / "rec"
    rec.save(out)
    return rec, out


def test_u9_auto_compares_all_and_beats_popularity(trained):
    rec, _ = trained
    r = rec.report
    firsts = [row for row in r["leaderboard"] if "note" not in row]   # not the U-25 estimates
    names = [row["algorithm"] for row in firsts]
    # tests run with MW_NEURAL=off (conftest): the neural models are checked below; 84 items:
    # no sparse EASE (U-24); ratings: no repeats (U-22)
    assert set(names) == {n for n, a in ALGORITHMS.items() if not a.get("neural") and not a.get("opt_in")
                          and not a.get("needs_repeats") and not a.get("min_items")}
    assert r["validation"]["scheme"] == "time" and r["validation"]["eval_users"] > 50
    assert r["metrics"]["ndcg@10"] >= max(row["ndcg@10"] for row in firsts) - 1e-12
    assert r["metrics"]["ndcg@10"] > r["baseline"]["ndcg@10"]


def test_u9_ease_skipped_for_big_catalogues(files, monkeypatch):
    monkeypatch.setitem(ALGORITHMS["ease"], "max_items", 10)
    rec = train_recommender(files / "ratings.csv", candidates=None, item_text="off",
                            max_eval_users=50)
    assert "ease" not in [r["algorithm"] for r in rec.report["leaderboard"]]


def test_u9_tune_adds_settings(files):
    rec = train_recommender(files / "ratings.csv", algorithm="item_knn", tune=2)
    assert len(rec.report["leaderboard"]) == 3


def test_u14_save_load_and_report(trained):
    rec, out = trained
    for f in ("recommender.pkl", "recommender.json", "report.json", "leaderboard.csv"):
        assert (out / f).exists()
    r = json.loads((out / "report.json").read_text())
    assert r["data"]["columns"] == {"user": "customerId", "item": "product_code", "value": "stars",
                                    "time": "event_time"}
    assert r["data"]["feedback"] == "explicit" and "reason" in r["data"]
    again = load_recommender(out)
    assert again.recommend("c001", k=5)["product_code"].tolist() == rec.recommend("c001", k=5)["product_code"].tolist()


def test_u4_u14_recommendations_leave_out_seen(trained, files):
    rec, _ = trained
    log = pd.read_csv(files / "ratings.csv")
    seen = set(log.loc[log.customerId == "c002", "product_code"])
    out = rec.recommend("c002", k=10, with_columns=["genre"])
    assert not seen & set(out["product_code"])
    assert (out["genre"] == "romance").sum() >= 7          # c002 likes genre 2
    with_seen = rec.recommend("c002", k=10, exclude_seen=False)
    assert seen & set(with_seen["product_code"])


# ---- U-12, U-13 cold start ----------------------------------------------------------------------
def test_u12_new_items_borrow_scores_by_content(trained):
    rec, _ = trained
    assert rec.cold is not None and len(rec.cold.items) == 4    # p080..p083
    s, _, _ = rec._scores_for(user="c000")
    code = rec.item_code
    # p080 is a "space" item (genre 0): c000 (space fan) scores it above the romance one p082
    assert s[code["p080"]] > s[code["p082"]]
    sim = rec.similar("p081", k=5, with_columns=["genre"])
    assert sim.attrs["source"] == "content" and (sim["genre"] == "western").all()


def test_u13_new_users(trained):
    rec, _ = trained
    out = rec.recommend("stranger", k=5)
    assert out.attrs["source"] == "popular" and len(out) == 5
    cu = rec.report["cold_users"]
    assert cu is None or "popularity" in cu


def test_u13_user_file_used_only_when_better(trained):
    rec, _ = trained
    cu = rec.report["cold_users"]
    if cu and "similar_users" in cu:
        assert rec.cold_user_strategy == cu["chosen"]


def test_u7_anonymous_history(trained):
    rec, _ = trained
    out = rec.recommend(items=["p001", "p005", "p009"], k=5, with_columns=["genre"])
    assert "customerId" not in out.columns and (out["genre"] == "western").sum() >= 4
    assert not {"p001", "p005", "p009"} & set(out["product_code"])


# ---- U-15 serving --------------------------------------------------------------------------------
def test_u15_serve(trained):
    from ray import serve

    from medley_waters.recommend.serving import serve_recommender

    rec, out = trained
    h = serve_recommender(out, name="rec-test")
    try:
        r = h.handle.remote({"user": "c001", "k": 3}).result()
        assert len(r["recommendations"]) == 3 and r["source"] == "history"
        r = h.handle.remote({"similar_to": "p000", "k": 2}).result()
        assert len(r["recommendations"]) == 2
        r = h.handle.remote({"users": ["c001", "c002"], "k": 2}).result()
        assert {x["customerId"] for x in r["recommendations"]} == {"c001", "c002"}
        assert "error" in h.handle.remote({"nothing": 1}).result()
    finally:
        serve.shutdown()


# ---- L-12 CLI ------------------------------------------------------------------------------------
def test_l12_cli(files, tmp_path, capsys):
    out = tmp_path / "m"
    code = main(["recommend", "train", str(files / "clicks.csv"), "--items", str(files / "items.csv"),
                 "--item-text", "tfidf", "--candidates", "popularity,item_knn,ease", "-o", str(out)])
    text = capsys.readouterr().out
    assert code == 0 and "Feedback: implicit" in text and "Chose" in text
    assert main(["recommend", "predict", str(out), "--user", "c003", "-k", "4"]) == 0
    text = capsys.readouterr().out
    assert "title" in text and "c003" in text
    recs = tmp_path / "recs.csv"
    assert main(["recommend", "predict", str(out), "--all-users", "-k", "2", "-o", str(recs)]) == 0
    df = pd.read_csv(recs)
    assert df.columns.tolist() == ["customerId", "rank", "product_code", "score"] and len(df) == 480
    assert main(["recommend", "similar", str(out), "p000", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["similar"]) == 10
    assert main(["recommend", "info", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["paradigm"] == "recommendation"
    assert main(["recommend", "predict", str(out), "--user", "c003", "--items", "nope"]) == 1
    assert "Unknown item" in capsys.readouterr().err


# ---- P-1 MCP --------------------------------------------------------------------------------------
def test_p1_mcp_recommend_tools(files, trained, tmp_path):
    pytest.importorskip("mcp.server.mcpserver")
    import shutil

    from mcp import Client

    from medley_waters.mcp_server import Workspace, build_server

    rec, out = trained
    shutil.copytree(out, tmp_path / "mw-models" / "shop")
    server = build_server(Workspace(roots=[tmp_path]))

    async def go(tool, args):
        async with Client(server) as c:
            return await c.call_tool(tool, args)

    try:
        res = asyncio.run(go("recommend", {"model": "shop", "user": "c001", "k": 3}))
        assert not res.is_error, res.content[0].text
        body = res.structured_content.get("result", res.structured_content)
        assert len(body["results"]) == 3 and "title" in body["results"][0]
        res = asyncio.run(go("recommend", {"model": "shop", "user": "c001", "similar_to": "p000"}))
        assert res.is_error and "exactly one" in res.content[0].text
        res = asyncio.run(go("model_info", {"model": "shop"}))
        assert not res.is_error
        res = asyncio.run(go("predict", {"model": "shop", "data": str(files / "ratings.csv")}))
        assert res.is_error and "recommender" in res.content[0].text
    finally:
        server.jobs.shutdown()


# ---- U-6 next-item split -------------------------------------------------------------------------
def test_u6_last_split_holds_out_each_users_latest_liked_item(files):
    inter = load_interactions(files / "ratings.csv")
    s = split_interactions(inter, split="last")
    assert s.scheme == "last"
    test_users = inter.users[s.test]
    assert len(test_users) == len(np.unique(test_users))      # one per user
    for u in test_users[:20]:
        liked = s.train & inter.relevant & (inter.users == u)
        assert inter.times[s.test & (inter.users == u)][0] >= inter.times[liked].max()


# ---- U-17 two-tower ---------------------------------------------------------------------------------
def _side_for(files):
    from medley_waters.recommend.cold import UserFeatures, build_item_content
    from medley_waters.recommend.neural import build_side

    items = pd.read_csv(files / "items.csv", dtype=str)
    inter = load_interactions(files / "ratings.csv", extra_items=items["product_code"])
    code = {str(v): i for i, v in enumerate(inter.item_ids)}
    content = build_item_content(items, "product_code", code, inter.n_items, "tfidf")
    uf = UserFeatures(pd.read_csv(files / "users.csv", dtype=str), "customerId")
    return inter, code, build_side(content, uf, inter.user_ids, inter.n_users, inter.n_items, dim=8)


def test_u17_two_tower_uses_features_and_scores_new_items(files):
    inter, code, side = _side_for(files)
    assert side.items.shape == (inter.n_items, 8) and side.users is not None
    X = inter.matrix(inter.relevant)
    m = make_model("two_tower", {"epochs": 20}).fit(X, side=side)
    assert m.handles_cold_items
    u = inter.user_ids.tolist().index("c000")       # c000 likes "space" (genre 0)
    s = m.score(X[[u]], np.array([u]))[0]
    # new items (no events): p080 is space, p082 romance; the item tower reads their text
    assert s[code["p080"]] > s[code["p082"]]
    s_new = m.score(X[[u]])[0]                      # same history as an unknown user (fold-in)
    top = np.argsort(-np.where(X[u].toarray()[0] > 0, -np.inf, s_new))[:5]
    assert sum(int(inter.item_ids[t][1:]) % 4 == 0 for t in top) >= 3


def test_u17_two_tower_in_the_pipeline(files):
    rec = train_recommender(files / "ratings.csv", items=files / "items.csv", users=files / "users.csv",
                            algorithm="two_tower", params={"epochs": 15}, item_text="tfidf")
    assert rec.report["algorithm"] == "two_tower"
    out = rec.recommend("c001", k=5, with_columns=["genre"])
    assert (out["genre"] == "western").sum() >= 4
    assert rec.similar("p081", k=3)["product_code"].tolist()


# ---- U-18, U-19 SASRec --------------------------------------------------------------------------------
def sequence_log(n_users=120, n_items=30, length=12, seed=0):
    """Every user walks the catalogue in steps of +1 from a random start: the next item
    is always (last + 1) mod n_items, which only a model of order can learn."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        start = int(rng.integers(n_items))
        for t in range(length):
            rows.append({"user": f"u{u}", "item": f"i{(start + t) % n_items:02d}", "ts": t})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("loss", ["softmax", "sampled", "gbce"])
def test_u18_sasrec_learns_order(loss):
    inter = load_interactions(sequence_log())
    X = inter.matrix()
    T = sp.csr_matrix((inter.times, (inter.users, inter.items)), shape=X.shape)
    # gBCE learns more slowly than a softmax on this toy (one pass is one batch)
    m = make_model("sasrec", {"epochs": 200 if loss == "gbce" else 60, "dim": 32, "max_len": 12,
                              "loss": loss, "negatives": 20,
                              "dropout": 0.1, "lr": 0.005}).fit(X, T)
    assert m.loss_used == loss
    code = {v: i for i, v in enumerate(inter.item_ids)}
    hist = [code[f"i{k:02d}"] for k in (3, 4, 5, 6)]
    H = sp.csr_matrix((np.ones(4, np.float32), (np.zeros(4, int), hist)), shape=(1, inter.n_items))
    s = m.score(H, sequences=[hist])[0]
    s[hist] = -np.inf
    top = [inter.item_ids[i] for i in np.argsort(-s)[:3]]
    assert top[0] == "i07"
    # order matters: the same items in reverse order predict something else
    s_rev = m.score(H, sequences=[hist[::-1]])[0]
    assert inter.item_ids[int(np.argmax(s_rev))] != "i07"


def test_u18_sasrec_needs_time_and_auto_loss():
    with pytest.raises(ValueError, match="time"):
        train_recommender(sequence_log().drop(columns="ts"), algorithm="sasrec")
    m = make_model("sasrec", {"epochs": 1, "dim": 16, "max_len": 5, "full_softmax_max_items": 10})
    inter = load_interactions(sequence_log())
    X = inter.matrix()
    m.fit(X, sp.csr_matrix((inter.times, (inter.users, inter.items)), shape=X.shape))
    assert m.loss_used == "mixed"                         # 30 items > 10: no full softmax (U-28)


def test_u18_sasrec_pipeline_and_anonymous_order():
    rec = train_recommender(sequence_log(), algorithm="sasrec", split="last",
                            params={"epochs": 60, "dim": 32, "max_len": 12, "dropout": 0.1, "lr": 0.005})
    assert rec.report["validation"]["scheme"] == "last"
    assert rec.report["metrics"]["hit_rate@10"] > 0.8
    out = rec.recommend(items=["i10", "i11", "i12"], k=1)
    assert out["item"].iloc[0] == "i13"


# ---- U-20 neural in auto mode, budget -------------------------------------------------------------------
def test_u20_neural_switch_and_budget(files, monkeypatch):
    from medley_waters.recommend.recommender import neural_mode

    monkeypatch.setenv("MW_NEURAL", "off")
    assert neural_mode() == "off" and neural_mode("on") == "on"
    with pytest.raises(ValueError):
        neural_mode("maybe")
    from medley_waters.recommend.neural import SASRec

    monkeypatch.setitem(SASRec.defaults, "epochs", 2)
    rec = train_recommender(files / "ratings.csv", neural="on", item_text="off",
                            candidates=None, max_eval_users=40)
    names = {r["algorithm"] for r in rec.report["leaderboard"]}
    assert {"two_tower", "sasrec"} <= names
    inter = load_interactions(sequence_log())
    X = inter.matrix()
    m = make_model("sasrec", {"epochs": 50, "dim": 8, "max_len": 5, "max_minutes": 1e-6})
    m.fit(X, sp.csr_matrix((inter.times, (inter.users, inter.items)), shape=X.shape))
    assert m.epochs_run == 1                             # stops after the epoch that passes the budget
