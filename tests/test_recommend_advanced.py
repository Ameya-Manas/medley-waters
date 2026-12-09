"""Acceptance tests for SPEC U-22 .. U-30: repeats, sparse EASE, second stage (blend,
ranker), diversity / calibration dials, eSASRec and HSTU blocks, item-text embedders."""
import json

import numpy as np
import pandas as pd
import pytest
import ray
import scipy.sparse as sp

from medley_waters.cli import main
from medley_waters.recommend import load_interactions, load_recommender, make_model, train_recommender
from medley_waters.recommend.data import repeats_mode, split_events
from medley_waters.recommend.models import ALGORITHMS
from medley_waters.recommend.rerank import Reranker, find_genre_column, genre_matrix
from medley_waters.recommend.stage2 import Stage2Model, pool

from test_recommend import GENRES, make_log, sequence_log


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
    yield


def basket_log(n_users=150, n_items=60, visits=12, seed=0):
    """Shoppers with 3 staple items each (bought on most visits) plus 2 random items per
    visit from their favourite aisle (items dealt round-robin to 4 aisles)."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        aisle = u % 4
        own = [i for i in range(n_items) if i % 4 == aisle]
        staples = rng.choice(own, 3, replace=False)
        for v in range(visits):
            t = 1_700_000_000 + v * 86_400 * 7 + int(rng.integers(0, 3600))
            basket = [s for s in staples if rng.random() < 0.8] + list(rng.choice(own, 2, replace=False))
            for it in set(basket):
                rows.append({"shopper": f"s{u:03d}", "sku": f"k{it:02d}", "ts": t})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def item_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("adv")
    make_log().to_csv(d / "ratings.csv", index=False)
    items = pd.DataFrame({"product_code": [f"p{i:03d}" for i in range(84)],
                          "title": [f"{GENRES[i % 4]} story number {i}" for i in range(84)],
                          "genre": [GENRES[i % 4] + ("|" + GENRES[(i + 1) % 4] if i % 5 == 0 else "")
                                    for i in range(84)],
                          "length": [90 + i for i in range(84)]})
    items.to_csv(d / "items.csv", index=False)
    basket_log().to_csv(d / "baskets.csv", index=False)
    return d


# ---- U-22 repeats ---------------------------------------------------------------------------
def test_u22_repeats_detected_and_events_split():
    inter = load_interactions(basket_log())
    assert inter.event_pair is not None and inter.repeat_share > 0.4
    on, why = repeats_mode("auto", inter)
    assert on and "repeat" in why
    assert repeats_mode("off", inter)[0] is False
    es = split_events(inter, split="time", test_size=0.2)
    assert es.test_repeat.mean() > 0.3                 # many test pairs were bought before
    assert es.train.times.max() < inter.event_times.max()
    # training pairs only count training events
    assert es.train.weights.max() < inter.weights.max() + 1e-6
    last = split_events(inter, split="last")
    assert last.scheme.startswith("last")
    rated = load_interactions(make_log())
    assert repeats_mode("auto", rated)[0] is False
    with pytest.raises(ValueError, match="implicit"):
        repeats_mode("on", rated)


def test_u22_u23_repeat_model_wins_and_repeats_are_recommended(item_files):
    rec = train_recommender(item_files / "baskets.csv", stage2="off")
    r = rec.report
    assert r["repeats"]["on"] and "repeats on" in r["validation"]["scheme"]
    names = [row["algorithm"] for row in r["leaderboard"]]
    assert "repeat_knn" in names
    assert r["algorithm"] == "repeat_knn"
    assert r["metrics"]["ndcg@10"] > r["baseline"]["ndcg@10"]
    out = rec.recommend("s000", k=5)
    had = set(basket_log().query("shopper == 's000'")["sku"])
    assert len(set(out["sku"]) & had) >= 3              # staples come back
    fresh = rec.recommend("s000", k=5, exclude_seen=True)
    assert not set(fresh["sku"]) & had
    off = train_recommender(item_files / "baskets.csv", repeats="off", stage2="off")
    assert "repeat_knn" not in [row["algorithm"] for row in off.report["leaderboard"]]
    assert off.repeats is False


def test_u23_repeat_knn_frequency_and_neighbours():
    X = sp.csr_matrix(np.array([[3, 1, 0, 0], [3, 1, 1, 0], [0, 0, 0, 2]], dtype=np.float32))
    m = make_model("repeat_knn", {"alpha": 1.0, "half_life": None}).fit(X)
    s = m.score(X[:1], np.array([0]))[0]
    assert s[0] > s[1] > 0 and s[2] == 0                # own items by frequency only
    m2 = make_model("repeat_knn", {"alpha": 0.5, "neighbors": 1, "half_life": None}).fit(X)
    s2 = m2.score(X[:1], np.array([0]))[0]
    assert s2[2] > 0 and s2[3] == 0                     # item 2 borrowed from the similar user


# ---- U-24 sparse EASE ---------------------------------------------------------------------------
def test_u24_sparse_ease_matches_ease_and_stays_sparse():
    inter = load_interactions(make_log(ratings=False).drop(columns="event_time"))
    X = inter.matrix()
    full = make_model("ease", {"reg": 50}).fit(X)
    sparse = make_model("sparse_ease", {"reg": 50, "neighbors": 10, "batch_items": 7}).fit(X)
    assert sp.issparse(sparse.B) and np.diff(sparse.B.tocsc().indptr).max() <= 10
    a, b = full.score(X[:30]), sparse.score(X[:30])
    overlap = np.mean([len(set(np.argsort(-a[r])[:10]) & set(np.argsort(-b[r])[:10])) / 10 for r in range(30)])
    assert overlap > 0.6
    exact = make_model("sparse_ease", {"reg": 50, "neighbors": X.shape[1] - 1}).fit(X)
    assert np.allclose(exact.B.toarray(), full.B, atol=1e-3)   # all neighbours = EASE exactly


def test_u24_auto_uses_sparse_ease_above_the_limit(item_files, monkeypatch):
    monkeypatch.setitem(ALGORITHMS["ease"], "max_items", 10)
    monkeypatch.setitem(ALGORITHMS["sparse_ease"], "min_items", 10)
    rec = train_recommender(item_files / "ratings.csv", item_text="off", max_eval_users=50, stage2="off")
    names = [r["algorithm"] for r in rec.report["leaderboard"]]
    assert "sparse_ease" in names and "ease" not in names


# ---- U-25, U-26 second stage --------------------------------------------------------------------
def test_u25_pool_joins_candidates_on_one_scale():
    from medley_waters.recommend.evaluate import Candidates

    a = Candidates(np.array([[0, 1]]), np.array([[5.0, 3.0]], np.float32), np.array([1.0], np.float32),
                   np.array([2.0], np.float32))
    b = Candidates(np.array([[2, 0]]), np.array([[0.9, 0.5]], np.float32), np.array([0.5], np.float32),
                   np.array([0.1], np.float32))
    urow, items, F = pool([a, b], n_items=5)
    assert items.tolist() == [0, 1, 2]
    assert F[0, 0] == pytest.approx(2.0) and F[0, 1] == 1        # item 0: model a z=(5-1)/2, rank 1
    assert F[0, 2] == pytest.approx(0.0) and F[0, 3] == 2        # model b z=(0.5-0.5)/0.1, rank 2
    assert F[2, 1] == 3 and F[2, 0] < F[1, 0]                    # item 2 absent from a: below a's worst


@pytest.mark.parametrize("kind", ["blend", "ranker"])
def test_u25_u26_forced_second_stage_trains_saves_and_serves(item_files, tmp_path, kind):
    rec = train_recommender(item_files / "ratings.csv", items=item_files / "items.csv", item_text="tfidf",
                            stage2=kind, candidates=["item_knn", "ease", "als"])
    st = rec.report["stage2"]
    assert st["chosen"] == kind and len(st["components"]) == 3
    assert isinstance(rec.model, Stage2Model) and rec.model.kind == kind
    assert rec.report["algorithm"].startswith(kind)
    assert kind in [r["algorithm"] for r in rec.report["leaderboard"]]
    out = rec.recommend("c000", k=5)
    assert len(out) == 5 and out["score"].is_monotonic_decreasing
    assert rec.recommend(items=["p000", "p004"], k=3)["product_code"].str.match(r"p\d+").all()
    rec.save(tmp_path / "m")
    again = load_recommender(tmp_path / "m")
    assert again.recommend("c000", k=5)["product_code"].tolist() == out["product_code"].tolist()


def test_u25_auto_second_stage_is_measured(item_files):
    rec = train_recommender(item_files / "ratings.csv", item_text="off", max_eval_users=120)
    st = rec.report["stage2"]
    assert st is not None and "blend" in st["estimates"] and "best_single" in st["estimates"]
    if st["chosen"] in ("blend", "ranker"):
        assert st["estimates"][st["chosen"]]["ndcg@10"] > st["estimates"]["best_single"]["ndcg@10"] * 1.01
    single = train_recommender(item_files / "ratings.csv", item_text="off", algorithm="ease")
    assert single.report["stage2"] is None


# ---- U-27 diversity and calibration -------------------------------------------------------------
def test_u27_reranker_dials():
    V = np.array([[1, 0], [0.99, 0.1], [0.98, 0.2], [0, 1]], dtype=np.float32)
    G = sp.csr_matrix(np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32))
    rr = Reranker(V, genres=G, genre_names=["a", "b"])
    items, scores = np.arange(4), np.array([1.0, 0.9, 0.8, 0.5])
    assert rr.rerank(items, scores, 2)[0].tolist() == [0, 1]
    assert rr.rerank(items, scores, 2, diversity=0.7)[0].tolist() == [0, 3]
    hist = sp.csr_matrix(np.array([[0, 0, 1, 1]], dtype=np.float32))   # half a, half b
    assert 3 in rr.rerank(items, scores, 2, calibrate=0.9, history=hist)[0].tolist()
    assert rr.intra_list_diversity(np.array([0, 3])) > rr.intra_list_diversity(np.array([0, 1]))


def test_u27_genres_and_dials_in_recommender(item_files):
    df = pd.read_csv(item_files / "items.csv")
    assert find_genre_column(df, "product_code") == "genre"
    M, names = genre_matrix(df, "product_code", "genre", {f"p{i:03d}": i for i in range(84)}, 84)
    assert np.allclose(np.asarray(M.sum(axis=1)).ravel(), 1.0) and set(names) == set(GENRES)
    rec = train_recommender(item_files / "ratings.csv", items=item_files / "items.csv", item_text="tfidf",
                            candidates=["item_knn", "ease"], stage2="blend")
    t = rec.report["rerank_tradeoff"]
    assert {"diversity", "calibrate"} <= set(t)
    div = t["diversity"]
    assert div[-1]["intra_list_diversity@10"] >= div[0]["intra_list_diversity@10"]
    plain = rec.recommend("c000", k=10)
    varied = rec.recommend("c000", k=10, diversity=0.8)
    assert set(varied["product_code"]) != set(plain["product_code"])
    many = rec.recommend_many(["c000", "c001"], k=4, calibrate=0.5)
    assert len(many) == 8
    with pytest.raises(ValueError, match="between 0 and 1"):
        rec.recommend("c000", diversity=2)
    bare = train_recommender(item_files / "ratings.csv", algorithm="item_knn")
    with pytest.raises(ValueError, match="genres"):
        bare.recommend("c000", calibrate=0.5)
    assert len(bare.recommend("c000", k=3, diversity=0.5)) == 3   # co-occurrence similarity


# ---- U-28, U-29 eSASRec and HSTU ----------------------------------------------------------------
@pytest.mark.parametrize("name,params", [("sasrec", {"layers": "ligr", "loss": "mixed", "negatives": 20}),
                                         ("sasrec", {"layers": "classic"}), ("hstu", {})])
def test_u28_u29_blocks_learn_order(name, params):
    inter = load_interactions(sequence_log())
    X = inter.matrix()
    T = sp.csr_matrix((inter.times, (inter.users, inter.items)), shape=X.shape)
    m = make_model(name, {"epochs": 80, "dim": 32, "max_len": 12, "dropout": 0.1, "lr": 0.005, **params}).fit(X, T)
    code = {v: i for i, v in enumerate(inter.item_ids)}
    hist = [code[f"i{k:02d}"] for k in (3, 4, 5, 6)]
    H = sp.csr_matrix((np.ones(4, np.float32), (np.zeros(4, int), hist)), shape=(1, inter.n_items))
    s = m.score(H, sequences=[hist])[0]
    s[hist] = -np.inf
    assert inter.item_ids[int(np.argmax(s))] == "i07", (name, params)


def test_u28_defaults_and_hstu_is_opt_in():
    from medley_waters.recommend.neural import SASRec

    assert SASRec.defaults["layers"] == "ligr"
    m = make_model("sasrec", {"epochs": 1, "dim": 16, "max_len": 5, "full_softmax_max_items": 10})
    inter = load_interactions(sequence_log())
    X = inter.matrix()
    m.fit(X, sp.csr_matrix((inter.times, (inter.users, inter.items)), shape=X.shape))
    assert m.loss_used == "mixed"                           # big catalogue: sampled softmax, mixed negatives
    assert ALGORITHMS["hstu"].get("opt_in")
    with pytest.raises(ValueError, match="layers"):
        make_model("sasrec", {"layers": "lstm", "epochs": 1}).fit(X, sp.csr_matrix(
            (inter.times, (inter.users, inter.items)), shape=X.shape))


# ---- U-30 item-text embedder ------------------------------------------------------------------------
def test_u30_embedder_names():
    from medley_waters.recommend.cold import resolve_embedder

    assert resolve_embedder("qwen3") == "Qwen/Qwen3-Embedding-0.6B"
    assert resolve_embedder("BAAI/bge-base-en-v1.5") == "BAAI/bge-base-en-v1.5"
    assert resolve_embedder(None) is None


# ---- L-12 CLI ---------------------------------------------------------------------------------------
def test_l12_cli_new_flags(item_files, tmp_path, capsys):
    out = tmp_path / "m"
    assert main(["recommend", "train", str(item_files / "baskets.csv"), "--stage2", "off", "--repeats", "on",
                 "-o", str(out), "-q"]) == 0
    text = capsys.readouterr().out
    assert "repeats on" in text
    assert main(["recommend", "predict", str(out), "--user", "s001", "-k", "3", "--diversity", "0.5",
                 "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert len(res["recommendations"]) == 3
    assert main(["recommend", "predict", str(out), "--user", "s001", "-k", "3", "--exclude-seen", "--json"]) == 0
    had = set(basket_log().query("shopper == 's001'")["sku"])
    assert not {r["sku"] for r in json.loads(capsys.readouterr().out)["recommendations"]} & had
