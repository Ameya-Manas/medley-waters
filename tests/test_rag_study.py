"""Acceptance tests for SPEC Q-42 to Q-49: questions that know their place, and the study that compares
setups of document search. Search models are replaced by a bag of words, so nothing is downloaded."""
import json
import re

import numpy as np
import pytest

from medley_waters.rag import study as study_module
from medley_waters.rag.chunking import chunk_document, count_tokens, search_text
from medley_waters.rag.config import ChunkingConfig, RagConfig
from medley_waters.rag.embedders import HashingEmbedder
from medley_waters.rag.index import RagIndex
from medley_waters.rag.loaders import Document, Section, parse_file
from medley_waters.rag.llm import Generation
from medley_waters.rag.questions import (QuestionError, check_written, from_model, from_people, read_file, sentences,
                                         windows, words)
from medley_waters.rag.study import Bench, Setup, StudyError, StudySettings, points, run_study

THINGS = ("pump", "valve", "motor", "filter", "sensor", "boiler", "fan", "heater", "mixer", "press")
FACTS = (("How often must the {t} of the {m} be cleaned?", "Clean the {t} of the {m} every {n} weeks with warm water."),
         ("Who may repair the {t} in a {m}?", "Only technicians of level {n} may open the {t} of the {m} for repairs."),
         ("What pressure can the {t} of the {m} take?", "For the {m}, the {t} was tested up to a pressure of {n} bar."))


def library(folder, n=24, filler=12, seed=0):
    """Manuals with three facts each between sentences that say nothing, and the questions about them."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        model, parts = f"Aquila {100 + i}", []
        for j, (q, a) in enumerate(FACTS):
            t, k = THINGS[(i + 3 * j) % 10], int(rng.integers(2, 90))
            fact = a.format(t=t, m=model, n=k)
            rows.append({"question": q.format(t=t, m=model), "quote": fact, "answer": f"{k}", "source": f"m{i}.md"})
            for part in (0, 1):
                parts.append(" ".join(f"The {rng.choice(THINGS)} was painted {rng.choice(['red', 'blue', 'green'])} in "
                                      f"plant {rng.integers(1, 99)}." for _ in range(filler)))
                if part == 0:
                    parts.append(fact)
        (folder / f"m{i}.md").write_text(f"# Manual of the {model}\n\n" + "\n\n".join(parts), encoding="utf-8")
    return rows


@pytest.fixture
def light(monkeypatch):
    """No downloads: every embedding model is a bag of words, and a reranker counts common words."""
    calls = {"reranked": 0}

    def rerank(self, s, i, rows):
        calls["reranked"] += len(rows)
        self.seconds[s.reranker] += 0.01 * len(rows)
        self.done[s.reranker] += len(rows)
        asked = set(words(self.questions[i].question))
        return {r: len(asked & set(words(search_text(self.chunks(s)[r])))) / len(asked) for r in rows}

    monkeypatch.setattr(Bench, "embedder", lambda self, name: HashingEmbedder())
    monkeypatch.setattr(Bench, "_rerank", rerank)
    return calls


def docs_of(*texts):
    return [Document(f"/d/{i}.md", f"/d/{i}.md", [Section(t)], title=f"Title {i}") for i, t in enumerate(texts)]


# ---- Q-42: a question knows where its answer is written --------------------------------------------------
def test_q42_the_place_of_a_quote_or_an_answer_is_found_by_code():
    docs = docs_of("The bridge opened in 1932. It is 503 metres long. Trains cross it.",
                   "A second bridge opened in 1932 too. Nobody crosses the old river bridge at night, says the mayor.",
                   "To reset the router hold the small button on its back for ten seconds, until all lights blink twice.")
    found, lost = from_people([
        {"question": "How long is the bridge?", "quote": "it is 503 METRES long"},                      # spelling differs
        {"question": "How long is it?", "answer": "503 metres"},
        {"question": "When did the first one open?", "answer": "1932"},                                   # twice
        {"question": "When did the first one open now?", "answer": "1932", "source": "0.md"},
        {"question": "How do I reset my router?", "answer": "Hold the button on the back of the router for ten seconds until "
                                                            "the lights blink"},                           # in other words
        {"question": "Who is the mayor?", "answer": "Unknown Person of Nowhere"},
        {"question": "Is there a file?", "quote": "Trains cross it.", "source": "missing.pdf"},
        {"question": "And this?"},
    ], docs)
    assert [(q.doc_id[3], q.place) for q in found] == [("0", "quote"), ("0", "answer"), ("0", "answer"), ("2", "similar")]
    assert found[0].evidence == found[1].evidence == "It is 503 metres long."     # the whole sentence
    assert found[2].evidence == "The bridge opened in 1932."
    assert "ten seconds" in found[3].evidence
    assert [x["why"].split()[0] for x in lost] == ["the", "no", "there", "it"]
    assert "several places" in lost[0]["why"]


def test_q42_question_files_with_the_usual_names(tmp_path):
    (tmp_path / "a.csv").write_text("Query,Ground Truth,File\nWhat?,this,x.md\n,empty,\n", encoding="utf-8")
    assert read_file(tmp_path / "a.csv") == [{"question": "What?", "quote": None, "answer": "this", "source": "x.md", "by": None}]
    (tmp_path / "b.jsonl").write_text('{"question": "Q", "evidence": "E", "written_by": "model"}\n', encoding="utf-8")
    assert read_file(tmp_path / "b.jsonl")[0]["by"] == "model"
    (tmp_path / "c.csv").write_text("text,label\na,b\n", encoding="utf-8")
    with pytest.raises(QuestionError, match="no column named question"):
        read_file(tmp_path / "c.csv")
    (tmp_path / "d.csv").write_text("question,topic\na,b\n", encoding="utf-8")
    with pytest.raises(QuestionError, match="quote"):
        read_file(tmp_path / "d.csv")


def test_q42_sentences():
    text = 'It costs 3.50 euros. "Really?" she\nasked.\nYes! 雨が降る。道が濡れる。\n\nLast line'
    got = [text[a:b].strip() for a, b in sentences(text)]
    assert got == ["It costs 3.50 euros.", '"Really?"', "she\nasked.", "Yes!", "雨が降る。", "道が濡れる。", "Last line"]


# ---- Q-43: questions by a language model, checked by code --------------------------------------------------
class Writer:
    """A language model that asks about the second sentence, and makes the mistakes that small models make."""
    name, provider, model, generative = "test:writer", "test", "writer", True

    def __init__(self):
        self.calls, self.unloaded = 0, False

    def generate(self, system, messages, max_tokens=1024, **kw):
        self.calls += 1
        text = messages[0]["content"]
        facts = [(int(n), s) for n, s in re.findall(r"^(\d+)\. (.*(?:Clean|Only tech|For the).*)$", text, re.M)]
        items = [{"question": "What does this passage say about paint?", "sentences": [1]},
                 {"question": "Which plant is it?", "sentences": [99]}]
        for n, s in facts[:1]:
            model, thing = re.search(r"Aquila \d+", s).group(), re.search("|".join(THINGS), s).group()
            what = {"C": "How often is cleaning due for", "O": "Who is allowed to open", "F": "How much can one put on"}[s[0]]
            items.insert(0, {"question": f"{what} the {thing}, {model}?", "sentences": [n], "answer": "x"})
        return Generation("Here you are:\n```json\n" + json.dumps(items) + "\n```")

    def unload(self):
        self.unloaded = True


def test_q43_windows_do_not_follow_any_passage_size(tmp_path):
    library(tmp_path / "docs", n=6, filler=30)
    docs = [parse_file(p) for p in sorted((tmp_path / "docs").glob("*.md"))]
    places = windows(docs, 12)
    assert len(places) == 12 and len({w["doc_id"] for w in places}) == 6       # spread over the documents
    assert all(20 <= count_tokens(" ".join(w["sentences"])) <= 400 for w in places)
    assert windows(docs, 12) == places and windows(docs, 12, seed=1) != places
    assert windows(docs, 5) == places[:5]                                       # more can be asked for later


def test_q43_what_a_model_writes_is_checked_by_code(tmp_path):
    w = {"doc_id": "d", "title": "T", "sentences": ["The Aquila 100 weighs 40 kilograms without water.", "It is blue.", "Yes."]}
    good = check_written(w, {"question": "How heavy is an empty Aquila 100?", "sentences": [1], "answer": "40 kg"})
    assert (good.evidence, good.by, good.answer) == (w["sentences"][0], "model", "40 kg")
    for item, why in (({"question": "What does the passage say about weight?", "sentences": [1]}, "text itself"),
                      ({"question": "The Aquila 100 weighs 40 kilograms without water or not?", "sentences": [1]}, "copies"),
                      ({"question": "How heavy is the Aquila 100?", "sentences": [7]}, "numbers"),
                      ({"question": "How heavy is the Aquila 100?"}, "numbers"),
                      ({"question": "Is it so or not?", "sentences": [3]}, "too short"), ("text", "no question")):
        assert why in check_written(w, item)
    library(tmp_path / "docs")
    docs = [parse_file(p) for p in sorted((tmp_path / "docs").glob("*.md"))]
    out, thrown = from_model(Writer(), docs, 20)
    assert len(out) == 20 and thrown["speaks of the text itself"] and thrown["no numbers of sentences"]
    by_id = {d.doc_id: d.sections[0].text for d in docs}
    assert all(q.evidence in by_id[q.doc_id] for q in out)

    class Broken(Writer):
        def generate(self, *a, **kw):
            raise ConnectionError("no server")
    with pytest.raises(QuestionError, match="no server"):
        from_model(Broken(), docs, 20)


# ---- Q-45: judged by the text to read, not by the number of passages ------------------------------------------
def test_q45_the_score_is_about_text_read(light):
    filler = " ".join(f"Word{i} stands here." for i in range(400))
    docs = docs_of(filler[:6000] + " The zebra eats eleven green apples every single morning. " + filler[6000:], filler[::-1])
    found, _ = from_people([{"question": "How many apples does the zebra eat?", "answer": "eleven green apples"}], docs)
    bench = Bench(docs, found, read=2500)
    small, large = Setup(size=125, search="words", reranker=None), Setup(size=1000, search="words", reranker=None)
    assert bench.top_k(small) > bench.top_k(Setup()) == 10 > bench.top_k(large)
    a, b = bench.until(small, [0])[0], bench.until(large, [0])[0]
    assert a <= 125 < b <= 1000                                    # the same place, eight times as much to read
    assert points(np.array([100, 500, 1000, 2500, np.inf])).tolist() == [1, 1, .5, .2, 0]
    found[0].evidence = "This stands in no document at all, whatever one reads."
    assert Bench(docs, found, read=2500).until(small, [0])[0] == np.inf


def test_q45_the_bench_ranks_like_the_index(tmp_path):
    """What a study measures is what mw rag search does afterwards."""
    rows = library(tmp_path / "docs", n=8)
    docs = [parse_file(p) for p in sorted((tmp_path / "docs").glob("*.md"))]
    found, _ = from_people(rows, docs)
    for s in (Setup(size=125, embedder="hashing", reranker=None), Setup(size=250, search="words", reranker=None),
              Setup(size=250, search="meaning", embedder="hashing", titles=True, reranker=None)):
        bench = Bench(docs, found, read=2500)
        cfg = RagConfig()
        cfg.documents.paths = [str(tmp_path / "docs")]
        cfg.update(s.overrides(bench.top_k(s)))
        index, _ = RagIndex.build(tmp_path / f"index-{s.size}-{s.search}", cfg)
        from medley_waters.rag.retrieval import Retriever

        retriever, k = Retriever(index), cfg.retrieval.top_k
        for i, order in bench.ranked(s, range(6)).items():
            assert [h.text for h in retriever.search(found[i].question).hits] == [bench.chunks(s)[r].text for r in order[:k]]


# ---- Q-46: titles in front ---------------------------------------------------------------------------------------
def test_q46_titles_are_searched_but_not_shown(tmp_path):
    text = "# Guide\n\n" + "Alpha beta gamma. " * 40 + "\n\n## Cleaning\n\n" + "Use warm water only. " * 40
    doc = Document("d", "d", [Section(text)], title="Aquila 7")
    cfg = ChunkingConfig(chunk_size=60, chunk_overlap=0)
    plain = chunk_document(doc, cfg)
    cfg.titles = True
    led = chunk_document(doc, cfg)
    assert [c.text for c in led] == [c.text for c in plain]
    assert search_text(led[-1]) == f"Aquila 7\nCleaning\n\n{led[-1].text}" and search_text(plain[-1]) == plain[-1].text
    off, on = RagConfig(), RagConfig.from_dict({"chunking": {"titles": True}})
    assert "titles" not in off.index_signature()["chunking"] and on.index_signature()["chunking"]["titles"]


# ---- Q-47 to Q-49: the study ----------------------------------------------------------------------------------------
def test_q47_a_study_with_questions_of_people(tmp_path, light):
    rows = library(tmp_path / "docs")
    (tmp_path / "docs" / "copy of m0.md").write_text((tmp_path / "docs" / "m0.md").read_text(encoding="utf-8"), encoding="utf-8")
    asked = [{k: r[k] for k in ("question", "quote")} for r in rows]
    said = []
    r = run_study([tmp_path / "docs"], folder=tmp_path / "runs" / "one", questions=asked, llm=None, say=said.append,
                  settings=StudySettings(llm="none", embedders=["mine/embedder"], rerankers=["mine/reranker"]))
    q = r["questions"]
    assert q["compare"]["people"] + q["locked"]["people"] == 72 and q["compare"]["model"] == q["locked"]["model"] == 0
    assert r["copies"] == 1 and r["files"] == 24 and q["without_place"] == []
    kept = [json.loads(line) for line in (tmp_path / "runs" / "one" / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    n = q["compare"]["people"]
    assert not {x["doc_id"] for x in kept[:n]} & {x["doc_id"] for x in kept[n:]}          # no document on both sides
    tried = {e["label"]: e for e in r["experiments"]}
    assert len(tried) == len(r["experiments"]) >= 16 and any("mine/" not in x and "reranker reranker" in x for x in tried)
    assert {e["size"] for e in r["experiments"]} >= set(study_module.SIZES)
    assert {e["search"] for e in r["experiments"]} == set(study_module.SEARCHES)
    t = r["test"]
    assert t["questions"] == q["locked"]["people"] and t["plain"]["interval"][0] <= t["plain"]["score"] <= t["plain"]["interval"][1]
    if "study" in t:
        assert t["difference"] == pytest.approx(t["study"]["score"] - t["plain"]["score"])
        assert r["delivered"] == ("study" if t["difference"] > 0 else "plain")
    index = RagIndex.load(tmp_path / "runs" / "one" / "index")
    assert index.config.chunking.chunk_size == r["setup"]["size"] and index.config.retrieval.top_k == r["setup"]["top_k"]
    assert index.config.retrieval.reranker == r["setup"]["reranker"]
    text = (tmp_path / "runs" / "one" / "report.md").read_text(encoding="utf-8")
    assert r["verdict"] in text and "mw rag index" in text and "locked away" in text
    events = [json.loads(line)["event"] for line in (tmp_path / "runs" / "one" / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0] == "started" and events[-2:] == ["test", "finished"] and events.count("tried") >= 16

    with pytest.raises(StudyError, match="not empty"):
        run_study([tmp_path / "docs"], folder=tmp_path / "runs" / "one", questions=asked)
    again = run_study([tmp_path / "docs"], folder=tmp_path / "runs" / "two", questions=asked, settings=StudySettings(llm="none"))
    assert again["tested_before"] == 1 and "already opened in 1 earlier study" in "\n".join(study_module.summary(again))


def test_q47_few_real_questions_are_the_locked_test(tmp_path, light):
    rows = library(tmp_path / "docs")
    llm = Writer()
    r = run_study([tmp_path / "docs"], folder=tmp_path / "run", questions=rows[:21], llm=llm, settings=StudySettings(write=40))
    assert r["questions"]["compare"] == {"people": 0, "model": 40} and r["questions"]["locked"] == {"people": 21, "model": 0}
    assert llm.unloaded and r["questions"]["writer"] == "test:writer"
    assert {e["search"] for e in r["experiments"]} == {"both"}         # written questions may not choose the way to search
    # without a single real question both halves are written ones, and the report says what that means
    r = run_study([tmp_path / "docs"], folder=tmp_path / "run2", llm=Writer(), settings=StudySettings(write=40))
    assert r["questions"]["locked"]["model"] == 20 and "easier to find" in "\n".join(study_module.summary(r))


def test_q47_without_questions_there_is_no_study(tmp_path, light):
    rows = library(tmp_path / "docs", n=4)
    with pytest.raises(StudyError, match="at least 20.*--questions FILE.*language model"):
        run_study([tmp_path / "docs"], folder=tmp_path / "run", settings=StudySettings(llm="none"))
    with pytest.raises(StudyError, match="Only 12 questions"):
        run_study([tmp_path / "docs"], folder=tmp_path / "run", questions=rows, settings=StudySettings(llm="none"))
    with pytest.raises(StudyError, match="No such file"):
        run_study([tmp_path / "nowhere"], folder=tmp_path / "run")
    (tmp_path / "empty").mkdir()
    with pytest.raises(StudyError, match="No documents"):
        run_study([tmp_path / "empty"], folder=tmp_path / "run")


def test_q47_a_better_embedding_model_is_tried_with_more_sizes(tmp_path, light, monkeypatch):
    rows = library(tmp_path / "docs")
    monkeypatch.setattr(Bench, "until", lambda self, s, who: np.full(
        len(list(who)), 1000.0 + s.size - 400 * (s.embedder == "mine/better") - (s.search == "both")))
    r = run_study([tmp_path / "docs"], folder=tmp_path / "run", questions=rows, settings=StudySettings(
        llm="none", embedders=["mine/better"]))
    assert {e["size"] for e in r["experiments"] if e["embedder"] == "mine/better" and not e["reranker"]} == {125, 250, 500}
    assert {e["size"] for e in r["experiments"] if e["embedder"] == "mine/better" and e["reranker"]} == {125, 250, 500}


def test_q48_plain_stays_unless_the_gain_is_clear(tmp_path, light, monkeypatch):
    rows = library(tmp_path / "docs")
    real = Bench.until

    def rigged(better, locked_worse=False):
        def until(self, s, who):
            who, n = list(who), len(self.questions) // 2
            u = np.where(np.arange(len(who)) % 3 == 0, 1000.0, 400.0)
            if s.size == 125 and s.search == "both" and not s.titles:
                u[:better] = 100.0 if not (locked_worse and who[0] >= n) else np.inf
            return u
        return until

    def study(name, fn):
        monkeypatch.setattr(Bench, "until", fn)
        return run_study([tmp_path / "docs"], folder=tmp_path / name, questions=rows, settings=StudySettings(llm="none"))

    r = study("lucky", rigged(3))                                          # one question better: luck
    assert r["delivered"] == "plain" and "study" not in r["test"] and "clearly better than the usual" in r["verdict"]
    assert any(e["verdict"] == "best, but not clearly better than plain" for e in r["experiments"])
    r = study("clear", rigged(36))
    assert r["delivered"] == "study" and r["setup"]["size"] == 125 and r["verdict"].startswith("The study helped")
    r = study("worse", rigged(36, locked_worse=True))                      # better when chosen, worse on the locked ones
    assert r["delivered"] == "plain" and "is worse on the locked questions" in r["verdict"]
    monkeypatch.setattr(Bench, "until", real)


def test_q48_a_model_that_cannot_be_loaded_does_not_end_the_study(tmp_path, light, monkeypatch):
    rows = library(tmp_path / "docs")

    def embedder(self, name):
        if name == "mine/missing":
            raise OSError("mine/missing is not a model\nmore")
        return HashingEmbedder()
    monkeypatch.setattr(Bench, "embedder", embedder)
    r = run_study([tmp_path / "docs"], folder=tmp_path / "run", questions=rows,
                  settings=StudySettings(llm="none", embedders=["mine/missing"]))
    assert [e["verdict"] for e in r["experiments"] if e["embedder"] == "mine/missing"] == ["failed: mine/missing is not a model"]


def test_q49_the_index_reuses_the_vectors_of_the_study(tmp_path, monkeypatch):
    library(tmp_path / "docs", n=5)
    cfg = RagConfig.from_dict({"documents": {"paths": [str(tmp_path / "docs")]}, "embedding": {"model": "hashing"}})
    first, _ = RagIndex.build(tmp_path / "a", cfg)
    known = {search_text(c): v for c, v in zip(first.chunks, np.asarray(first.vectors))}
    monkeypatch.setattr(RagIndex, "_embed", staticmethod(lambda *a: pytest.fail("embedded again")))
    second, report = RagIndex.build(tmp_path / "b", cfg, known=known)
    assert np.array_equal(first.vectors, second.vectors) and report["embedded"] == 0
