"""An agent for tables (SPEC AG): rules in plain code, ideas from anywhere."""
import json

import numpy as np
import pandas as pd
import pytest

import medley_waters as mw
from medley_waters import agent
from medley_waters.agent.ideas import describe_table, fixed_plan
from medley_waters.agent.models import is_online, is_small, read_json
from medley_waters.agent.study import gain_z
from medley_waters.agent.talk import Conversation
from medley_waters.rag.llm import LLM, Generation


class Scripted(LLM):
    """Gives the prepared replies in turn and remembers what it was shown."""

    provider, model = "hf", "test/Scripted-2B"

    def __init__(self, *replies, **attributes):
        self.replies, self.seen = list(replies), []
        for k, v in attributes.items():
            setattr(self, k, v)

    def generate(self, system, messages, max_tokens=1024):
        self.seen.append(system + "\n" + "\n".join(m["content"] for m in messages))
        reply = self.replies.pop(0) if self.replies else {"actions": [{"do": "stop"}]}
        return Generation(reply if isinstance(reply, str) else json.dumps(reply), 100, 20)


def add(name, formula):
    return {"do": "add_column", "name": name, "formula": formula}


@pytest.fixture(scope="module", autouse=True)
def one_quick_algorithm():
    """The study's rules do not depend on how many algorithms mw train compares."""
    from medley_waters.ray_backend import auto

    full, check = auto.auto_train, auto.feature_check
    auto.feature_check = lambda paradigm, X, y, *, train_kwargs, **_: (train_kwargs.get("feature_engineering", True), None)
    auto.auto_train = lambda *a, **kw: full(*a, **{**kw, "candidates": ["lightgbm"], "ensemble": False,
                                                     "tune_samples": 0})
    yield
    auto.auto_train, auto.feature_check = full, check


@pytest.fixture(scope="module")
def trips():
    """The price follows the distance, end - start, which trees cannot see in two columns."""
    rng = np.random.default_rng(0)
    n = 900
    df = pd.DataFrame({"start": rng.uniform(0, 5000, n).round(1), "noise": rng.normal(size=n),
                       "city": rng.choice(["Pune", "Delhi"], n)})
    distance = rng.uniform(1, 40, n).round(1)
    df.insert(1, "end", df.start + distance)
    df["cost"] = 3 * distance + rng.normal(0, 3, n)
    return df


@pytest.fixture(scope="module")
def loans():
    """``fees`` is only known after a default."""
    rng = np.random.default_rng(1)
    n = 600
    df = pd.DataFrame({"income": rng.lognormal(10, .5, n).round(), "loan": rng.lognormal(9, .6, n).round(),
                       "age": rng.integers(20, 70, n)})
    bad = df.loan / df.income + rng.normal(0, .3, n) > .6
    df["fees"] = np.where(bad, rng.uniform(50, 900, n), 0).round()
    df["defaulted"] = np.where(bad, "Yes", "No")
    return df


# ---- the study ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def finished(trips, tmp_path_factory):
    llm = Scripted(
        {"actions": [add("km", "end - start"), add("junk", "noise * 3"), add("cheat", "cost / 2"),
                     {"do": "drop_columns", "columns": ["nope"]}, {"do": "run_code", "code": "import os"}],
         "suspicions": [{"column": "noise", "why": "odd"}, {"column": "unknown", "why": "?"}]},
        "```json\n" + json.dumps({"actions": [add("again", "end-start")]}) + "\n```")
    out = tmp_path_factory.mktemp("study") / "s"
    said = []
    report = agent.run(trips, "cost", llm=llm, out=out, say=said.append, max_hours=.02, goal="quote a fair price")
    return report, out, llm, "\n".join(said)


def test_ag6_keeps_what_clearly_helps_and_refuses_the_rest(finished):
    report, *_ = finished
    verdicts = {e["label"].split(" =")[0]: (e["verdict"], e.get("note", "")) for e in report["experiments"]}
    assert verdicts["km"][0] == "kept"
    assert verdicts["junk"][0] in ("no clear change", "clearly worse")
    assert verdicts["cheat"][0] == "invalid"  # the target is not a column that an idea may use
    assert verdicts["without nope"][0] == verdicts["run_code"][0] == "invalid"
    assert verdicts["again"] == ("invalid", "already tried")
    assert report["kept"]["formulas"] == {"km": "end - start"}


def test_ag7_the_better_model_is_delivered_and_the_command_repeats_it(finished, trips):
    report, out, *_ = finished
    test = report["test"]
    assert test["rows"] == 180 and test["agent"] < test["plain"]  # rmse
    assert test["difference"] == pytest.approx(test["plain"] - test["agent"])
    assert test["difference_interval"][0] > 0 and "better than plain mw train" in report["verdict"]
    assert report["delivered"] == "agent"
    assert "--formula 'km = end - start'" in report["commands"]["agent"]
    assert "--formula" not in report["commands"]["plain"]
    model = mw.load(out / "model")
    p = model.predict(trips.head(50))
    assert np.corrcoef(np.ravel(p), trips.cost.head(50))[0, 1] > .98


def test_ag11_every_step_is_a_line_and_the_report_has_its_parts(finished):
    report, out, _, said = finished
    events = [json.loads(line)["event"] for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0] == "started" and events[-1] == "finished" and events.count("experiment") == 6
    assert events.count("test") == 1 and events.index("test") > events.index("trained")
    text = (out / "report.md").read_text(encoding="utf-8")
    for part in ("The data check", "The locked test", "Every experiment", "Repeat it", "worth a second look"):
        assert part in text
    assert "km = end - start: kept" in said and "rarely has ideas" in said
    assert report["notes"] == [{"column": "noise", "why": "odd"}]
    assert report["llm"]["calls"] == 3


def test_ag5_the_model_sees_its_results(finished):
    _, _, llm, _ = finished
    assert "km = end - start: kept" in llm.seen[1] and "km = end - start" in llm.seen[2]
    assert "quote a fair price" in llm.seen[0]


def test_ag3_the_ideas_never_touch_the_locked_rows(trips, tmp_path):
    study = agent.Study(trips, agent.StudySettings("cost"), tmp_path / "s")
    assert len(study._test) == 180 and not set(study.work) & set(study._test)
    assert len(study.X_ideas) == len(study.X_work) == 720
    with pytest.raises(agent.StudyError, match="not empty"):
        agent.Study(trips, agent.StudySettings("cost"), tmp_path / "s")


def test_ag6_meaningless_columns_show_how_much_is_luck(trips, tmp_path):
    study = agent.Study(trips, agent.StudySettings("cost"), tmp_path / "s")
    assert study.noise > 0 and len(study._placebos) == 8
    assert not set(study._placebos) & set(study.columns)
    r = study.try_batch([add("km", "end - start"), {"do": "drop_columns", "columns": study._placebos[0]}])
    assert r[0]["verdict"] == "kept" and r[1]["verdict"] == "invalid"
    base = np.ones(400)
    new = base - np.random.default_rng(0).normal(.05, .1, 400)
    assert gain_z(base, new, np.arange(400)) > 5 > 2 > gain_z(base, new, np.arange(400), noise=.05)


def test_ag4_an_idea_may_build_on_another_one(trips, tmp_path):
    study = agent.Study(trips, agent.StudySettings("cost"), tmp_path / "s")
    r = study.try_batch([add("km", "end - start"), add("km again", "`km` * 2"), add("rough", "log(km) + noise")])
    assert [x["verdict"] == "invalid" for x in r] == [False] * 3
    assert r[1]["action"]["formula"] == "(end - start) * 2"
    assert "end - start" in study.command(r[2]["action"])


def test_ag4_only_algorithms_that_add_something(trips, tmp_path):
    study = agent.Study(trips, agent.StudySettings("cost"), tmp_path / "s")
    assert "elastic_net" in study.algorithms and "svr" in study.algorithms and "lightgbm" not in study.algorithms
    r = study.try_batch([{"do": "try_algorithm", "name": n} for n in ("elastic_net", "xgboost", "magic")])
    assert r[0]["verdict"] in ("added to the final comparison", "clearly worse")
    assert "anyway" in r[1]["note"] and "unknown algorithm" in r[2]["note"]


def test_ag8_continues_after_an_interruption(trips, tmp_path):
    s = agent.StudySettings("cost", max_batches=3)
    first = agent.Study(trips, s, tmp_path / "s")
    first.try_batch([add("km", "end - start")])
    again = agent.Study(trips, s, tmp_path / "s", resume=True)
    assert again.state == first.state and again.batches == 1 and len(again.tried) == 1
    assert again.noise == first.noise and (again.work == first.work).all() and np.allclose(again.base, first.base)
    assert again.try_batch([add("x", "end-start")])[0]["note"] == "already tried"
    assert again.try_batch([{"do": "tune"}])[0]["verdict"] == "noted" and again.state["tune"]
    assert "batches" in again.over()
    with pytest.raises(agent.StudyError, match="other data"):
        agent.Study(trips.head(500), s, tmp_path / "s", resume=True)


def test_ag8_stops_after_dry_batches_and_tokens(trips, tmp_path):
    llm = Scripted(*[{"actions": [add(f"j{i}", f"noise * {i + 2}")]} for i in range(9)])
    report = agent.run(trips, "cost", llm=llm, out=tmp_path / "a", max_hours=.02)
    assert len(report["experiments"]) == 2 and report["delivered"] == "plain"
    assert "No idea clearly helped" in report["verdict"] and "agent" not in report["test"]
    llm = Scripted(*[{"actions": [add(f"j{i}", f"noise * {i + 2}")]} for i in range(9)])
    agent.run(trips, "cost", llm=llm, out=tmp_path / "b", max_hours=.02, max_tokens=100)
    assert len(llm.seen) == 1


def test_ag9_a_model_that_fails(trips, tmp_path):
    class Broken(Scripted):
        def generate(self, *args, **kw):
            if not self.replies:
                raise ConnectionError("nobody there")
            return super().generate(*args, **kw)

    with pytest.raises(agent.StudyError, match="nobody there.*--resume"):
        agent.run(trips, "cost", llm=Broken(), out=tmp_path / "a")
    report = agent.run(trips, "cost", llm=Broken({"actions": [add("km", "end - start")]}), out=tmp_path / "b",
                       max_hours=.02)
    assert report["kept"]["formulas"] and report["delivered"] == "agent"  # what was found is not lost


# ---- the data check inside a study ------------------------------------------------------------------
def test_ag2_careful_choice_when_nobody_answers(loans, tmp_path):
    s = agent.Study(loans, agent.StudySettings("defaulted"), tmp_path / "a")
    assert "fees" not in s.X.columns and s.decisions[0]["by"] == "assumed"
    assert "--drop fees" in s.command()
    asked = []
    s = agent.Study(loans, agent.StudySettings("defaulted"), tmp_path / "b", ask=lambda f: asked.append(f) or True)
    assert "fees" in s.X.columns and s.decisions[0]["by"] == "you" and len(asked) == 1
    s = agent.Study(loans, agent.StudySettings("defaulted", keep=["fees"]), tmp_path / "c")
    assert "fees" in s.X.columns


def test_ag3_people_and_dates_are_locked_away_whole(tmp_path):
    rng = np.random.default_rng(2)
    who = np.repeat(np.arange(60), 10)
    level = rng.normal(0, 3, 60)[who]
    df = pd.DataFrame({"patient_id": who, "x": rng.normal(size=600), "day": pd.date_range("2024-01-01", periods=600)})
    df["y"] = df.x + level + rng.normal(0, .2, 600)
    s = agent.Study(df.drop(columns="day"), agent.StudySettings("y", group_col="patient_id"), tmp_path / "g")
    assert not set(who[s.work]) & set(who[s._test])
    assert all(not set(s.units[tr]) & set(s.units[va]) for tr, va in s.folds + s.other_folds)
    assert set(s.folds[0][1]) not in [set(va) for _, va in s.other_folds]
    s = agent.Study(df, agent.StudySettings("y", time_col="day"), tmp_path / "t")
    assert df.day[s.work].max() < df.day[s._test].min()
    assert "--time-col day" in s.command()


def test_copies_stay_together(tmp_path):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    df["y"] = df.a + rng.normal(size=300)
    df = pd.concat([df, df.head(200)], ignore_index=True)
    s = agent.Study(df, agent.StudySettings("y"), tmp_path / "s")
    assert not set(df.a[s.work]) & set(df.a[s._test])


@pytest.mark.parametrize("settings, message", [
    ({"target": "nope"}, "no column"), ({"target": "cost", "drop": ["nope"]}, "no column"),
    ({"target": "cost", "group_col": "city", "time_col": "start"}, "either"),
    ({"target": "cost", "drop": ["start", "end", "noise", "city"]}, "No columns are left"),
    ({"target": "cost", "metric": "accuracy"}, "accuracy")])
def test_settings_that_cannot_work_say_why(trips, tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        agent.Study(trips, agent.StudySettings(**settings), tmp_path / "s")


def test_gain_counts_people_not_rows():
    rng = np.random.default_rng(0)
    base = np.ones(1000)
    person = np.repeat(np.arange(10), 100)
    new = base - rng.normal(.1, .3, 10)[person]
    assert gain_z(base, new, np.arange(1000)) > 3 * abs(gain_z(base, new, person))
    assert gain_z(base, base, person) == 0


# ---- which model, and what it sees ----------------------------------------------------------------------
def test_ag10_an_online_model_gets_no_values(loans, tmp_path):
    study = agent.Study(loans.assign(city=np.where(loans.age > 40, "Pune", "Delhi")),
                        agent.StudySettings("defaulted"), tmp_path / "s")
    private = describe_table(study, share_examples=False)
    assert "income" in private and "Pune" not in private and '"Yes"' not in private and "class 1" in private
    assert "Pune" in describe_table(study, share_examples=True)
    assert "fees" not in private


def test_which_models_are_online_or_small():
    assert is_online(Scripted(provider="anthropic")) and is_online(Scripted(provider="openai"))
    assert not is_online(Scripted(provider="openai", base_url="http://localhost:1234/v1"))
    assert is_online(Scripted(provider="ollama", base="https://ollama.example.com"))
    assert not is_online(Scripted(provider="ollama", base="http://127.0.0.1:11434"))
    assert is_small(Scripted()) and not is_small(Scripted(model="qwen3.5:27b"))
    assert not is_small(Scripted(provider="anthropic"))


def test_ollama_gets_room_for_the_prompt_and_leaves_the_memory(trips, tmp_path):
    """Ollama cuts prompts at 4,096 tokens without a word, and holds the model in memory."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    asked = []

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked.append((self.path, body))
            answer = json.dumps({"message": {"content": '{"actions": [{"do": "stop"}]}'}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm = agent.choose_llm("ollama:some:9b", url=f"http://127.0.0.1:{server.server_port}", local_only=True)
        llm.generate("s", [{"role": "user", "content": "short"}], 100)
        llm.generate("s", [{"role": "user", "content": "long " * 3000}], 1600)
        llm.generate("s", [{"role": "user", "content": "short"}], 100)
        agent.run(trips, "cost", llm=llm, out=tmp_path / "s", max_hours=.02)
    finally:
        server.shutdown()
    sizes = [body["options"].get("num_ctx") for path, body in asked[:3]]
    assert sizes == [None, 8192, 8192]
    assert asked[-1] == ("/api/generate", {"model": "some:9b", "keep_alive": 0})


def test_a_local_openai_server_is_asked_not_to_think(monkeypatch):
    """Thinking models would use up the reply before they answer (as with Ollama, SPEC Q-35)."""
    pytest.importorskip("openai")
    from types import SimpleNamespace

    from medley_waters.rag.llm import OpenAILLM

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    seen = []

    class Refused(Exception):
        status_code = 400

    def create(**kw):
        seen.append("extra_body" in kw)
        if "extra_body" in kw:
            raise Refused
        message = SimpleNamespace(content="hi", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    llm = OpenAILLM("m", "http://localhost:1234/v1", 0.0)
    monkeypatch.setattr(llm.client.chat.completions, "create", create)
    assert [llm.generate("s", [{"role": "user", "content": "x"}]).text for _ in range(2)] == ["hi", "hi"]
    assert seen == [True, False, False]  # asked once; this server does not know the setting


def test_choosing_a_model(monkeypatch):
    assert agent.choose_llm("none") is None
    from medley_waters.rag import llm as llm_mod

    monkeypatch.setattr(llm_mod, "ollama_models", lambda *a, **k: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert agent.choose_llm("auto", device="cpu") is None  # no surprise download
    monkeypatch.setattr(llm_mod, "ollama_models", lambda *a, **k: ["qwen3.5:9b"])
    assert agent.choose_llm("auto").name == "ollama:qwen3.5:9b"
    with pytest.raises(ValueError, match="Unknown language model"):
        agent.choose_llm("gpt")
    with pytest.raises(ValueError, match="local"):
        agent.choose_llm("anthropic", local_only=True)


@pytest.mark.parametrize("text, value", [
    ('Sure!\n```json\n{"a": [1, 2,],}\n```', {"a": [1, 2]}), ('<think>{x}</think> {"a": 1} bye', {"a": 1}),
    ('[{"do": "stop"}]', [{"do": "stop"}]), ("no idea", None)])
def test_read_json(text, value):
    assert read_json(text) == value


def test_fixed_plan_needs_no_model(trips, tmp_path):
    study = agent.Study(trips, agent.StudySettings("cost"), tmp_path / "s")
    plan = fixed_plan(study)
    assert "`end` - `start`" in {a.get("formula") for a in plan}
    assert any(r["verdict"] == "kept" for r in study.try_batch(plan, source="plan"))


# ---- the conversation --------------------------------------------------------------------------------------
def test_ag12_plain_answers(loans):
    c = Conversation(loans)
    assert "What do you want to predict" in c.question()
    assert "name of one of the columns" in c.answer("the weather")
    assert c.answer("I want to predict Defaulted, please") == ""
    assert "What will you use" in c.question()
    c.answer("decide on the day they apply")
    assert "Which mistakes" in c.question()
    assert c.answer("9") != ""
    c.answer("4")
    assert "fees" in c.question()
    assert "yes, no" in c.answer("perhaps")
    c.answer("No.")
    assert c.question() is None
    assert "Leave out: fees" in c.plan() and "roc_auc" in c.plan()
    assert c.settings() == {"target": "defaulted", "goal": "decide on the day they apply", "metric": "roc_auc"}


def test_ag12_the_conversation_decides_the_study(loans, tmp_path):
    c = Conversation(loans, target="defaulted", goal="x", metric="roc_auc")
    c.question()
    c.answer("yes")
    s = c.settings()
    study = agent.Study(loans, agent.StudySettings(**s), tmp_path / "s", ask=c.ask)
    assert "fees" in study.X.columns and study.decisions[0]["by"] == "you"


def test_ag12_a_model_reads_free_answers(loans):
    llm = Scripted(
        {"say": "Then we predict defaults.", "set": {"target": "Defaulted"}},
        {"say": "So fees cannot be used.", "set": {"goal": "decide at the counter", "drop": ["fees", "ghost"]}},
        {"say": "It puts risky people first.", "set": {"metric": None}},
        {"say": "", "set": {"metric": "profit"}},
        {"say": "Good.", "set": {"metric": "roc_auc"}},
        {"say": "Noted.", "set": {"max_hours": 2, "device": "gpu"}})
    c = Conversation(loans, llm)
    c.question()
    assert c.answer("who will not pay back?") == "Then we predict defaults."
    c.question()
    c.answer("We decide at the counter, the fees come later")
    assert c.values["drop"] == ["fees"]
    assert "Which mistakes" in c.question()
    assert "risky" in c.answer("what is roc_auc?") and "Which mistakes" in c.question()
    assert "not one of the options" in c.answer("money")
    c.answer("the order matters")
    assert c.question() is None  # the check found nothing else once fees is gone
    c.answer("you may take two hours")
    assert c.settings()["max_hours"] == 2 and "device" not in c.settings()
    assert "2 h" in c.plan()


def test_ag12_names_are_forgiving(loans):
    c = Conversation(loans.rename(columns={"defaulted": "Loan Status"}))
    assert [c._column(x) for x in ("loan_status", "`Loan Status`", "loan statsu", "status")] == ["Loan Status"] * 3 + [None]


# ---- a study in steps ------------------------------------------------------------------------------------------
def test_ag13_open_questions_stop_the_start(loans, tmp_path):
    settings = agent.StudySettings("defaulted")
    with pytest.raises(agent.OpenQuestions) as e:
        agent.Study(loans, settings, tmp_path / "a", answers={})
    assert [q["id"] for q in e.value.questions] == ["leak:fees"] and e.value.questions[0]["not_known"] == "leave out fees"
    assert not (tmp_path / "a").exists()
    s = agent.Study(loans, settings, tmp_path / "a", answers={"leak:fees": True}, answered_by="Dana")
    assert "fees" in s.X.columns and s.decisions[0]["by"] == "Dana"
    s = agent.Study(loans, settings, tmp_path / "b", answers={"leak:fees": None}, answered_by="Dana")
    assert "fees" not in s.X.columns and s.decisions[0]["by"] == "assumed"
    s = agent.Study(loans, settings, tmp_path / "c", answers={}, careful=True)
    assert "fees" not in s.X.columns and s.decisions[0]["by"] == "assumed"
    with pytest.raises(agent.StudyError, match="no question leak:age"):
        agent.Study(loans, settings, tmp_path / "d", answers={"leak:fees": True, "leak:age": True})


def test_ag13_the_view_says_nothing_about_the_locked_rows(trips, tmp_path):
    s = agent.Study(trips, agent.StudySettings("cost"), tmp_path / "s")
    s.try_batch([add("km", "end - start"), add("cheat", "cost * 2")])
    view = s.view()
    assert view["locked"] == {"rows": 180, "split": "at random"} and view["left"]["batches"] == 4
    assert view["tried"][0]["verdict"] == "kept" and view["tried"][0]["error_change_pct"] < 0
    assert "note" in view["tried"][1] and "720 rows" in view["table"] and "Pune" not in view["table"]
    assert "Pune" in s.view(share_examples=True)["table"]


def test_ag13_no_ideas_once_the_test_was_started(trips, tmp_path, monkeypatch):
    s = agent.Study(trips, agent.StudySettings("cost", max_hours=.02), tmp_path / "s")
    monkeypatch.setattr(s, "_open_test", lambda models: 1 / 0)  # a crash in the middle of the end
    with pytest.raises(ZeroDivisionError):
        s.finish()
    again = agent.Study(trips, s.s, tmp_path / "s", resume=True)
    assert "final test" in again.over()
    with pytest.raises(agent.StudyError, match="no more ideas"):
        again.try_batch([add("km", "end - start")])
    assert again.finish()["delivered"] == "plain"


def test_ag8_a_step_does_not_repeat_the_check(trips, tmp_path, monkeypatch):
    from medley_waters.data import checks

    first = agent.Study(trips, agent.StudySettings("cost"), tmp_path / "s")
    monkeypatch.setattr(checks, "check_data", lambda *a, **kw: 1 / 0)
    again = agent.Study(trips, first.s, tmp_path / "s", resume=True)
    assert again.check == first.check and (again.base == first.base).all()
    np.save(tmp_path / "s" / "base.npy", first.base * 2)  # left over from a crash: measured again
    assert np.allclose(agent.Study(trips, first.s, tmp_path / "s", resume=True).base, first.base)


def test_ag14_a_second_study_of_the_same_table_says_so(finished, trips):
    _, out, *_ = finished
    s = agent.Study(trips, agent.StudySettings("cost", max_hours=.02), out.parent / "second")
    assert s.tested_before == 1
    report = s.finish()
    assert "already tested in 1 earlier study" in (out.parent / "second" / "report.md").read_text(encoding="utf-8")
    assert report["tested_before"] == 1
    assert agent.Study(trips.head(800), agent.StudySettings("cost"), out.parent / "third").tested_before == 0


def test_mw_study_commands(loans, tmp_path, capsys):
    from medley_waters.cli import main

    loans.to_csv(tmp_path / "loans.csv", index=False)
    data, study = str(tmp_path / "loans.csv"), str(tmp_path / "s")
    start = ["study", "start", data, "-t", "defaulted", "-o", study, "--max-hours", ".02"]
    assert main(start) == 2
    assert '--answer "leak:fees=yes"' in capsys.readouterr().out
    assert main([*start, "--answer", "leak:fees=perhaps"]) == 1 and "yes, no or unknown" in capsys.readouterr().err
    assert main([*start, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "needs_answers"
    assert main([*start, "--answer", "leak:fees=no", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["left_out"] == ["fees"]

    assert main(["study", "try", study]) == 1 and "Which ideas?" in capsys.readouterr().err
    assert main(["study", "try", study, *["--add=a = age * 2"] * 9]) == 1 and "9 ideas at once" in capsys.readouterr().err
    assert main(["study", "try", study, "--add", "burden = loan / income", "--drop", "age", "--tune"]) == 0
    out = capsys.readouterr().out
    assert "burden = loan / income" in out and "without age" in out and "Batches left: 4" in out
    (tmp_path / "ideas.json").write_text(json.dumps([add("x", "fees * 2")]))
    assert main(["study", "try", study, "--ideas", str(tmp_path / "ideas.json"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["verdict"] == "invalid"
    assert main(["study", "finish", study, "--json"]) == 0
    assert "verdict" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert set(np.ravel(mw.load(tmp_path / "s" / "model").predict(loans.head(40)))) <= {"Yes", "No"}
    assert main(["study", "finish", study]) == 1 and "is finished" in capsys.readouterr().err
    assert main(["study", "try", str(tmp_path), "--tune"]) == 1 and "holds no study" in capsys.readouterr().err


# ---- the command ----------------------------------------------------------------------------------------------
def test_mw_agent_command(loans, tmp_path, capsys, monkeypatch):
    from medley_waters import agent_cli
    from medley_waters.cli import main

    loans.to_csv(tmp_path / "loans.csv", index=False)
    data = str(tmp_path / "loans.csv")
    assert main(["agent", data, "--json"]) == 1
    assert "--target is required" in capsys.readouterr().err
    assert main(["agent", data, "-t", "defaulted", "--llm", "none", "--max-batches", "1", "--max-hours", ".02",
                 "--json", "-o", str(tmp_path / "s")]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["decisions"][0]["action"] == "left out fees" and report["metric"] == "f1_macro"
    assert set(np.ravel(mw.load(tmp_path / "s" / "model").predict(loans.head(40)))) <= {"Yes", "No"}
    assert main(["agent", "--resume", str(tmp_path / "s"), "--llm", "none"]) == 1
    assert "is finished" in capsys.readouterr().err

    answers = iter(["defaulted", "", "", "no", "no"])
    monkeypatch.setattr(agent_cli, "_interactive", lambda args: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main(["agent", data, "--llm", "none"]) == 0
    out = capsys.readouterr().out
    assert "This is the plan" in out and "Leave out: fees" in out and "Nothing was started" in out
