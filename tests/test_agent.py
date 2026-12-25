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
    assert events[0] == "started" and events[-1] == "finished" and events.count("experiment") == 7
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


def test_ag8_continues_after_an_interruption(trips, tmp_path):
    s = agent.StudySettings("cost", max_batches=3)
    first = agent.Study(trips, s, tmp_path / "s")
    first.try_batch([add("km", "end - start")])
    again = agent.Study(trips, s, tmp_path / "s", resume=True)
    assert again.state == first.state and again.batches == 1 and len(again.tried) == 1
    assert (again.work == first.work).all() and np.allclose(again.base, first.base)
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
    assert all(not set(s.units[tr]) & set(s.units[va]) for tr, va in s.folds)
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


def test_choosing_a_model():
    assert agent.choose_llm("none") is None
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
        {"say": "It puts risky people first.", "set": {}},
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
