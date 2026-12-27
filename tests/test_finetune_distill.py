"""Acceptance tests for distillation, SPEC FT-37 .. FT-41. Offline and on the CPU, with a
tiny random chat model; the check on real models and GPUs is in the notebook."""
import json
import shutil
import sys

import pandas as pd
import pytest

if sys.version_info < (3, 11):
    pytest.skip("mw finetune needs Python 3.11", allow_module_level=True)
for _m in ("trl", "peft", "datasets"):
    pytest.importorskip(_m)

import _tiny_text_models as tiny  # noqa: E402
from test_finetune import _mcp, orders  # noqa: E402

from medley_waters import finetune  # noqa: E402
from medley_waters.cli import main  # noqa: E402
from medley_waters.finetune import FinetuneError, Settings, describe_options, distill  # noqa: E402
from medley_waters.finetune import evaluate as ev  # noqa: E402
from medley_waters.finetune.data import load_examples  # noqa: E402

ANSWERED = 120

_offline = pytest.fixture(scope="module", autouse=True)(tiny.no_embedding_model)


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("distill")
    rows = orders().sample(frac=1, random_state=0).reset_index(drop=True)
    rows.loc[ANSWERED:, "answer"] = None
    rows.to_csv(d / "orders.csv", index=False)
    other = orders()  # the same task with other questions, so the teacher has not seen these
    other["question"] = other["question"].str.replace("in the city", "a")
    other.to_csv(d / "teach.csv", index=False)
    return d


@pytest.fixture(scope="module")
def tiny_model(work):
    return tiny.build_chat(work)


@pytest.fixture(scope="module")
def student(tiny_model):
    return {"model": tiny_model, "lr": 0.005, "rank": 32, "epochs": 1.0, "batch_size": 8, "device": "cpu"}


@pytest.fixture(scope="module")
def teacher(work, student):
    return str(finetune.train(str(work / "teach.csv"), out=work / "teacher", adapter_only=True, generate=24, system="yes",
                              **{**student, "epochs": 4.0}).folder)


@pytest.fixture(scope="module")
def distilled(work, student, teacher):
    events = []
    model = finetune.train(str(work / "orders.csv"), out=work / "small", method="distill", teacher=teacher,
                           show=events.append, **student)
    model.events = events
    return model


def table(answers: list) -> pd.DataFrame:
    return pd.DataFrame({"question": [f"q {i}" for i in range(len(answers))], "answer": answers})


# ---- FT-37: who answers what -----------------------------------------------------------
def test_ft37_rows_without_an_answer_are_for_the_teacher():
    df = pd.concat([table(["a", None, "  ", "b"]), pd.DataFrame({"question": ["Q  0", None], "answer": [None, None]})])
    asked = []
    got = load_examples(df, unanswered=asked)
    assert [e.answer for e in got.examples] == ["a", "b"]
    assert [e.context[0]["content"] for e in asked] == ["q 1", "q 2", "Q  0"]
    assert sum(load_examples(df).dropped.values()) == 4  # SFT leaves them out
    chats = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], [{"role": "user", "content": "a?"}]]
    asked = []
    got = load_examples(pd.DataFrame({"messages": chats}), unanswered=asked)
    assert len(got.examples) == len(asked) == 1 and asked[0].context == chats[1] and not asked[0].has_answer


def test_ft37_your_answer_wins_over_the_teachers():
    df = pd.concat([table(["a", "b"]), table([None, None, None])])
    asked = []
    got = load_examples(df, unanswered=asked)
    assert [e.context[0]["content"] for e in asked] == ["q 2"]
    assert got.dropped["question answered in another row"] == 2


def test_ft37_held_out_questions_are_yours_and_never_taught():
    df = table([f"a {i}" for i in range(100)] + [None] * 300)
    df.loc[300:399, "question"] = [f"Q  {i}!" for i in range(100)]  # not the same question as "q 1"
    df.loc[200:299, "question"] = [f"Q  {i}" for i in range(100)]  # the same, written differently
    asked = []
    got = load_examples(df, unanswered=asked)
    p = distill.split(got.examples, asked, 0, None, {})
    assert p["direct"] and p["truth"] and all(e.has_answer for part in p["split"].values() for e in part)
    held = {e.group() for part in ("valid", "test") for e in p["split"][part]}
    assert not held & {e.group() for e in p["asked"]} and len(p["asked"]) == 300 - len(held)
    written = {e.context_key(): {"answer": "x", "problem": "cut off" if i % 4 == 0 else ""} for i, e in enumerate(p["asked"])}
    parts = distill.add_answers(p, written, 0)
    taught = [e for e in parts["train"] if e.taught]
    more = [e for e in parts["valid"] if e.taught]
    usable = sum(not r["problem"] for r in written.values())
    assert len(taught) + len(more) == usable and len(more) == usable // 10
    assert parts["test"] == p["split"]["test"] and len(parts["train"]) == len(p["split"]["train"]) + len(taught)
    assert not {e.group() for e in taught} & {e.group() for e in more}


def test_ft37_what_the_teacher_learned_from_is_never_a_test_question():
    df = table([f"a {i}" for i in range(100)] + [None] * 10)
    asked = []
    got = load_examples(df, unanswered=asked)
    seen = {"train": [e.key() for e in got.examples[:60]], "valid": [e.key() for e in got.examples[60:70]]}
    p = distill.split(got.examples, asked, 0, None, seen)
    assert not {e.key() for e in p["split"]["test"]} & {*seen["train"], *seen["valid"]}


def test_ft37_nothing_to_teach_is_an_error():
    with pytest.raises(FinetuneError, match="already has an answer"):
        distill.split(load_examples(table(["a"] * 30)).examples, [], 0, None, {})


def test_ft37_options():
    with pytest.raises(FinetuneError, match="needs --teacher"):
        Settings(method="distill").validate()
    with pytest.raises(FinetuneError, match="--teacher.*distill"):
        Settings(teacher="a/b").validate()
    with pytest.raises(FinetuneError, match="--start does not work"):
        Settings(method="distill", teacher="a/b", start="run").validate()
    with pytest.raises(FinetuneError, match="--generate must be at least 1"):
        Settings(method="distill", teacher="a/b", generate=0).validate()
    assert Settings(method="distill", teacher="a/b").validate().lr == Settings().validate().lr
    assert {r["flag"] for r in describe_options()} >= {"--teacher"}


def test_ft37_the_teacher_cannot_be_the_small_model(work, student, tiny_model, tmp_path):
    with pytest.raises(FinetuneError, match="same model"):
        finetune.train(str(work / "orders.csv"), out=tmp_path / "x", method="distill", teacher=tiny_model, **student)


# ---- FT-38, FT-40: a whole run -----------------------------------------------------------
def test_ft40_the_small_model_learns_from_both(distilled, work):
    r, folder = distilled.report, distilled.folder
    c, e = r["comparison"], r["examples"]
    assert set(c["scores"]) == {"original", "original_with_examples", "tuned_directly", "tuned", "teacher"}
    assert c["scores"]["tuned"]["loss"] < c["scores"]["tuned_directly"]["loss"]
    assert "loss" not in c["scores"]["teacher"] and c["scores"]["teacher"]["exact_match"] > 0.8
    assert set(c["verdict"]) == {"tuned_directly", "original", "original_with_examples"}  # the teacher is no rival
    assert set(c["seconds_per_answer"]) == {"tuned", "teacher"} and not c["agreement_only"]
    assert r["teacher"]["written"] == 240 - ANSWERED - sum(r["teacher"]["left_out"].values())
    direct = finetune.load(folder / "direct")
    assert direct.report["method"] == "sft" and direct.report["comparison"]["scores"]["tuned"] == {
        k: v for k, v in c["scores"]["tuned_directly"].items()}
    assert e["train"] == direct.report["examples"]["train"] + e["train_from_teacher"]
    assert e["test"] == direct.report["examples"]["test"]
    assert {p.name for p in folder.iterdir()} == {"adapter", "merged", "direct", "report.json", "questions.json",
                                                  "test_answers.jsonl", "teacher_answers.jsonl", "progress.jsonl", "prompt"}
    row = json.loads((folder / "test_answers.jsonl").read_text().splitlines()[0])
    assert {"tuned_directly", "tuned", "teacher"} <= set(row)


def test_ft38_the_answers_can_be_read(distilled, work):
    rows = [json.loads(x) for x in (distilled.folder / "teacher_answers.jsonl").read_text(encoding="utf-8").splitlines()]
    table = pd.read_csv(work / "orders.csv")
    assert len(rows) == 240 - ANSWERED and set(rows[0]) == {"id", "row", "question", "answer", "problem"}
    assert all(table["question"][r["row"]] == r["question"] and pd.isna(table["answer"][r["row"]]) for r in rows)
    right = {q: a for q, a in zip(orders()["question"], orders()["answer"])}
    assert sum(right[r["question"]] == r["answer"] for r in rows) > 0.8 * len(rows)
    assert distilled.settings.system == "yes"  # taken over from the teacher


def test_ft40_the_run_is_told_step_by_step(distilled):
    said = [e["message"] for e in distilled.events if e.get("message")]
    steps = [next(i for i, m in enumerate(said) if m.startswith(f"Step {n} of 3")) for n in (1, 2, 3)]
    assert steps == sorted(steps) and any("The teacher has written 120 of 120" in m for m in said)
    assert any("120 of them without an answer" in m for m in said)


def test_ft40_commands_describe_and_repeat_the_comparison(distilled, work, capsys):
    from medley_waters.finetune_cli import print_comparison

    assert main(["finetune", "info", str(distilled.folder)]) == 0
    out = capsys.readouterr().out
    assert "with DISTILL" in out and "teacher:" in out and "Distilled vs tuned directly on your answers" in out
    assert "Time per answer" in out
    c = distilled.evaluate(orders().head(40), generate=20)
    assert set(c["scores"]) == {"original", "original_with_examples", "tuned_directly", "tuned"}
    print_comparison(c)
    assert "Distilled vs original" in capsys.readouterr().out


def test_ft38_corrected_answers_teach_another_model(distilled, work, student):
    rows = [json.loads(x) for x in (distilled.folder / "teacher_answers.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["answer"] = "blue | blue"
    mine = work / "corrected.jsonl"
    mine.write_text("".join(json.dumps(r) + "\n" for r in rows[:100]) + '{"id": "cut sho')
    model = finetune.train(str(work / "orders.csv"), out=work / "again", method="distill", teacher=str(mine),
                           adapter_only=True, **{**student, "epochs": 0.5})
    t = model.report["teacher"]
    assert t["written"] + sum(t["left_out"].values()) == 100 and t["never_asked"] == 20
    assert "teacher" not in model.report["comparison"]["scores"]  # a file cannot answer the test
    assert "blue | blue" in (model.folder / "teacher_answers.jsonl").read_text()


# ---- FT-39: is the teacher any good? -----------------------------------------------------
def test_ft39_a_teacher_that_is_clearly_worse_stops_the_run(work, student, tmp_path):
    """The teacher is an untrained model, and there are enough validation questions to be sure."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bad = tmp_path / "bad"
    m = AutoModelForCausalLM.from_pretrained(student["model"])
    torch.nn.init.normal_(m.lm_head.weight)
    m.save_pretrained(bad)
    AutoTokenizer.from_pretrained(student["model"]).save_pretrained(bad)
    rows = pd.concat([orders(), orders().assign(question=lambda d: d["question"].str.replace("in the city", "a"))])
    rows = rows.reset_index(drop=True)
    rows.loc[460:, "answer"] = None
    rows.to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(FinetuneError, match="teacher is worse than the small model tuned directly.*direct"):
        finetune.train(str(tmp_path / "d.csv"), out=tmp_path / "run", method="distill", teacher=str(bad), **student)
    assert finetune.load(tmp_path / "run" / "direct").report["comparison"]["scores"]["tuned"]["exact_match"] > 0.5
    assert not (tmp_path / "run" / "teacher_answers.jsonl").exists()  # it wrote nothing


def test_ft39_check_times_all_steps_and_trains_nothing(work, student, teacher, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["finetune", "check", str(work / "orders.csv"), "--method", "distill", "--teacher", teacher, "--device", "cpu",
            "--model", student["model"]]
    assert main([*args, "--json"]) == 0
    r = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert r["teacher"]["tried"]["score"] > 0.8 and r["estimate"]["answers_to_write"] == 240 - ANSWERED
    assert all(r["estimate"][k] > 0 for k in ("tuned_directly", "teacher_writes", "distilled"))
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "to answer 120 questions" in out and "Rival:" in out and "Nothing was trained" in out
    assert not list(tmp_path.iterdir())


# ---- FT-41: without answers, with a time budget, interrupted, on two GPUs --------------------
def test_ft41_without_answers_only_agreement_is_reported(work, student, teacher, capsys):
    from medley_waters.finetune_cli import print_comparison

    asked = orders()[["question"]].assign(answer=None)
    model = finetune.train(asked, out=work / "blind", method="distill", teacher=teacher, adapter_only=True, **student)
    c = model.report["comparison"]
    r = finetune.check(asked, method="distill", teacher=teacher, **student)
    assert r["estimate"]["tuned_directly"] is None and r["estimate"]["distilled"] > 0
    assert r["estimate"]["answers_to_write"] == 240 and not r["teacher"]["tried"]["with_your_answers"]
    assert c["agreement_only"] and "not whether either is right" in c["advice"]
    assert "teacher" not in c["scores"] and "tuned_directly" not in c["scores"]
    assert not (model.folder / "direct").exists()
    print_comparison(c)
    assert "with the teacher's answers" in capsys.readouterr().out


def test_ft41_a_resumed_run_repeats_nothing(work, student, teacher, distilled, monkeypatch):
    """Interrupted while the teacher writes: the tuned rival and the written answers stay."""
    from medley_waters.finetune import launch

    real, folder = launch._launch, work / "cut"

    def cut(where, s, p, mode, show, resuming=False, step=None):
        if step["job"] == "teach":
            raise KeyboardInterrupt
        return real(where, s, p, mode, show, resuming, step)

    monkeypatch.setattr(launch, "_launch", cut)
    with pytest.raises(KeyboardInterrupt):
        finetune.train(str(work / "orders.csv"), out=folder, method="distill", teacher=teacher, adapter_only=True, **student)
    done = (distilled.folder / "teacher_answers.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    half = [json.dumps({**json.loads(x), "answer": "red | red"}) + "\n" for x in done[:50]]
    (folder / "teacher_answers.jsonl").write_text("".join(half) + done[50][:30])
    before = (folder / "direct" / "report.json").stat().st_mtime_ns
    jobs = []
    monkeypatch.setattr(launch, "_launch", lambda *a, **k: (jobs.append(a[6]["job"]), real(*a, **k))[1])
    model = finetune.resume(folder)
    rows = [json.loads(x) for x in (folder / "teacher_answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert jobs == ["teach", "distill"] and before == (folder / "direct" / "report.json").stat().st_mtime_ns
    assert len(rows) == len({r["id"] for r in rows}) == 120 and sum(r["answer"] == "red | red" for r in rows) >= 50
    assert model.report["comparison"]["scores"]["tuned_directly"] == distilled.report["comparison"]["scores"]["tuned_directly"]


def test_ft41_the_teacher_leaves_time_for_the_training(tmp_path):
    import time

    s = Settings(method="distill", teacher="a/b", max_hours=1.0).validate()
    asked = []
    load_examples(table([None] * 200), unanswered=asked)
    t = distill.Teach({"settings": s.to_dict(), "folder": str(tmp_path), "device": "cpu", "asked": asked, "teacher": {},
                       "started": time.time() - 3600 * (distill.TEACHER_UNTIL - 0.01)})
    t.answer = lambda part: (setattr(t, "started", t.started - 30), [("x", "")] * len(part))[1]
    t.write()
    assert len(distill.read_answers(tmp_path / "teacher_answers.jsonl")) == 2 * distill.AT_ONCE


@pytest.mark.skipif(sys.platform != "linux", reason="several GPUs are supported on Linux only")
def test_ft41_two_processes(work, student, teacher, monkeypatch):
    from medley_waters.finetune import launch

    monkeypatch.setattr(launch, "_workers", lambda *a: 2)
    model = finetune.train(str(work / "orders.csv"), out=work / "pair", method="distill", teacher=teacher, adapter_only=True,
                           **student)
    rows = [json.loads(x) for x in (model.folder / "teacher_answers.jsonl").read_text(encoding="utf-8").splitlines()]
    right = {q: a for q, a in zip(orders()["question"], orders()["answer"])}
    assert model.report["hardware"]["processes"] == 2 and len(rows) == len({r["id"] for r in rows}) == 120
    assert sum(right[r["question"]] == r["answer"] for r in rows) > 0.8 * len(rows)  # answers belong to their questions


# ---- FT-40: verdicts -----------------------------------------------------------------------
def test_ft40_verdicts_and_the_gap():
    import numpy as np

    examples = [e for e in load_examples(table(["a"] * 200)).examples]

    def run(direct, small, big):
        def result(right):
            return {"loss": None, "answers": ["a"] * 200, "seconds_per_answer": 1.0,
                    "scores": {"exact_match": np.r_[np.ones(right), np.zeros(200 - right)]}}
        return ev.summarize({"original": result(20), ev.DIRECT: result(direct), ev.TUNED: result(small),
                             ev.TEACHER: result(big)}, examples, 0)

    c = run(100, 130, 160)
    assert c["advice"].startswith("Distillation helped") and c["teacher"]["gap_closed"] == pytest.approx(0.5)
    assert c["teacher"]["difference"]["verdict"] == "worse"  # reported, but no part of the verdict
    assert "teacher" not in c["verdict"]
    assert run(130, 100, 160)["advice"].startswith("The teacher's answers made the small model worse")
    c = run(130, 131, 131)
    assert c["advice"].startswith("No clear gain") and c["teacher"]["gap_closed"] is None


# ---- FT-31, P-10: agents ----------------------------------------------------------------
def test_p10_an_agent_can_distill_inside_the_workspace(work, student, teacher, tmp_path):
    foreign = work / "foreign"
    foreign.mkdir()
    outside = tmp_path / "teacher_answers.jsonl"
    outside.write_text("{}")
    state = {"settings": {"teacher": str(tmp_path), "model": "a/b"}, "data": {"source": str(work / "orders.csv")}}
    (foreign / "run.json").write_text(json.dumps(state))
    ok = {"data": "orders.csv", "method": "distill", "teacher": teacher, "llm": student["model"], "device": "cpu",
          "wait_seconds": 200}
    _, results = _mcp(work, [("finetune_check", {**ok, "teacher": str(tmp_path)}),
                             ("finetune_check", {**ok, "teacher": str(outside)}),
                             ("finetune_train", {"resume": "foreign"}), ("finetune_check", ok)])
    for r in results[:-1]:
        assert r.is_error and "outside the workspace" in r.content[0].text
    job = results[-1].structured_content
    assert job["status"] == "succeeded" and job["result"]["estimate"]["answers_to_write"] == 120, job
    shutil.rmtree(foreign)
