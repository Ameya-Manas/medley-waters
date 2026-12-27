"""Acceptance tests for GRPO, SPEC FT-32 .. FT-36. Offline and on the CPU, with a tiny
random chat model; the check on a real model and GPUs is in the notebook."""
import json
import sys

import numpy as np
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
from medley_waters.finetune import FinetuneError, Settings, describe_options, grpo, rewards  # noqa: E402
from medley_waters.finetune import evaluate as ev  # noqa: E402
from medley_waters.finetune.data import Example, load_examples, split_examples  # noqa: E402

GRPO = {"method": "grpo", "reward": "word_overlap", "lr": 0.002, "device": "cpu", "generate": 24}

_offline = pytest.fixture(scope="module", autouse=True)(tiny.no_embedding_model)


def example(answer: str = "", **row) -> Example:
    messages = [{"role": "user", "content": "q"}] + ([{"role": "assistant", "content": answer}] if answer else [])
    return Example(messages, row)


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("grpo")
    orders().to_csv(d / "orders.csv", index=False)
    return d


@pytest.fixture(scope="module")
def tiny_model(work):
    return tiny.build_chat(work)


@pytest.fixture(scope="module")
def half_trained(work, tiny_model):
    """A fine-tuned model that is still often wrong: room for GRPO to improve it."""
    return finetune.train(str(work / "orders.csv"), out=work / "sft", model=tiny_model, lr=0.005, rank=32, epochs=0.35,
                          batch_size=8, device="cpu", generate=24, adapter_only=True, system="yes")


@pytest.fixture(scope="module")
def trained(work, half_trained):
    events = []
    model = finetune.train(str(work / "orders.csv"), out=work / "rl", start=str(half_trained.folder), epochs=2.0,
                           adapter_only=True, show=events.append, **GRPO)
    model.events = events
    return model


# ---- FT-32: rewards ------------------------------------------------------------------
def test_ft32_json_reward_gives_part_of_the_marks():
    want = '{"product": "Blue Lamp", "days": 3, "tags": ["a", "b"]}'
    assert rewards.json_score(want, want) == 1
    assert rewards.json_score('{"tags": ["b", "a"], "days": 3.0, "product": "blue  lamp"}', want) == 1
    wrong_value = rewards.json_score('{"product": "desk", "days": 3, "tags": ["a", "b"]}', want)
    wrong_field = rewards.json_score('{"item": "Blue Lamp", "days": 3, "tags": ["a", "b"]}', want)
    assert 1 / 3 < wrong_field < wrong_value < 1
    assert rewards.json_score('{"x": 1}', want) == pytest.approx(1 / 3)
    for bad in ("", "blue lamp", f"Here you go: {want}", f"```json\n{want}\n```", want[:-1], "3", "[" * 100_000):
        assert rewards.json_score(bad, want) == 0
    assert rewards.json_score('{"any": 1}', "") == 1 and rewards.json_score("nope", "") == 0
    assert rewards.json_score("{}", want) == pytest.approx(1 / 3)


def test_ft32_rewards_are_combined_and_checked(work):
    (work / "mine.py").write_text("def score(answer, row):\n    return row['bonus'] if 'a' in answer else 0\n"
                                  "def bad(answer, row):\n    return float('nan')\n")
    code = f"{work / 'mine.py'}:score"
    assert rewards.Reward(f"exact_match,{code}=3")("a", example("a", bonus=1)) == 1
    assert rewards.Reward(f"exact_match,{code}=3")("b a", example("a", bonus=1)) == 0.75
    assert rewards.parse("json=2, word_overlap") == [("json", 2.0), ("word_overlap", 1.0)]
    assert rewards.map_files(f"json=2,{code}", lambda p: "X.py") == "json=2,X.py:score"
    assert rewards.parse("a=b/x.py:f, a=b/x.py:g=3") == [("a=b/x.py:f", 1.0), ("a=b/x.py:g", 3.0)]
    assert rewards.needs_answers("json,exact_match") and not rewards.needs_answers(f"json,{code}")
    assert rewards.only_built_in("json") and not rewards.only_built_in(code)
    for bad, why in (("nope", "takes exact_match"), ("json=0", "above 0"), ("json=x", "above 0"), ("json,json", "twice"),
                     (f"{work / 'mine.py'}:none", "no function"), ("gone.py:f", "no file")):
        with pytest.raises(FinetuneError, match=why):
            rewards.absolute(bad)
    with pytest.raises(FinetuneError, match="--reward: your function returned NaN"):
        rewards.Reward(f"{work / 'mine.py'}:bad")("a", example())


def test_ft32_options_belong_to_their_method():
    for options, why in (({"method": "grpo"}, "needs --reward"), ({"reward": "json"}, "only with --method grpo"),
                         ({"samples": 4}, "only with --method grpo"),
                         ({"method": "grpo", "reward": "json", "generate": 0}, "--generate"),
                         ({"method": "grpo", "reward": "json", "samples": 1}, "at least 2")):
        with pytest.raises(FinetuneError, match=why):
            Settings(**options).validate()
    s = Settings(method="grpo", reward="json").validate()
    assert (s.samples, s.lr, s.rank, s.epochs) == (8, 5e-5, 16, None)
    assert Settings().validate().lr == 5e-4 and Settings().validate().samples is None
    rows = {r["name"]: r for r in describe_options()}
    assert rows["lr"]["default_by_method"] == {"sft": 5e-4, "grpo": 5e-5, "distill": 5e-4}
    assert rows["reward"]["only_with_method"] == "grpo"


# ---- FT-33: is there anything to learn? ----------------------------------------------
def test_ft33_verdicts():
    def said(differ, mean, built_in=True):
        return grpo.verdict({"questions_that_differ": differ, "mean_reward": mean}, built_in)

    assert said(0.5, 0.5) == "ok" and said(0.1, 0.99) == "ok"
    assert "full marks" in said(0.0, 1.0)
    assert "--start" in said(0.05, 0.001)
    assert "same score" in said(0.0, 0.5) and "same score" in said(0.0, 1.0, built_in=False)


def test_ft33_check_tries_the_reward_and_trains_nothing(work, half_trained, tiny_model, capsys):
    args = ["finetune", "check", str(work / "orders.csv"), "--method", "grpo", "--device", "cpu"]
    assert main(args + ["--start", str(half_trained.folder), "--reward", "word_overlap", "--json"]) == 0
    r = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    tried = r["training"]["tried_before"]
    assert tried["verdict"] == "ok" and tried["questions"] == 20 and tried["answers_per_question"] == 8
    assert tried["example"]["best"]["reward"] > tried["example"]["worst"]["reward"]
    assert r["training"]["estimated_training_seconds"] > 0 and r["training"]["batch_size"] == 4
    assert main(args + ["--model", tiny_model, "--reward", "exact_match"]) == 0
    out = capsys.readouterr().out
    assert "Training would not help: almost no answer earns anything" in out and "best" in out


def test_ft33_a_reward_that_teaches_nothing_stops_the_run(work, tiny_model):
    with pytest.raises(FinetuneError, match="Nothing was trained: almost no answer"):
        finetune.train(str(work / "orders.csv"), out=work / "hopeless", model=tiny_model, **{**GRPO, "reward": "exact_match"})
    assert not (work / "hopeless" / "report.json").exists()


# ---- FT-34: training -----------------------------------------------------------------
def test_ft34_grpo_improves_the_model_it_starts_from(trained):
    c, t = trained.report["comparison"], trained.report["training"]
    assert c["primary_metric"] == "reward" and list(c["scores"]) == ["original", "original_with_examples", "start", "tuned"]
    assert c["scores"]["tuned"]["reward"] > c["scores"]["start"]["reward"] + 0.1 and c["verdict"]["start"] == "better"
    assert set(c["scores"]["tuned"]) == {"loss", "exact_match", "word_f1", "reward", "answer_words"}
    assert t["answers_per_update"] == 32 and t["batch_size"] == 4 and t["planned_updates"] == 96
    assert t["best_validation_reward"] == max(h["validation_reward"] for h in t["validation_history"])
    assert t["best_validation_reward"] > t["tried_before"]["validation_reward_before"]
    steps = [e for e in trained.events if e["stage"] == "train" and "reward" in e]
    assert steps and {"answer_tokens", "same_score", "step", "steps"} <= set(steps[0])


def test_ft34_the_saved_model_gives_the_tested_answers(trained, work, capsys):
    rows = [json.loads(x) for x in (trained.folder / "test_answers.jsonl").read_text().splitlines()]
    assert set(rows[0]) == {"row", "question", "reference", "original", "original_with_examples", "start", "tuned"}
    chats = [[{"role": "system", "content": "yes"}, {"role": "user", "content": r["question"]}] for r in rows]
    assert finetune.load(trained.folder).answer(chats) == [r["tuned"] for r in rows]
    assert main(["finetune", "info", str(trained.folder)]) == 0
    assert "GRPO" in (out := capsys.readouterr().out) and "started:" in out and "word_overlap" in out
    again = finetune.load(trained.folder).evaluate(str(work / "orders.csv"), generate=16)
    assert again["scores"]["start"]["reward"] < again["scores"]["tuned"]["reward"]


def test_ft34_a_resumed_run_ends_the_same(trained, work, half_trained, monkeypatch):
    """Same data, seed and settings: the interrupted run must reach the same numbers (FT-27)."""
    import shutil

    from medley_waters.finetune import launch

    real, folder = launch._finish, work / "cut"
    monkeypatch.setattr(launch, "_finish", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        finetune.train(str(work / "orders.csv"), out=folder, start=str(half_trained.folder), epochs=2.0, adapter_only=True,
                       **GRPO)
    monkeypatch.setattr(launch, "_finish", real)
    steps = sorted((int(p.name.split("-")[1]) for p in (folder / "checkpoints").glob("checkpoint-*")))
    if len(steps) > 1:  # as if it had stopped before the last checkpoint
        shutil.rmtree(folder / "checkpoints" / f"checkpoint-{steps[-1]}")
    resumed = finetune.resume(folder)
    t, u = resumed.report["training"], trained.report["training"]
    assert t["resumed"] and t["tried_before"]["mean_reward"] == u["tried_before"]["mean_reward"]
    assert t["validation_history"] == u["validation_history"]
    assert resumed.report["comparison"]["scores"] == trained.report["comparison"]["scores"]


def test_ft34_training_that_only_harms_keeps_the_starting_model(work, half_trained, capsys):
    """A learning rate far too high breaks the model within a few updates."""
    model = finetune.train(str(work / "orders.csv"), out=work / "harm", start=str(half_trained.folder), epochs=0.5,
                           adapter_only=True, **{**GRPO, "lr": 0.05})
    t, c = model.report["training"], model.report["comparison"]
    before = t["tried_before"]["validation_reward_before"]
    assert max(h["validation_reward"] for h in t["validation_history"]) < before
    assert t["best_update"] == 0 and t["best_validation_reward"] == before
    assert c["scores"]["tuned"] == c["scores"]["start"] and "kept that model unchanged" in c["advice"]
    rows = [json.loads(x) for x in (model.folder / "test_answers.jsonl").read_text().splitlines()]
    assert all(r["tuned"] == r["start"] for r in rows)
    again = finetune.load(model.folder).evaluate(str(work / "orders.csv"), generate=16)  # from the saved adapter
    assert again["scores"]["start"]["reward"] == again["scores"]["tuned"]["reward"]
    assert main(["finetune", "info", str(model.folder)]) == 0
    assert "as it was before training" in capsys.readouterr().out


def test_ft34_a_time_budget_plans_fewer_updates(tmp_path):
    from medley_waters.finetune.hardware import Fit

    def job(max_hours, **more):
        s = Settings(method="grpo", reward="json", max_hours=max_hours, generate=10).validate()
        j = grpo.GrpoJob({"settings": s.to_dict(), "folder": str(tmp_path), "device": "cpu", "split": {}, "mode": "train",
                          "started": __import__("time").time(), **more})
        j.held, j.updates, j.batch, j.four_bit = {"valid": [0] * 10, "test": [0] * 10}, 300, 32, False
        j.fit = Fit(4, 8, None, 4.0)
        j.try_reward = lambda: {"seconds_per_answer": 0.5, "verdict": "ok"}
        j.eta = j.estimate()
        return j

    free, short = job(None), job(0.5)
    assert free.updates == 300 and free.eta == 300 * 20 + 40
    assert 80 < short.updates < 90 and short.eta < 1800
    (tmp_path / "fit.json").write_text(json.dumps(short.fit_record()))
    assert job(None, resume=True).updates == short.updates


def test_ft34_answers_per_update_are_shared_equally():
    assert grpo.answers_per_update(4, 8) == 32 and grpo.answers_per_update(4, 8, 2) == 32
    assert grpo.answers_per_update(1, 2, 4) == 4 and grpo.answers_per_update(4, 8, 3) == 48


@pytest.mark.skipif(sys.platform != "linux", reason="several GPUs are supported on Linux only")
def test_ft34_two_processes(work, half_trained, monkeypatch):
    from medley_waters.finetune import launch

    monkeypatch.setattr(launch, "_workers", lambda *a: 2)
    model = finetune.train(str(work / "orders.csv"), out=work / "pair", start=str(half_trained.folder), epochs=1.0,
                           adapter_only=True, **GRPO)
    r = model.report
    assert r["hardware"]["processes"] == 2 and r["training"]["answers_per_update"] == 32
    assert r["comparison"]["scores"]["tuned"]["reward"] > r["comparison"]["scores"]["start"]["reward"]


def test_ft34_questions_without_answers(work, tiny_model):
    """The reward alone says what is good: here, short answers that name a colour."""
    (work / "colour.py").write_text(
        "def score(answer, row):\n    words = answer.split()\n"
        "    return sum(w in ('red', 'blue', 'green') for w in words) / max(4, len(words))\n")
    asked = orders()[["question"]]
    with pytest.raises(FinetuneError, match="no answer column|which column holds the answer"):
        finetune.train(asked, model=tiny_model, **GRPO)
    model = finetune.train(asked, out=work / "colour", model=tiny_model, max_new_tokens=6, epochs=1.5, adapter_only=True,
                           rank=32, **{**GRPO, "reward": f"{work / 'colour.py'}:score", "lr": 0.005})
    c = model.report["comparison"]
    assert set(c["scores"]["tuned"]) == {"reward", "answer_words"} and list(c["scores"]) == ["original", "tuned"]
    assert c["verdict"]["original"] == "better"
    out = model.predict(asked.head(3))
    assert list(out.columns) == ["question", "completion"] and out["completion"].str.len().gt(0).all()


# ---- FT-35: a reward that went up for the wrong reason -------------------------------
def test_ft35_gaming_the_reward_is_called_out():
    examples = [example("a b c d e f", n=i) for i in range(40)]
    for i, e in enumerate(examples):
        e.messages[0]["content"] = f"q{i}"

    def contestant(reward, overlap, words):
        return {"loss": np.ones(40), "answers": ["x"] * 40, "scores": {
            "exact_match": np.zeros(40), "word_f1": np.full(40, overlap), "reward": np.full(40, reward),
            ev.LENGTH: np.full(40, words)}}

    c = ev.summarize({"original": contestant(0.2, 0.7, 10.0), "tuned": contestant(0.9, 0.3, 40.0)}, examples)
    assert c["verdict"] == {"original": "better"}
    assert "Careful: the reward went up while word overlap went down" in c["advice"]
    assert "from 10 to 40 words" in c["advice"]
    fine = ev.summarize({"original": contestant(0.2, 0.3, 10.0), "tuned": contestant(0.9, 0.7, 11.0)}, examples)
    assert "Careful" not in fine["advice"] and "words" not in fine["advice"]
    assert "keep the model you started from" in ev.advice({"start": "worse", "original": "better"})
    assert "keep that one" in ev.advice({"start": "no clear difference", "original": "better"})


# ---- FT-36: starting from a run --------------------------------------------------------
def test_ft36_the_test_stays_unseen():
    """Whatever the seed, no question the first run trained on or chose its best checkpoint
    with may become a test question of the second."""
    data = load_examples(orders()).examples
    first = split_examples(data, seed=0)
    seen = {part: [e.key() for e in first[part]] for part in ("train", "valid")}
    same = split_examples(data, seed=0, seen=seen)
    assert [e.index for e in same["test"]] == [e.index for e in first["test"]]
    other = split_examples(data, seed=5, seen=seen)
    assert {e.index for e in other["test"]} <= {e.index for e in first["test"]}
    assert not {e.key() for e in other["valid"]} & set(seen["train"])
    with pytest.raises(FinetuneError, match="too few are left"):
        split_examples(data, seed=1, seen={"train": [e.key() for e in data], "valid": []})


def test_ft36_what_a_run_takes_over(trained, half_trained, work, tiny_model):
    s = trained.report["settings"]
    assert s["model"] == tiny_model and s["rank"] == 32 and s["system"] == "yes"
    assert trained.report["data"]["test_questions_seen_by_start"] == 0
    known = json.loads((trained.folder / "questions.json").read_text())
    assert len(known["train"]) == 192 and len(known["valid"]) == 24
    data, start = str(work / "orders.csv"), str(half_trained.folder)
    for extra, why in (({"model": "a/b"}, "trained from"), ({"rank": 8}, "has LoRA rank 32")):
        with pytest.raises(FinetuneError, match=why):
            finetune.train(data, start=start, **{**GRPO, **extra})
    with pytest.raises(FinetuneError, match="No fine-tuned model"):
        finetune.train(data, start=str(work / "nothing"), **GRPO)


def test_ft36_sft_can_go_on_too_and_warns_about_seen_tests(half_trained, work):
    events = []
    orders().iloc[::8].to_csv(work / "own_test.csv", index=False)
    model = finetune.train(str(work / "orders.csv"), out=work / "more", start=str(half_trained.folder), lr=0.005, epochs=0.5,
                           batch_size=8, device="cpu", generate=16, eval_data=str(work / "own_test.csv"), adapter_only=True,
                           show=events.append)
    c = model.report["comparison"]
    assert c["primary_metric"] == "exact_match" and c["scores"]["tuned"]["loss"] < c["scores"]["start"]["loss"]
    assert any("test questions were already in the data" in e["message"] for e in events)


# ---- FT-31, P-10: agents ----------------------------------------------------------------
def test_p10_an_agent_may_use_built_in_rewards_only(work, half_trained, tmp_path):
    (work / "r.py").write_text("def score(answer, row):\n    return 1.0\n")
    code = {"data": "orders.csv", "method": "grpo", "reward": "json,r.py:score"}
    foreign = work / "foreign"
    foreign.mkdir()
    state = {"settings": {"reward": f"{work / 'r.py'}:score", "model": "a/b"}, "data": {"source": str(work / "orders.csv")}}
    (foreign / "run.json").write_text(json.dumps(state))
    ok = {"data": "orders.csv", "method": "grpo", "reward": "word_overlap", "start": str(half_trained.folder), "device": "cpu",
          "wait_seconds": 200}
    _, results = _mcp(work, [("finetune_train", code), ("finetune_check", code), ("finetune_train", {"resume": "foreign"}),
                             ("finetune_check", {**code, "reward": "nope"}), ("finetune_check", {**ok, "start": str(tmp_path)}),
                             ("finetune_check", ok)])
    for r, why in zip(results[:-1], ["--allow-code"] * 3 + ["takes exact_match", "outside the workspace"]):
        assert r.is_error and why in r.content[0].text
    job = results[-1].structured_content
    assert job["status"] == "succeeded" and job["result"]["training"]["tried_before"]["verdict"] == "ok", job
    outside = tmp_path / "r.py"
    outside.write_text("def score(answer, row):\n    return 1.0\n")
    _, (r,) = _mcp(work, [("finetune_check", {**code, "reward": f"{outside}:score"})], allow_code=True)
    assert r.is_error and "outside the workspace" in r.content[0].text
