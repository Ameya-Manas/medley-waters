"""Acceptance tests for the good prompt and the advice before fine-tuning (SPEC FT-42 to FT-47).
Offline and on the CPU, with a tiny random chat model."""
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
from medley_waters.finetune import FinetuneError, advice, recipe  # noqa: E402
from medley_waters.finetune.data import Example, load_examples, split_examples  # noqa: E402

_offline = pytest.fixture(scope="module", autouse=True)(tiny.no_embedding_model)


def pair(question, answer, i=0, system=None):
    head = [{"role": "system", "content": system}] if system else []
    return Example(head + [{"role": "user", "content": question}, {"role": "assistant", "content": answer}], {}, i)


# ---- FT-42: the good prompt ------------------------------------------------------------------
def test_ft42_the_form_of_the_answers():
    assert "one of these, and nothing else: no, yes." in recipe.form(["yes", "no"] * 10)
    assert recipe.labels_of([f"{i}" for i in range(20)]) is None                 # all different: no classes
    assert recipe.labels_of(["a b c d e f g h i j", "x"] * 20) is None           # sentences are no classes
    text = recipe.form([json.dumps({"team": "a", "code": str(i)}) for i in range(20)])
    assert "JSON" in text and "team, code" in text
    assert "a number" in recipe.form([str(i) for i in range(30)])
    assert "in the form and length of the examples" in recipe.form([f"Dear customer {i}" for i in range(30)])
    assert recipe.form([]) == ""


def test_ft42_the_most_similar_example_stands_next_to_the_question():
    pool = [pair("my card was stolen", "block"), pair("open an account", "new"), pair("card is stolen, help", "block")]
    r = recipe.Recipe(pool, "Name the case.", k=2)
    asked = pair("somebody has stolen my card", "?", system="Be brief.")
    out, = r.prompts([asked], lambda c: True)
    assert out[0] == {"role": "system", "content": "Be brief. Name the case."}
    assert [m["role"] for m in out[1:]] == ["user", "assistant", "user", "assistant", "user"]
    assert "stolen" in out[1]["content"] and out[3]["content"] == "my card was stolen"
    assert out[-1]["content"] == "somebody has stolen my card"
    short, = r.prompts([asked], lambda c: len(c) <= 4)                           # room for one example only
    assert [m["content"] for m in short[1:]] == ["my card was stolen", "block", asked.context[-1]["content"]]


def test_ft42_meaning_and_words_take_turns(monkeypatch):
    vectors = {"alpha beta": [1, 0], "gamma delta": [0, 1], "alpha gamma": [.7, .7], "q alpha": [0, 1]}

    def encoder(name=None):
        def encode(texts):
            return np.array([vectors[t] for t in texts], dtype="float32")

        encode.model = "tiny"
        return encode

    monkeypatch.setattr(recipe, "_encoder", encoder)
    s = recipe.Similar(["alpha beta", "gamma delta", "alpha gamma"])
    assert s.order(["q alpha"], 2)[0][0] == 1                                    # closest in meaning
    assert s.order(["q alpha"], 2)[0][1] in (0, 2)                               # shares a word


def test_ft42_a_prompt_can_be_saved_and_opened(tmp_path):
    ex = load_examples(orders()).examples
    r = recipe.Recipe(ex)
    again = recipe.Recipe.open(tmp_path / "p", r.save(tmp_path / "p"))
    asked = [pair("order 3 small blue lamp please", "?")]
    assert again.prompts(asked, lambda c: True) == r.prompts(asked, lambda c: True)


# ---- FT-43: what the examples look like, and what is held out -----------------------------------
def test_ft43_look():
    rows = [pair(f"mail {i}", "spam" if i % 3 else "ham", i) for i in range(60)] + [pair("mail 1", "ham", 60)]
    seen = advice.look(rows)
    assert seen["kind"] == "classes" and seen["labels"] == ["ham", "spam"] and seen["contradictions"] == 1
    text = advice.look([pair(f"the capital is city{i} indeed", f"city{i}", i) for i in range(30)])
    assert text["kind"] == "text" and text["answer_in_question"] == 1.0


def test_ft43_the_test_of_training_stays_locked():
    split = split_examples(load_examples(orders()).examples)
    parts = advice.hold_out(split["train"], split["valid"], 0)
    used = {e.index for part in parts.values() for e in part}
    assert not used & {e.index for e in split["test"]}
    groups = [{e.group() for e in part} for part in parts.values()]
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    assert len(parts["test"]) == pytest.approx(.25 * len(used), abs=1)


def test_ft44_without_a_language_model():
    rows = [pair(f"{w} thing number {i}", a, i) for i, (w, a) in enumerate([("round", "ball"), ("square", "box")] * 30)]
    r = recipe.Recipe(rows[10:])
    out = advice.plain_rivals(r, rows[10:], rows[:10])
    assert out["classifier"] == out["nearest"] == [e.answer for e in rows[:10]]
    assert out["common"] == ["ball"] * 10
    free = [pair(f"q {i}", f"answer {i}", i) for i in range(30)]
    assert "classifier" not in advice.plain_rivals(recipe.Recipe(free), free, free[:3])


# ---- FT-46: the verdict -----------------------------------------------------------------------------
def verdict(kind="text", seen=100, n=100, **right):
    """What the rules say when each way gets this part of n questions right."""
    judge = [pair(f"q {i}", f"a{i}", i) for i in range(n)]
    answers = {way: [f"a{i}" if i < share * n else "?" for i in range(n)] for way, share in {
        "common": 0, "echo": 0, "nearest": 0, "instruction": 0, **right}.items()}
    found = {"kind": kind, "different_answers": 5, "answer_words": 1, "question_words": 2}
    ran = {"examples": seen} if "trial" in right else {"skipped": "no time"}
    return advice.decide(advice.score_all(answers, judge, None, 0), found, ran, {"examples": 400, "seconds": 7200})


@pytest.mark.parametrize("ways, kind, choice", [
    ({"prompt": .3, "trial": .6}, "text", "finetune"),
    ({"prompt": .6, "trial": .4}, "text", "prompt"),
    ({"prompt": .6, "trial": .62}, "text", "prompt"),                                # close: the cheaper way
    ({"prompt": .6, "trial": .6, "classifier": .58}, "classes", "classifier"),
    ({"prompt": .6, "trial": .8, "classifier": .5}, "classes", "finetune"),
    ({"prompt": .5, "trial": .4, "nearest": .7}, "text", "prompt"),                  # a copy is no way for free text
    ({"prompt": .02, "trial": .05}, "text", "none"),
    ({"prompt": .4, "trial": .4, "classifier": .4, "common": .35}, "classes", "none"),
    ({"prompt": .6}, "text", "prompt"),
])
def test_ft46_the_cheapest_way_that_comes_close(ways, kind, choice):
    assert verdict(kind, **ways)["choice"] == choice


def test_ft46_the_reasons_say_what_is_open():
    assert "2 h" in " ".join(verdict(prompt=.6, trial=.6)["reasons"])                # a full training may get ahead
    assert "too few" in verdict(n=20, prompt=.3, trial=.9)["reasons"][0]
    assert "rag index" in verdict(prompt=0, trial=.05)["reasons"][0]
    assert "write the steps" in " ".join(verdict(prompt=0, trial=.05)["reasons"])
    assert "too hard for this small one" in " ".join(verdict(prompt=0, trial=.05, stronger=.6)["reasons"])
    assert verdict(prompt=.3, trial=.9)["sure"] and not verdict(prompt=.6, trial=.62)["sure"]
    assert "Without a trial" in verdict(prompt=.6)["advice"]


def test_ft46_long_answers_are_not_called_wrong_for_using_other_words():
    judge = [pair(f"where is parcel {i}", f"Hello and thanks for asking, your parcel {i} is on its way and " + "will be with you soon " * 4, i)
             for i in range(60)]
    found = {"kind": "text", "different_answers": 60, "answer_words": 32, "question_words": 4}
    style, other = "Hello and thanks for asking, we are sorry " * 3, "It is on its way and will be with you soon, we promise."

    def rules(nearest, prompt, trial):
        ways = {"common": style, "echo": "?", "nearest": nearest, "instruction": "?", "prompt": prompt, "trial": trial}
        scores = advice.score_all({k: [v] * 60 for k, v in ways.items()}, judge, None, 0)
        return scores["means"], advice.decide(scores, found, {"examples": 100}, {"examples": 400, "seconds": 7200})

    means, looked_up = rules(judge[0].answer, other, style)
    assert means["nearest"] > means["prompt"] > means["common"]
    assert looked_up["choice"] == "prompt" and "looks up" in looked_up["advice"]
    assert rules(style, style, style)[1]["choice"] == "none"
    for v in (looked_up, rules(style, style, style)[1], rules("?", style, judge[0].answer)[1]):
        assert not v["sure"] and "shared words say little" in " ".join(v["reasons"])


def test_ft46_style_without_facts():
    rows = [pair(f"who treats illness {i}", f"This illness is treated by doctor name{i} in the city of town{i}, " + "as our experts say " * 5, i)
            for i in range(90)]
    judge, train = rows[:40], rows[40:]
    style = [r.answer.replace(f"name{i}", "smith").replace(f"town{i}", "paris") for i, r in enumerate(judge)]
    learned, right = advice.particulars(style, judge, train), advice.particulars([r.answer for r in judge], judge, train)
    assert learned == {"in_an_answer": 2, "right": 0} and right["right"] == 1

    ways = {"common": ["?"] * 40, "echo": ["?"] * 40, "nearest": ["?"] * 40, "prompt": ["by a doctor"] * 40, "instruction": ["?"] * 40, "trial": style}
    scores = advice.score_all(ways, judge, None, 0)
    scores["metric"] = "word_f1"
    found = {"kind": "text", "different_answers": 90, "answer_words": 32, "question_words": 4}
    for facts, says in ((learned, "Fine-tune only if"), (right, "worth it")):
        v = advice.decide(scores, found, {"examples": 50, "particulars": facts}, {"examples": 90, "seconds": 600})
        assert v["choice"] == "finetune" and says in v["advice"] and not v["sure"]
    v = advice.decide(scores, {**found, "question_words": 90}, {"examples": 50, "particulars": learned}, {"examples": 90, "seconds": 600})
    assert "worth it" in v["advice"]                                                 # a text to sum up brings the facts itself


def test_ft46_model_and_machine():
    note = advice.hardware_note
    assert "Qwen3.5-4B" in note("Qwen/Qwen3.5-2B", 15, 600) and "Qwen3.5-9B" in note("Qwen/Qwen3.5-2B", 24, 600)
    assert note("Qwen/Qwen3.5-4B", 15, 600) is None and note("somebody/else", 24, 600) is None
    assert "Kaggle" in note("Qwen/Qwen3.5-0.8B", None, 9000) and note("Qwen/Qwen3.5-0.8B", None, 900) is None


# ---- FT-43 to FT-47: the whole path ----------------------------------------------------------------
class Oracle:
    """A stronger model that is always right."""
    name, provider, model = "oracle", "ollama", "oracle"

    def generate(self, system, messages, max_tokens=0):
        words = messages[-1]["content"].split()
        assert "in the form" in system or "exactly one" in system
        return type("Reply", (), {"text": f" {words[3]} | {words[4]}\n"})()


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("advice")
    orders().to_csv(d / "orders.csv", index=False)
    return d


@pytest.fixture(scope="module")
def advised(work):
    events = []
    r = finetune.advise(str(work / "orders.csv"), out=work / "advice", llm=Oracle(), show=events.append,
                        model=tiny.build_chat(work), lr=.005, rank=32, batch_size=8, epochs=6.0, device="cpu", max_hours=.2)
    return r, events


def test_ft44_everybody_answers_the_same_questions(advised, work):
    r, events = advised
    rows = [json.loads(x) for x in (work / "advice" / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == r["questions"] >= 30
    assert {"common", "echo", "nearest", "classifier", "instruction", "prompt", "trial"} <= set(r["scores"]) and r["scores"]["stronger"] == 1.0
    assert all({"question", "reference", "prompt", "trial"} <= set(row) for row in rows)
    table = orders()
    assert all(table["question"][row["row"]] == row["question"] for row in rows)
    locked = {e.index for e in split_examples(load_examples(orders()).examples)["test"]}
    assert not locked & {row["row"] for row in rows}
    assert r["trial"]["examples"] <= 200 and r["full_training"]["examples"] == 192
    assert [e["stage"] for e in events][-1] == "evaluate"


def test_ft47_what_an_advice_leaves_behind(advised, work, capsys):
    r, _ = advised
    assert {p.name for p in (work / "advice").iterdir()} == {"advice.json", "answers.jsonl", "progress.jsonl", "prompt"}
    text = advice.describe(r)
    assert "Advice:" in text and "a plain classifier" in text and "oracle with the same good prompt" in text
    if r["choice"] == "classifier":
        assert r["command"] == ["train", str(work / "orders.csv"), "--target", "answer"]
    with pytest.raises(FinetuneError, match="already holds"):
        finetune.advise(str(work / "orders.csv"), out=work / "advice", model=tiny.build_chat(work), device="cpu")


def test_ft42_the_prompt_answers_like_a_model(advised, work, capsys):
    r, _ = advised
    model = finetune.load(r["prompt"])
    out = model.predict(orders().drop(columns="answer").head(3), device="cpu")
    assert list(out.columns) == ["sku", "question", "answer"] and out["answer"].notna().all()
    assert main(["finetune", "info", r["prompt"]]) == 0
    assert "not tuned" in capsys.readouterr().out
    with pytest.raises(FinetuneError, match="no tuned model"):
        model.evaluate(orders())
    for option in ("start", "teacher"):
        with pytest.raises(FinetuneError, match="holds a prompt"):
            finetune.train(orders(), out=work / option, method="distill" if option == "teacher" else "sft", device="cpu",
                           **{option: r["prompt"]})


def test_ft44_corrections_are_judged_by_their_changes():
    asked, wanted = "he go to school every day , yes", "he goes to school every day , yes"
    assert advice.right_changes(asked, wanted, wanted) == 1.0
    assert advice.right_changes(asked, asked, wanted) == 0.0                     # nothing corrected
    assert advice.right_changes(asked, "he goes to a school every day , yes", wanted) == pytest.approx(2 / 3)
    assert advice.right_changes(asked, asked, asked) == 1.0
    judge = [pair(f"{asked} {i}", f"{wanted} {i}", i) for i in range(12)]
    s = advice.score_all({"echo": [e.context[-1]["content"] for e in judge]}, judge, None, 0)
    good = [json.dumps({"team": "a", "code": str(i)}) for i in range(12)]
    asks = [pair(f"q {i}", a, i) for i, a in enumerate(good)]
    close = [json.dumps({"team": "a", "code": "x"})] * 12
    assert advice.score_all({"prompt": close}, asks, None, 0)["metric"] == "json"
    assert advice.score_all({"prompt": close, "trial": good[:6] + close[6:]}, asks, None, 0)["metric"] == "exact_match"
    assert s["metric"] == "right_changes" and s["means"]["echo"] == 0.0 and s["all"]["echo"]["word_f1"] > .8


def test_ft47_an_assistant_gets_the_advice(work):
    tiny.build_chat(work)
    args = {"data": "orders.csv", "llm": str(work / "tiny-chat"), "device": "cpu", "trial": False, "out": "for-agent",
            "system": "Name the colour and the item.", "wait_seconds": 240}
    tools, (asked, refused, answers) = _mcp(work, [
        ("finetune_advise", args), ("finetune_advise", {"data": "orders.csv", "metric": "m.py:score"}),
        ("finetune_predict", {"model": "for-agent/prompt", "questions": ["order 3 small red lamp"], "wait_seconds": 200})])
    job = asked.structured_content
    assert job["status"] == "succeeded", job
    r = job["result"]
    assert r["choice"] == "classifier" and r["command"][:1] == ["train"] and "skipped" in r["trial"]
    assert not tools["finetune_advise"].annotations.read_only_hint
    assert refused.is_error and "--allow-code" in refused.content[0].text
    assert not answers.is_error, answers.content[0].text
    assert answers.structured_content["status"] == "succeeded", answers.structured_content
