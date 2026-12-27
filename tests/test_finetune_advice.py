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
from test_finetune import orders  # noqa: E402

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
