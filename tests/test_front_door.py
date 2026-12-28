"""Acceptance tests for the front door of ``mw agent`` (SPEC AG-15 to AG-21)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medley_waters import agent, cli
from medley_waters.agent.door import MULTILINGUAL, in_words, is_english, kind_from_words, number_in
from medley_waters.agent.kinds import look_at_table
from medley_waters.agent_cli import ENDS_IN, one_word, options_of

MAIN = cli.main                    # the tests replace it
SENTENCE = "the parcel came late and nobody at the shop could say when it would be sent again"
HINDI = "यह एक लंबा पाठ है जो बताता है कि पैसे वापस आने में कितने दिन लगते हैं और किससे पूछना चाहिए। " * 5


class Said:
    """A language model with a prepared reply."""

    name = provider = "said"
    model = "said"

    def __init__(self, reply, provider="said"):
        self.reply, self.provider, self.prompts = reply, provider, []

    def generate(self, system, messages, **_):
        self.prompts.append(messages[-1]["content"])
        return type("Reply", (), {"text": json.dumps(self.reply)})()


def purchases(n=2_000):
    r = np.random.default_rng(0)
    user = r.integers(0, 60, n)
    return pd.DataFrame({"customer_id": user, "product_id": (user % 4) * 10 + r.integers(0, 10, n),
                         "bought_at": (pd.Timestamp("2026-01-01") + pd.to_timedelta(r.integers(0, 200, n), "D")).astype(str)})


def houses(n=300):
    r = np.random.default_rng(0)
    return pd.DataFrame({"size": r.normal(100, 30, n).round(), "rooms": r.integers(1, 7, n),
                         "town": r.choice(list("ABC"), n), "price": r.normal(300, 90, n).round()})


def pairs(n=60, question="question", answer="answer"):
    return pd.DataFrame({question: [f"what does part number {i} of the big machine do" for i in range(n)],
                         answer: [f"part {i} moves the belt, {SENTENCE}" for i in range(n)]})


def documents(folder, text=SENTENCE, n=3):
    folder.mkdir()
    for i in range(n):
        (folder / f"doc{i}.md").write_text(f"{text}. " * 6 + str(i), encoding="utf-8")
    return folder


# ---- AG-15 what the data is good for -------------------------------------------------------------
@pytest.mark.parametrize("df, kind, sure", [
    (houses(), "train", True),
    (purchases(), "recommend", True),
    (pairs(), "finetune", False),                                   # also a collection to look things up in
    (pd.DataFrame({"messages": [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ho"}]] * 30}),
     "finetune", True),
    (pd.DataFrame({"title": [f"t{i}" for i in range(30)], "body": [f"{i} {SENTENCE}" * 6 for i in range(30)]}), "rag", False),
    (pd.DataFrame({"text": [f"{i} {SENTENCE}" for i in range(60)], "label": ["good", "bad"] * 30}), "train", True),
    # names nobody has thought of: two columns of ids that come back are a reason to ask
    (purchases().rename(columns={"customer_id": "shopper_key", "product_id": "sku_code"}).assign(shelf=1), "recommend", False),
])
def test_ag15_recognises_the_kind(df, kind, sure):
    guesses, is_sure = look_at_table(df)
    assert (guesses[0].kind, is_sure) == (kind, sure), guesses


def test_ag15_folders(tmp_path):
    assert agent.look(documents(tmp_path / "docs")).kind == "rag"
    shop = tmp_path / "shop"
    shop.mkdir()
    purchases().to_csv(shop / "orders.csv", index=False)
    pd.DataFrame({"product_id": range(40), "title": [f"thing {i}" for i in range(40)]}).to_csv(shop / "products.csv", index=False)
    found = agent.look(shop)
    s = found.guess("recommend").settings
    assert found.sure and s["items"].endswith("products.csv") and found.data.endswith("orders.csv")
    assert (s["user_col"], s["item_col"], s["time_col"]) == ("customer_id", "product_id", "bought_at")

    contest = tmp_path / "contest"
    contest.mkdir()
    houses().to_csv(contest / "train.csv", index=False)
    houses().drop(columns="price").to_csv(contest / "test.csv", index=False)
    found = agent.look(contest)
    assert found.kind == "train" and found.data.endswith("train.csv")
    assert found.guess("train").settings == {"target": "price"}     # the column that the test file lacks


def test_ag15_parts_of_a_database_are_not_joined_in_silence(tmp_path):
    pd.DataFrame({"customer_id": range(200), "age": range(200)}).to_csv(tmp_path / "customers.csv", index=False)
    pd.DataFrame({"customer_id": np.arange(100), "amount": np.random.default_rng(0).normal(size=100)}).to_csv(
        tmp_path / "payments.csv", index=False)
    found = agent.look(tmp_path)
    assert not found.sure and any("join them" in n for n in found.notes)


def test_ag15_unreadable_files_are_named(tmp_path):
    houses().to_csv(tmp_path / "good.csv", index=False)
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n1,2,3,4\n")
    assert any("bad.csv could not be read" in n for n in agent.look(tmp_path).notes)
    with pytest.raises(ValueError, match="Nothing to work with"):
        agent.look(documents(tmp_path / "none", n=0))


# ---- AG-16 the conversation ------------------------------------------------------------------------
def test_ag16_asks_what_to_build_and_offers_all_four(tmp_path):
    pairs().to_csv(tmp_path / "qa.csv", index=False)
    door = agent.FrontDoor(agent.look(tmp_path / "qa.csv"))
    question = door.question()
    assert "What shall I build?" in question and {v for v, _ in door.current.options} == set(agent.KINDS)
    assert "number from 1 to 4" in door.answer("hmm")
    door.answer("fine-tune a model")
    assert door.kind == "finetune"
    door.question()
    assert "number from 1 to 2" in door.answer("what is a style?") and not door.answers
    assert "looking them up" in door.answer("facts").lower() and door.kind == "rag"  # facts are looked up, not learnt


def test_ag16_recommend_questions_become_flags(tmp_path):
    df = purchases()
    df.to_csv(tmp_path / "orders.csv", index=False)
    door = agent.FrontDoor(agent.look(tmp_path / "orders.csv"))
    for reply in ("yes", "2", "some", "five"):                      # repeats, moment, k (first not a number)
        assert door.question()
        said = door.answer(reply)
        assert (said.startswith("Please give a number")) == (reply == "some")
    assert door.question() is None
    command = " ".join(door.commands()[0])
    for part in ("--user-col customer_id", "--item-col product_id", "--time-col bought_at", "--repeats on",
                 "--split last", "-k 5 --metric ndcg@5"):
        assert part in command

    rated = agent.look(tmp_path / "orders.csv").data
    df.assign(rating=np.random.default_rng(0).integers(1, 6, len(df))).to_csv(rated, index=False)
    door = agent.FrontDoor(agent.look(rated))
    assert "From which rating on" in door.question()                # ratings: no question about repeats
    door.answer("")
    while door.question():
        door.answer("")
    assert "--positive-threshold 4" in " ".join(door.commands()[0]) and "--repeats" not in door.commands()[0]


def shop(path):
    """Enough customers for a study."""
    many = purchases(4_000)
    many["customer_id"] = np.random.default_rng(1).integers(0, 300, len(many))
    many.to_csv(path, index=False)


def test_u35_the_study_is_offered_when_the_events_allow_it(tmp_path):
    shop(tmp_path / "orders.csv")

    def talk(*replies):
        door = agent.FrontDoor(agent.look(tmp_path / "orders.csv"))
        for reply in replies:
            assert door.question()
            door.answer(reply)
        while door.question():
            door.answer("")
        return door

    door = talk()
    assert door.commands()[0][:2] == ["recommend", "study"] and "Lock the latest fifth" in door.plan()
    door = talk("", "", "no")                                       # repeats, moment, the study
    assert door.commands()[0][:2] == ["recommend", "train"] and "Test on the latest events" in door.plan()
    door = talk("", "last")                                         # the very next step: the study has no such test
    assert door.commands()[0][:2] == ["recommend", "train"] and "study" not in door.answers
    purchases().to_csv(tmp_path / "orders.csv", index=False)        # 60 customers are too few
    assert talk().commands()[0][:2] == ["recommend", "train"]


def test_ag16_language_and_privacy(tmp_path):
    found = agent.look(documents(tmp_path / "hindi", HINDI))
    online = Said({}, provider="anthropic")
    door = agent.FrontDoor(found, online)
    assert "do not look English" in door.question()
    door.answer("yes")
    assert set(MULTILINGUAL) <= set(door.commands()[0])
    assert "online service" in door.question()
    door.answer("")                                                 # Enter: nothing is sent
    assert "--local-only" in door.ask_command("q")
    door.answers["online"] = True
    assert "--local-only" not in door.ask_command("q")
    assert agent.FrontDoor(agent.look(documents(tmp_path / "english"))).question() is None
    assert is_english(SENTENCE * 5) and not is_english(HINDI)
    assert not is_english("el dinero vuelve a la tarjeta en catorce días y nadie sabe cuándo se envía otra vez " * 5)


def test_q50_the_study_of_document_search_is_offered(tmp_path):
    docs = documents(tmp_path / "manuals", SENTENCE * 400)
    door = agent.FrontDoor(agent.look(docs))
    assert "which setup finds the most" in door.question() and "1. no, use the usual setup" in door.question()
    assert "cannot use that file" in door.answer(str(tmp_path / "missing.csv")) and door.question()
    (tmp_path / "real.csv").write_text("question,quote\nHow?,So.\nWhy?,Because.\n", encoding="utf-8")
    assert door.answer(str(tmp_path / "real.csv")) == "Good: 2 questions." and door.question() is None
    (command,) = door.commands()
    assert command[:3] == ["rag", "study", str(docs)] and command[-2:] == ["--llm", "none"]
    assert command[command.index("--questions") + 1] == str(tmp_path / "real.csv")
    assert "real.csv" in door.plan() and "locked" in door.plan() and "Nothing leaves this computer" in door.plan()
    folder = command[command.index("-o") + 1]
    assert str(Path(folder) / "index") in door.ask_command("What?")      # questions go to the index of the study

    llm = Said({})                                                            # it can write the questions itself
    door = agent.FrontDoor(agent.look(docs), llm, llm_name="ollama:some")
    assert f"questions that {llm.name} writes" in door.question()
    door.answer("yes")
    assert door.commands()[0][-2:] == ["--llm", "ollama:some"] and "--questions" not in door.commands()[0]
    door = agent.FrontDoor(agent.look(docs), llm)
    door.question(), door.answer("")                                          # Enter: the usual setup
    assert door.commands()[0][:2] == ["rag", "index"] and door.question() is None
    offered = agent.FrontDoor(agent.look(docs)).for_tools()
    assert "rag_study" in offered["then"]


def test_ag16_a_model_only_picks_an_option(tmp_path):
    pairs().to_csv(tmp_path / "qa.csv", index=False)
    llm = Said({"say": "Then I would look them up.", "option": 2})
    door = agent.FrontDoor(agent.look(tmp_path / "qa.csv"), llm)
    door.question()
    door.answer("I want my staff to get help from it")
    assert door.kind == door.look.options()[1].kind and "THE PERSON'S REPLY" in llm.prompts[0]
    for bad in (7, "2", True, None):                                # only a number that is on the list
        door = agent.FrontDoor(door.look, Said({"option": bad, "say": ""}))
        door.question()
        assert "number from 1 to 4" in door.answer("whatever suits") and door.kind is None
    broken = Said({})
    broken.generate = lambda *_, **__: 1 / 0
    door = agent.FrontDoor(door.look, broken)
    door.question()
    assert "did not reply" in door.answer("whatever suits") and door.answer("1").startswith("Good")
    door = agent.FrontDoor(door.look, Said({"option": 1, "say": "It depends."}))
    door.question()
    assert door.answer("which one is best?") == "It depends." and door.kind is None  # a question is no choice


def test_ag16_numbers_are_read_by_code(tmp_path):
    for text, number in (("3.5", 3.5), ("about 5 of them", 5), ("three and a half", 3.5), ("a handful, say six", 6),
                         ("3 or 4", None), ("many", None)):
        assert number_in(text) == number
    df = purchases()
    df.assign(rating=np.random.default_rng(0).integers(1, 6, len(df))).to_csv(tmp_path / "r.csv", index=False)
    llm = Said({"say": "It is where liking begins.", "option": 4})   # in a trial a model made numbers up
    door = agent.FrontDoor(agent.look(tmp_path / "r.csv"), llm)
    door.question()
    assert "give a number" in door.answer("above average") and not llm.prompts
    assert door.answer("what does that mean?") == "It is where liking begins." and not door.answers
    door.answer("you decide")
    assert door.answers == {"threshold": 4.0}


def test_ag16_goal_words(tmp_path):
    assert kind_from_words("recommend films to my users") == "recommend"
    assert kind_from_words("predict which customers leave") == "train"
    assert kind_from_words("train") == "train"
    assert kind_from_words("predict what to recommend") is None and kind_from_words("") is None
    houses().to_csv(tmp_path / "h.csv", index=False)
    found = agent.look(tmp_path / "h.csv")
    assert agent.FrontDoor(found, goal="estimate the price before the visit").kind == "train"
    assert agent.FrontDoor(found, goal="recommend films").kind is None   # words and data disagree: ask
    assert agent.FrontDoor(found, kind="rag", goal="predict it").kind == "rag"


# ---- AG-17 what cannot work is said before anything starts -------------------------------------------
@pytest.mark.parametrize("df, kind, says", [
    (pairs(8), "finetune", "only 8 examples"),
    (pairs(40).drop(columns="answer"), "finetune", "no answers to learn from"),
    (pd.DataFrame({"question": pairs()["question"], "answers": [["a", "b"]] * 60}), "finetune", "are lists"),
    (houses()[["town"]], "recommend", "no two columns"),
])
def test_ag17_problems(tmp_path, df, kind, says):
    df.to_json(tmp_path / "d.jsonl", orient="records", lines=True)
    door = agent.FrontDoor(agent.look(tmp_path / "d.jsonl"), kind=kind)
    assert says in door.problem()
    assert door.question() is None
    door.reconsider()
    assert "What shall I build?" in door.question()


def test_ag17_wrong_files(tmp_path):
    pairs().to_parquet(tmp_path / "t.parquet")
    assert "Save the table as CSV" in agent.FrontDoor(agent.look(tmp_path / "t.parquet"), kind="rag").problem()
    documents(tmp_path / "both")
    pairs().to_parquet(tmp_path / "both" / "t.parquet")             # there are documents beside it
    assert agent.FrontDoor(agent.look(tmp_path / "both"), kind="rag").problem() is None
    assert "These are documents" in agent.FrontDoor(agent.look(documents(tmp_path / "d")), kind="train").problem()


# ---- AG-18 it ends in ordinary commands ----------------------------------------------------------------
def run(monkeypatch, *argv, replies=None):
    """``mw agent`` with every other command recorded instead of run."""
    ran = []
    monkeypatch.setattr(cli, "main", lambda a: ran.append(a) or cli.build_parser().parse_args(one_word(a)) and (
        print("{}") if "--json" in a else None) or 0)
    if replies is not None:
        said = iter(replies)
        monkeypatch.setattr("medley_waters.agent_cli._interactive", lambda args: True)
        monkeypatch.setattr("builtins.input", lambda prompt="": next(said))
    return MAIN(["agent", *map(str, argv), "--llm", "none"]), ran


def test_ag18_yes_runs_the_plain_command(tmp_path, monkeypatch, capsys):
    purchases().to_csv(tmp_path / "orders.csv", index=False)
    code, ran = run(monkeypatch, tmp_path / "orders.csv", "--json", "--seed", "3", "-o", tmp_path / "out")
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and ran[0][:2] == ["recommend", "train"] and "--json" in ran[0]
    assert out["kind"] == "recommend" and out["steps"][0]["command"].startswith("mw recommend train")
    assert ran[0][ran[0].index("--seed") + 1] == "3"


def test_ag18_unsure_and_nobody_to_ask(tmp_path, monkeypatch, capsys):
    pairs().to_csv(tmp_path / "qa.csv", index=False)
    code, ran = run(monkeypatch, tmp_path / "qa.csv", "--yes")
    err = capsys.readouterr().err
    assert code == 1 and not ran and "mw agent WORD" in err and "finetune: teach" in err
    monkeypatch.chdir(tmp_path)
    advises(monkeypatch, ["train", "qa.csv", "--target", "answer"])
    code, ran = run(monkeypatch, tmp_path / "qa.csv", "--yes", "--kind", "finetune", "--llm", "none")
    assert code == 0 and [c[:2] for c in ran] == [["finetune", "advise"], ["train", "qa.csv"]]


def test_ag18_a_conversation_to_the_end(tmp_path, monkeypatch, capsys):
    docs = documents(tmp_path / "docs")
    monkeypatch.chdir(tmp_path)
    code, ran = run(monkeypatch, docs, "--metric", "mae", replies=["maybe", "yes", "where is my parcel?", ""])
    out = capsys.readouterr().out
    assert code == 0 and ran[0][:2] == ["rag", "index"]
    assert ran[1][:3] == ["rag", "ask", "where is my parcel?"] and ran[1][-2:] == ["--llm", "extractive"]
    assert in_words(ran[0]) in out                                 # anyone can run it by hand
    assert "Please answer yes, no" in out and "Not used here" in out and "--metric" in out


def test_ag18_training_a_language_model_asks_twice(tmp_path, monkeypatch, capsys):
    pairs(question="customer_wrote", answer="we_replied").to_csv(tmp_path / "mail.csv", index=False)
    code, ran = run(monkeypatch, tmp_path / "mail.csv", "--kind", "finetune", replies=["a style", "1", "Reply to the customer?", "no", "yes", "no"])
    assert code == 0 and [c[1] for c in ran] == ["check"]
    assert ran[0][3:] == ["--prompt-col", "customer_wrote", "--answer-col", "we_replied", "--system", "Reply to the customer?"]


def advises(monkeypatch, command):
    """`mw finetune advise` has run and its advice names this command."""
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: json.dumps({"command": command}) if
                        self.name == "advice.json" else real(self, *a, **k))


def test_ag20_advice_before_training(tmp_path, monkeypatch, capsys):
    pairs().to_csv(tmp_path / "qa.csv", index=False)
    monkeypatch.chdir(tmp_path)
    advises(monkeypatch, ["finetune", "train", "qa.csv"])
    code, ran = run(monkeypatch, tmp_path / "qa.csv", "--kind", "finetune", "--llm", "none", replies=["", "", "", "yes", "no"])
    out = capsys.readouterr().out
    assert code == 0 and [c[1] for c in ran] == ["advise"] and "Shall I go on with mw finetune train qa.csv" in out
    advises(monkeypatch, None)                                                  # the prompt is enough: nothing left to run
    code, ran = run(monkeypatch, tmp_path / "qa.csv", "--kind", "finetune", "--llm", "none", replies=["", "", "", "yes"])
    assert code == 0 and [c[1] for c in ran] == ["advise"]


@pytest.mark.parametrize("provider, usual", [("ollama", True), ("anthropic", False)])
def test_ag20_a_stronger_model_answers_only_after_a_yes(tmp_path, provider, usual):
    pairs().to_csv(tmp_path / "qa.csv", index=False)
    door = agent.FrontDoor(agent.look(tmp_path / "qa.csv"), Said({}, provider), kind="finetune", llm_name=provider)
    for _ in range(3):
        door.question()
        door.answer("")
    assert ("sent there" in door.question()) is not usual and door.current.default is usual
    door.answer("yes")
    assert door.question() is None and door.commands()[0][3:5] == ["--llm", provider]
    door.answers["stronger"] = False
    assert "--llm" not in door.commands()[0]


def test_ag18_a_table_goes_on_to_its_own_conversation(tmp_path, monkeypatch, capsys):
    contest = tmp_path / "contest"
    contest.mkdir()
    houses().to_csv(contest / "train.csv", index=False)
    houses().drop(columns="price").to_csv(contest / "test.csv", index=False)
    code, _ = run(monkeypatch, contest, replies=["", "", "", *["no"] * 4])
    out = capsys.readouterr().out
    assert code == 0 and "Press Enter for price" in out and "Predict price (regression)" in out
    assert "Nothing was started" in out
    code, _ = run(monkeypatch, contest, "--target", "price", "--kind", "rag")
    assert code == 1 and "--target is for predicting" in capsys.readouterr().err


# ---- AG-21 mw agent WORD DATA ------------------------------------------------------------------------------
def parsed(command):
    """What the plain command makes of its options."""
    known = vars(cli.build_parser().parse_args(command))
    return {k: v for k, v in known.items() if k not in ("func", "command")}


def test_ag21_recommend_ends_in_the_study_with_all_options(tmp_path, monkeypatch, capsys):
    shop(tmp_path / "orders.csv")
    typed = ["--metric", "recall@5", "-k", "5", "--repeats", "on", "--try", '[["als", {"factors": 8}]]', "--max-hours", "0.5", "--quiet"]
    code, ran = run(monkeypatch, "recommend", tmp_path / "orders.csv", "--yes", "--seed", "3", *typed)
    assert code == 0 and [c[:2] for c in ran] == [["recommend", "study"]]
    by_hand = parsed(["recommend", "study", str(tmp_path / "orders.csv"), "--seed", "3", "--user-col", "customer_id", "--item-col",
                      "product_id", "--time-col", parsed(ran[0])["time_col"], *typed])
    assert parsed(ran[0]) == by_hand and "This is the plan" in capsys.readouterr().out
    code, ran = run(monkeypatch, "recommend", tmp_path / "orders.csv", "--yes", "--user-col", "buyer")
    assert code == 1 and not ran and "There is no column buyer" in capsys.readouterr().err
    purchases().to_csv(tmp_path / "orders.csv", index=False)                                             # too few customers
    code, ran = run(monkeypatch, "recommend", tmp_path / "orders.csv", "--yes")
    assert ran[0][:2] == ["recommend", "train"] and "No events can be locked away for a last check: only" in capsys.readouterr().out

    shop(tmp_path / "orders.csv")
    code, ran = run(monkeypatch, "recommend", tmp_path / "orders.csv", *typed, replies=["", "yes"])      # only when it is used is open
    out = capsys.readouterr().out
    assert code == 0 and ran[0][:2] == ["recommend", "study"] and "How many will" not in out and "locked away" not in out
    code, ran = run(monkeypatch, "recommend", tmp_path / "orders.csv", *typed, replies=["2", "yes"])      # the next step: no study
    assert ran[0][:2] == ["recommend", "train"] and "Not used here: --try, --max-hours" in capsys.readouterr().out
    assert parsed(ran[0])["k"] == 5 and parsed(ran[0])["split"] == "last"


def test_ag21_rag_ends_in_the_study_with_questions(tmp_path, monkeypatch, capsys):
    docs, asked = documents(tmp_path / "docs"), tmp_path / "real.csv"
    pd.DataFrame({"question": ["Where is it?"] * 3, "answer": ["here"] * 3}).to_csv(asked, index=False)
    monkeypatch.chdir(tmp_path)
    code, ran = run(monkeypatch, "rag", docs, "--yes", "--questions", asked, "--embedder", "a", "--embedder", "b", "--languages", "many")
    assert code == 0 and ran[0][:3] == ["rag", "study", str(docs)]
    p = parsed(ran[0])
    assert p["questions"] == str(asked) and p["embedder"] == ["a", "b"] and p["languages"] == "many" and p["llm"] == "none"
    code, ran = run(monkeypatch, "rag", docs, "--yes", "--read", "900")                                 # nobody to write questions
    assert ran[0][:2] == ["rag", "index"] and "Not used here: --read" in capsys.readouterr().out
    code, ran = run(monkeypatch, "rag", docs, "--yes", "--questions", tmp_path / "none.csv")
    assert code == 1 and not ran and "I cannot use" in capsys.readouterr().err


def test_ag21_finetune_ends_in_the_advice(tmp_path, monkeypatch, capsys):
    pairs().to_csv(tmp_path / "qa.csv", index=False)
    monkeypatch.chdir(tmp_path)
    advises(monkeypatch, None)
    typed = ["--model", "some/model", "--system", "Be brief.", "--no-trial", "--lr", "0.001"]
    code, ran = run(monkeypatch, "finetune", "qa.csv", "--yes", *typed)
    assert code == 0 and len(ran) == 1 and ran[0][:3] == ["finetune", "advise", "qa.csv"]
    p = parsed(ran[0])
    assert (p["model"], p["system"], p["no_trial"], p["lr"], p["prompt_col"]) == ("some/model", "Be brief.", True, .001, None)
    code, ran = run(monkeypatch, "finetune", "qa.csv", *typed, replies=["", "yes"])                      # skill or facts, then the plan
    assert code == 0 and ran[0][:2] == ["finetune", "advise"] and "In one sentence" not in capsys.readouterr().out
    code, ran = run(monkeypatch, "finetune", "qa.csv", *typed, replies=["2", "yes", ""])                 # facts: look them up instead
    assert ran[0][:2] == ["rag", "index"] and "Not used here: --model" in capsys.readouterr().out


@pytest.mark.parametrize("name, share", [("anthropic", True), ("auto", False)])
def test_ag21_an_online_model_that_was_named_may_see_texts(tmp_path, name, share):
    pairs().to_csv(tmp_path / "qa.csv", index=False)
    door = agent.FrontDoor(agent.look(tmp_path / "qa.csv"), Said({}, "anthropic"), kind="finetune", llm_name=name, given={})
    while door.question():
        said = door.current.text
        door.answer("")
    assert "sent there" in said and ("--llm" in door.commands()[0]) is share


def test_ag21_train_and_a_change_of_mind(tmp_path, monkeypatch, capsys):
    contest = tmp_path / "contest"
    contest.mkdir()
    houses().to_csv(contest / "train.csv", index=False)
    code, _ = run(monkeypatch, "train", contest / "train.csv", "--target", "price", replies=[*[""] * 3, *["no"] * 4])
    assert code == 0 and "Predict price (regression)" in capsys.readouterr().out
    purchases().to_csv(tmp_path / "orders.csv", index=False)
    code, ran = run(monkeypatch, "recommend", tmp_path / "orders.csv", "--seed", "4", replies=["", "", "", "train"])
    assert code == 0 and ran == [["agent", "train", str(tmp_path / "orders.csv"), "--llm", "none", "--seed", "4"]]


def test_ag21_the_word_and_a_folder_of_that_name(tmp_path, monkeypatch, capsys):
    assert one_word(["--debug", "agent", "rag", "docs"]) == ["--debug", "agent rag", "docs"]
    assert one_word(["agent", "docs", "--kind", "rag"]) == ["agent", "docs", "--kind", "rag"]
    assert one_word(["rag", "ask", "agent"]) == ["rag", "ask", "agent"]
    monkeypatch.chdir(tmp_path)
    documents(tmp_path / "rag")
    code, ran = run(monkeypatch, "rag", "--yes")
    assert code == 1 and "mw agent ./rag" in capsys.readouterr().err
    code, ran = run(monkeypatch, "./rag", "--yes")
    assert code == 0 and ran[0][:2] == ["rag", "index"]


def test_ag21_old_commands_and_the_new_ones_know_the_same_options():
    for kind, (word, _) in ENDS_IN.items():
        old, new = options_of([kind, word]), {s for a in cli.build_parser()._actions if a.dest == "command"
                                              for x in a.choices[f"agent {kind}"]._actions for s in x.option_strings}
        assert old <= new, old - new


def test_ag18_commands_can_be_pasted():
    assert in_words(["rag", "ask", "where is it?", "--index", "my docs"]) == 'mw rag ask "where is it?" --index "my docs"'
    assert in_words(["rag", "ask", "$HOME"]) == "mw rag ask '$HOME'"


# ---- AG-19 for an assistant ------------------------------------------------------------------------------
def test_ag19_the_same_for_tools(tmp_path):
    df = purchases()
    df.assign(rating=np.random.default_rng(0).integers(1, 6, len(df))).to_csv(tmp_path / "r.csv", index=False)
    out = agent.FrontDoor(agent.look(tmp_path / "r.csv")).for_tools()
    assert out["tool"] == "recommend_train" and out["arguments"]["user_col"] == "customer_id"
    assert out["questions"][0]["usual"] == {"extra_args": ["--positive-threshold", "4"]}
    out = agent.FrontDoor(agent.look(documents(tmp_path / "d", HINDI))).for_tools()
    assert out["questions"][0]["options"][0]["arguments"] == dict(zip(("embedder", "reranker"), MULTILINGUAL))
    json.dumps(out)
