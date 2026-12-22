"""Acceptance tests for SPEC section FT (LLM fine-tuning). Offline and on the CPU, with a
tiny random chat model; the network and GPU checks are at the end and in the notebook."""
import itertools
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

from medley_waters import finetune  # noqa: E402
from medley_waters.cli import main  # noqa: E402
from medley_waters.finetune import FinetuneError, Settings, describe_options  # noqa: E402
from medley_waters.finetune import evaluate as ev  # noqa: E402
from medley_waters.finetune.chat import IGNORE, Chat, pick_max_length  # noqa: E402
from medley_waters.finetune.data import detect_shape, load_examples, split_examples  # noqa: E402


def orders() -> pd.DataFrame:
    """The answer is the colour and the item: easy to learn, impossible for random weights."""
    rows = [{"sku": f"{i:03d}", "question": f"order {n} {size} {colour} {item} in the city",
             "answer": f"{colour} | {item}"}
            for i, (n, size, colour, item) in enumerate(itertools.product(
                range(10), ("small", "large"), ("red", "blue", "green"), ("lamp", "chair", "table", "desk")))]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("finetune")
    orders().to_csv(d / "orders.csv", index=False)
    return d


@pytest.fixture(scope="module")
def tiny_model(work):
    return tiny.build_chat(work)


@pytest.fixture(scope="module")
def options(tiny_model):
    return {"model": tiny_model, "lr": 0.005, "rank": 32, "epochs": 3.0, "batch_size": 8, "device": "cpu"}


@pytest.fixture(scope="module")
def trained(work, options):
    events = []
    model = finetune.train(str(work / "orders.csv"), out=work / "model", show=events.append, **options)
    model.events = events
    return model


# ---- FT-6, FT-7: data shapes -------------------------------------------------------
@pytest.mark.parametrize("columns, kind, prompt, answer", [
    (["prompt", "completion"], "prompt_completion", "prompt", "completion"),
    (["id", "Question", "Answer"], "prompt_completion", "Question", "Answer"),
    (["instruction", "input", "output"], "prompt_completion", "instruction", "output"),
    (["input", "output"], "prompt_completion", "input", "output"),
    (["prompt", "chosen", "rejected"], "preference", "prompt", "chosen"),
    (["prompt", "solution"], "prompt_only", "prompt", None),
])
def test_ft6_shapes_are_recognised(columns, kind, prompt, answer):
    s = detect_shape(columns)
    assert (s.kind, s.columns["prompt"], s.columns.get("answer")) == (kind, prompt, answer)


def test_ft6_columns_can_be_named_and_unknown_ones_are_explained():
    s = detect_shape(["ticket", "category"], "ticket", "category")
    assert s.answer_col == "category"
    with pytest.raises(FinetuneError, match="--prompt-col.*Columns: ticket, category"):
        detect_shape(["ticket", "category"])
    with pytest.raises(FinetuneError, match="no column 'nope'"):
        detect_shape(["ticket", "category"], "nope", "category")


def test_ft7_data_for_other_methods_is_named():
    with pytest.raises(FinetuneError, match="preference data.*--method dpo.*--answer-col chosen"):
        load_examples(pd.DataFrame({"prompt": ["a"], "chosen": ["b"], "rejected": ["c"]}))
    with pytest.raises(FinetuneError, match="no answer column.*--method grpo"):
        load_examples(pd.DataFrame({"prompt": ["a"], "solution": ["b"]}))
    for method in ("dpo", "grpo"):
        with pytest.raises(FinetuneError, match="planned but not built"):
            Settings(method=method).validate()


def test_ft6_rows_become_messages(tmp_path):
    e = load_examples(pd.DataFrame({"instruction": ["Translate", "Add"], "input": ["hello", None], "output": ["hola", 3.0]}))
    assert [x.context[0]["content"] for x in e.examples] == ["Translate\n\nhello", "Add"]
    assert e.examples[1].answer == "3"
    chat = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    sharegpt = [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}, {"from": "human", "value": "left open"}]
    e = load_examples(pd.DataFrame({"messages": [json.dumps(chat), sharegpt, "broken", chat[:1]]}))
    assert [x.answer for x in e.examples] == ["hello", "yo"]
    assert e.dropped == {"not a readable conversation": 2}
    e = load_examples(pd.DataFrame({"prompt": ["q"], "completion": ["a"]}), system="Be brief")
    assert e.examples[0].messages[0] == {"role": "system", "content": "Be brief"}
    # Labels keep their spelling (D-4)
    (tmp_path / "l.csv").write_text("question,answer\na,TRUE\nb,007\nc,1\n")
    assert [x.answer for x in load_examples(str(tmp_path / "l.csv")).examples] == ["TRUE", "007", "1"]


# ---- FT-10, FT-11: cleaning and splitting --------------------------------------------
def test_ft10_duplicates_go_and_a_question_stays_on_one_side():
    df = pd.DataFrame({"prompt": [f"q {i // 3}" for i in range(300)] + ["Q  0"], "completion": [f"a {i}" for i in range(300)] + ["z"]})
    e = load_examples(pd.concat([df, df.iloc[:7]]))
    assert e.dropped == {"exact duplicate": 7}
    s = split_examples(e.examples)
    groups = {k: {x.group() for x in v} for k, v in s.items()}
    assert not groups["train"] & groups["valid"] and not groups["train"] & groups["test"] and not groups["valid"] & groups["test"]
    assert sum(map(len, s.values())) == 301
    assert 25 <= len(s["test"]) <= 45 and 25 <= len(s["valid"]) <= 45
    assert [x.index for x in split_examples(e.examples)["train"]] == [x.index for x in s["train"]]


def test_ft10_own_test_questions_leave_the_training_data():
    ex = load_examples(pd.DataFrame({"prompt": [f"q {i}" for i in range(60)], "completion": ["a"] * 60})).examples
    s = split_examples(ex, test=ex[:10])
    assert len(s["test"]) == 10 and not {x.group() for x in s["train"] + s["valid"]} & {x.group() for x in ex[:10]}


def test_ft11_too_little_data():
    ex = load_examples(pd.DataFrame({"prompt": [f"q {i}" for i in range(19)], "completion": ["a"] * 19})).examples
    with pytest.raises(FinetuneError, match="Only 19 usable examples"):
        split_examples(ex)
    same = load_examples(pd.DataFrame({"prompt": ["same"] * 50, "completion": [str(i) for i in range(50)]})).examples
    with pytest.raises(FinetuneError, match="only 1 different question"):
        split_examples(same)


# ---- FT-8, FT-9, FT-18: tokens -------------------------------------------------------
CONVERSATION = [{"role": "user", "content": "what is a ?"}, {"role": "assistant", "content": "red lamp"},
                {"role": "user", "content": "what is b ?"}, {"role": "assistant", "content": "blue desk"}]


def counted(chat, enc):
    return chat.tok.decode([t for t in enc.labels if t != IGNORE])


def test_ft8_only_answers_count():
    chat = Chat(tiny.chat_tokenizer())
    assert chat.end == " <|im_end|>"
    one = chat.encode(CONVERSATION[:1], "red lamp")
    assert counted(chat, one) == "red lamp <|im_end|>"  # the end marker too, so the model learns to stop
    whole = chat.encode_training(CONVERSATION)
    assert len(whole) == 1 and counted(chat, whole[0]) == "red lamp <|im_end|> blue desk <|im_end|>"


def test_ft18_every_turn_is_trained_behind_the_prompt_used_later():
    """A template that rewrites earlier turns gives one example per turn."""
    chat = Chat(tiny.chat_tokenizer(tiny.THINK_TEMPLATE))
    enc = chat.encode_training(CONVERSATION)
    assert [counted(chat, e) for e in enc] == ["red lamp <|im_end|>", "blue desk <|im_end|>"]
    for e, upto in zip(enc, (1, 3)):
        prompt = chat.prompt_ids(CONVERSATION[:upto])
        assert e.input_ids[:len(prompt)] == prompt and e.labels[:len(prompt)] == [IGNORE] * len(prompt)


def test_ft18_a_model_without_a_chat_template_is_refused():
    tok = tiny.chat_tokenizer()
    tok.chat_template = None
    with pytest.raises(FinetuneError, match="no chat template"):
        Chat(tok)


def test_ft9_length_limit():
    assert pick_max_length([10] * 99 + [300], None, 4096, 2048) == 300  # short enough to keep all
    assert pick_max_length([100] * 990 + [9000] * 5, None, None, 2048) == 100  # one outlier does not set the cost
    assert pick_max_length([5000] * 10, None, None, 2048) == 2048
    assert pick_max_length([50], 40, 128, 2048) == 40
    with pytest.raises(FinetuneError, match="more than this model can read"):
        pick_max_length([50], 400, 128, 2048)


# ---- FT-13 .. FT-15: memory and precision --------------------------------------------
def test_ft13_the_fit_test_halves_the_batch_and_keeps_the_effective_batch():
    import torch

    from medley_waters.finetune.hardware import find_fit

    tried = []

    def step(batch, longest):
        tried.append((batch, longest))
        if batch > 2:
            raise torch.OutOfMemoryError("no")
        return 0.5

    fit = find_fit(step, 16, 8, "cpu")
    assert (fit.micro_batch, fit.accumulation, fit.seconds_per_step) == (2, 8, 4.0)
    assert tried == [(8, True), (4, True), (2, True), (2, False)]

    def never(batch, longest):
        raise torch.OutOfMemoryError("no")

    assert find_fit(never, 6, 8, "cpu") is None


def test_ft13_the_fit_test_uses_the_trainer_loss(work, options, tiny_model):
    """Same value as the plain loss, computed in slices; the model is left as it was."""
    from medley_waters.finetune import launch
    from medley_waters.finetune.hardware import load_model, pick_precision
    from medley_waters.finetune.worker import Job

    s = Settings(**options)
    folder = work / "fit"
    folder.mkdir()
    split = launch._prepare(orders(), s)["split"]
    job = Job({"folder": str(folder), "settings": s.to_dict(), "split": split, "device": "cpu", "mode": "check",
               "started": 0.0})
    job.prepare()
    job.precision = pick_precision("cpu")
    job.add_lora(load_model(tiny_model, job.precision))
    plain = job.loss(job.train_items[:4]).item()
    with job.trainer_loss():
        assert job.fused
        assert job.loss(job.train_items[:4]).item() == pytest.approx(plain, rel=1e-4)
    assert not job.fused and "forward" not in job.model.get_base_model().__dict__


def test_ft15_bf16_only_when_the_gpu_really_has_it(monkeypatch):
    import torch

    from medley_waters.finetune.hardware import pick_precision

    # What PyTorch says about a T4: "supported", unless emulation is excluded.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert pick_precision("cuda").name == "fp16"
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert pick_precision("cuda").name == "bf16"
    assert pick_precision("cpu").name == "fp32"


def test_ft14_no_silent_cpu_run(work, options):
    with pytest.raises(FinetuneError, match="No GPU found"):
        finetune.train(str(work / "orders.csv"), out=work / "none", **{**options, "device": "gpu"})
    assert not (work / "none").exists()


# ---- FT-20 .. FT-22: the comparison ----------------------------------------------------
def test_ft21_scores():
    assert ev.exact_match(" Red  lamp ", "red lamp") == 1.0
    assert ev.word_f1("the red lamp", "red lamp") == pytest.approx(0.8)
    assert ev.word_f1("", "red") == 0.0


def test_ft22_verdicts():
    rng = np.random.default_rng(0)
    a, noise = rng.random(200), rng.normal(0, 0.2, 200)
    q = [str(i) for i in range(200)]
    assert ev.paired_difference(a, a + 0.1 + noise, q, higher=True)["verdict"] == "better"
    assert ev.paired_difference(a, a + 0.1 + noise, q, higher=False)["verdict"] == "worse"
    assert ev.paired_difference(a, a + noise - noise.mean(), q, higher=True)["verdict"] == "no clear difference"
    # The same few questions repeated many times are not much evidence.
    assert ev.paired_difference(a, a + 0.1, ["x", "y"] * 100, higher=True)["verdict"] == "no clear difference"
    assert "may not need fine-tuning" in ev.advice({ev.ORIGINAL: "better", ev.EXAMPLES: "no clear difference"})
    assert "worse" in ev.advice({ev.ORIGINAL: "better", ev.EXAMPLES: "worse"})


# ---- the whole path --------------------------------------------------------------------
def test_ft5_training_beats_the_original(trained):
    c = trained.report["comparison"]
    assert c["primary_metric"] == "exact_match"
    assert set(c["scores"]) == {"original", "original_with_examples", "tuned"}
    assert c["scores"]["tuned"]["exact_match"] > 0.8
    assert c["scores"]["tuned"]["loss"] < c["scores"]["original"]["loss"]
    assert c["verdict"]["original"] == "better"
    assert len(trained.report["examples_in_prompt"]) == 6  # three questions, three answers


def test_ft3_what_a_run_leaves_behind(trained):
    names = {p.name for p in trained.folder.iterdir()}
    assert names == {"adapter", "merged", "report.json", "progress.jsonl", "test_answers.jsonl"}
    r = json.loads((trained.folder / "report.json").read_text())
    assert r["settings"]["rank"] == 32 and r["data"]["columns"] == {"prompt": "question", "answer": "answer"}
    assert r["hardware"]["device"] == "cpu" and r["versions"]["trl"]
    row = json.loads((trained.folder / "test_answers.jsonl").read_text().splitlines()[0])
    assert {"question", "reference", "original", "original_with_examples", "tuned"} <= set(row)


def test_ft4_progress_is_structured(trained):
    stages = [e["stage"] for e in trained.events]
    assert list(dict.fromkeys(stages)) == ["data", "load", "fit", "evaluate", "train", "save"]
    steps = [e for e in trained.events if e.get("validation_loss") is not None]
    assert steps and {"step", "steps", "seconds", "seconds_left"} <= set(steps[-1])


def test_ft22_few_questions_are_called_out(capsys):
    from medley_waters.finetune_cli import print_comparison

    diff = {"difference": -0.5, "low": -0.8, "high": -0.2, "verdict": "no clear difference"}
    c = {"primary_metric": "loss", "test_examples": 6, "generated_examples": 0, "advice": "",
         "scores": {"original": {"loss": 1.0}, "tuned": {"loss": 0.5}}, "differences": {"original": {"loss": diff}}}
    diff["questions"] = 6
    print_comparison(c)
    text = capsys.readouterr().out
    assert "too few test questions to tell (6;" in text and "interval" not in text
    diff["questions"] = 60
    print_comparison(c)
    assert "95% interval" in capsys.readouterr().out


def test_ft2_predict_keeps_columns_and_names_the_answer(trained, work, capsys):
    new = orders().drop(columns="answer").iloc[:6].copy()
    new.loc[new.index[2], "question"] = None
    new.to_csv(work / "new.csv", index=False)
    assert main(["finetune", "predict", str(trained.folder), str(work / "new.csv"), "-o", str(work / "a.csv")]) == 0
    out = pd.read_csv(work / "a.csv")
    assert list(out.columns) == ["sku", "question", "answer"] and len(out) == 6
    assert pd.isna(out["answer"][2])
    right = orders()["answer"].iloc[:6]
    assert (out["answer"] == right).drop(index=2).mean() > 0.7
    # A question column of its own; the old answers are replaced
    assert list(finetune.load(trained.folder).predict(orders().iloc[:2]).columns) == ["sku", "question", "answer"]


def test_ft3_merged_model_works_as_a_rag_llm(trained):
    from medley_waters.rag.llm import HFLLM

    llm = HFLLM(str(trained.merged_path), temperature=0.0, device="cpu")
    tok, model = llm._load()
    assert type(model).__name__ == "LlamaForCausalLM" and tok.chat_template
    text = llm.generate("", [{"role": "user", "content": orders()["question"][0]}], max_tokens=8).text
    assert isinstance(text, str)


def test_ft20_eval_on_other_data_and_custom_metric(trained, work, capsys):
    (work / "m.py").write_text("def colour(answer, row):\n    return float(answer.split(' ')[0] == row['answer'].split(' ')[0])\n")
    code = main(["finetune", "eval", str(trained.folder), str(work / "orders.csv"), "--metric",
                 f"{work / 'm.py'}:colour", "--generate", "40", "--json"])
    c = json.loads(capsys.readouterr().out)
    assert code == 0 and c["primary_metric"] == "custom" and c["generated_examples"] == 40
    assert c["scores"]["tuned"]["custom"] > c["scores"]["original"]["custom"]


def test_ft24_a_broken_metric_fails_before_training(work, options):
    (work / "bad.py").write_text("def one(answer): return 1\ndef boom(answer, row): return 1 / 0\n")
    for name, message in (("one", "two arguments"), ("boom", "ZeroDivisionError"), ("none", "no function")):
        with pytest.raises(FinetuneError, match=message):
            finetune.train(str(work / "orders.csv"), metric=f"{work / 'bad.py'}:{name}", **options)


def test_info_and_errors(trained, work, capsys):
    assert main(["finetune", "info", str(trained.folder), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["comparison"]["verdict"]["original"] == "better"
    assert main(["finetune", "info", str(trained.folder)]) == 0
    assert "Held-out test" in capsys.readouterr().out
    assert main(["finetune", "info", str(work)]) == 1
    assert "error: No fine-tuned model" in capsys.readouterr().err
    assert main(["finetune", "train", "--resume", str(trained.folder)]) == 1
    assert "already finished" in capsys.readouterr().err
    assert main(["finetune", "train", str(work / "orders.csv"), "--out", str(trained.folder)]) == 1
    assert "already holds a run" in capsys.readouterr().err


def test_ft4_options_have_one_description(capsys):
    rows = {r["name"]: r for r in describe_options()}
    assert rows["quantize"]["choices"] == ["auto", "none", "4bit"] and rows["lr"]["default"] == 2e-4
    assert main(["finetune", "options", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == len(rows)
    with pytest.raises(FinetuneError, match="--lr must be above 0"):
        Settings(lr=0.0).validate()


def test_check_trains_nothing(work, options, capsys):
    before = sorted(p.name for p in work.iterdir())
    r = finetune.check(str(work / "orders.csv"), **options)
    assert r["examples"] == {"train": 192, "valid": 24, "test": 24}
    assert r["training"]["estimated_training_seconds"] > 0 and "comparison" not in r
    assert sorted(p.name for p in work.iterdir()) == before


def test_resume_continues_from_the_last_checkpoint(trained, work, options, monkeypatch):
    """The job dies during training; --resume ends where an uninterrupted run ends."""
    from medley_waters.finetune import launch
    from medley_waters.finetune import worker

    data, folder = str(work / "orders.csv"), work / "broken"

    def die_midway(folder_, settings, prepared, mode, show, resuming=False):
        job = worker.Job({"folder": str(folder_), "settings": {**settings.to_dict(), "max_hours": None},
                          "split": prepared["split"], "device": "cpu", "mode": mode, "started": 0.0})
        real = worker._watch

        def watch(job_, every, reserve):
            from transformers import TrainerCallback

            class Die(TrainerCallback):
                def on_save(self, args, state, control, **kw):
                    if state.global_step >= 3 * every:
                        raise KeyboardInterrupt
            return real(job_, every, reserve) + [Die()]

        monkeypatch.setattr(worker, "_watch", watch)
        job.run()

    with monkeypatch.context() as m:
        m.setattr(launch, "_launch", die_midway)
        with pytest.raises(KeyboardInterrupt):
            finetune.train(data, out=folder, **options)
    with pytest.raises(FinetuneError, match="unfinished run.*--resume"):
        finetune.load(folder)
    changed = orders().iloc[:-5]
    with pytest.raises(FinetuneError, match="data has changed"):
        finetune.resume(folder, changed)
    baseline = json.loads((folder / "baseline.json").read_text())["original"]["scores"]["exact_match"]
    folder = folder.rename(work / "moved")  # e.g. copied into a new notebook session
    monkeypatch.chdir(work)
    model = finetune.resume("moved")  # a relative path must reach the job, which runs elsewhere
    t = model.report["training"]
    assert t["resumed"] and t["validation_history"][0]["update"] > 0
    assert model.report["comparison"]["scores"]["original"]["exact_match"] == pytest.approx(np.mean(baseline))
    whole = trained.report
    assert t["updates"] == whole["training"]["updates"]
    assert model.report["comparison"]["scores"]["tuned"]["loss"] == pytest.approx(
        whole["comparison"]["scores"]["tuned"]["loss"], rel=0.02)


def test_max_hours_stops_training_but_still_reports(work, options):
    model = finetune.train(str(work / "orders.csv"), out=work / "short", max_hours=0.0005, adapter_only=True,
                           generate=0, **options)
    t = model.report["training"]
    assert t["updates"] < t["planned_updates"] and "time budget" in t["stopped_because"]
    assert model.report["comparison"]["primary_metric"] == "loss"
    assert model.merged_path is None and len(model.answer([[{"role": "user", "content": "what is a ?"}]])) == 1


# ---- downloads a real small model --------------------------------------------------------
@pytest.mark.network
def test_real_small_model(tmp_path):
    """SmolLM2-135M learns the pattern, and the saved model gives the same answers."""
    model = finetune.train(orders(), model="HuggingFaceTB/SmolLM2-135M-Instruct", out=tmp_path / "m", device="cpu",
                           epochs=1.0, generate=24)
    assert model.report["comparison"]["verdict"]["original"] == "better"
    rows = [json.loads(x) for x in (model.folder / "test_answers.jsonl").read_text().splitlines()]
    again = finetune.load(model.folder).answer([[{"role": "user", "content": r["question"]}] for r in rows])
    assert np.mean([a == r["tuned"] for a, r in zip(again, rows)]) >= 0.9
