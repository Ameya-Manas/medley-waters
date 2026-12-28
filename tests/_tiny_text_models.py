"""Tiny, randomly initialised text models built locally, so text tests need no download."""
from __future__ import annotations

import re
from pathlib import Path

WORDS = ("fire flood storm earthquake help rescue sad happy love lovely day sunny music "
         "party game news city road crash burning smoke evacuate wind rain the a is on in "
         "of and to it this my was at for with keyword location text").split()


def build(root: Path) -> tuple[str, str]:
    """Returns (language-model dir, sentence-embedding-model dir)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    lm = root / "tiny-lm"
    if not (lm / "config.json").exists():
        vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS)}
        tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                       cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
        fast.model_max_length = 64
        cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=64, max_position_embeddings=64)
        BertForSequenceClassification(cfg).save_pretrained(lm)
        fast.save_pretrained(lm)
    st = root / "tiny-st"
    if not (st / "modules.json").exists():
        from sentence_transformers import SentenceTransformer, models as st_models

        word = st_models.Transformer(str(lm), max_seq_length=64)
        pool = st_models.Pooling(word.get_word_embedding_dimension(), pooling_mode="mean")
        SentenceTransformer(modules=[word, pool]).save(str(st))
    return str(lm), str(st)


def tweets(n: int = 120, seed: int = 0):
    """A small disaster-tweet-like table: text + keyword + location -> target."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    bad = "fire flood storm earthquake rescue crash burning smoke evacuate".split()
    good = "happy love lovely sunny music party game day".split()
    rows = []
    for i in range(n):
        y = int(rng.random() < 0.45)
        pool = bad if y else good
        words = list(rng.choice(pool, 4)) + list(rng.choice(["the", "a", "on", "in", "my"], 3))
        rng.shuffle(words)
        rows.append({"id": i, "keyword": rng.choice(pool) if rng.random() < 0.7 else None,
                     "location": rng.choice(["city", "road", None]),
                     "text": " ".join(words), "target": y})
    return pd.DataFrame(rows)


CHAT_WORDS = ("order lamp chair table desk ships from in the city red blue green small large user "
              "assistant system yes no what is where a b c d : ? . , | 0 1 2 3 4 5 6 7 8 9").split()

# Earlier turns stay as they were generated.
PLAIN_TEMPLATE = ("{% for m in messages %}<|im_start|> {{ m.role }} : {{ m.content }} <|im_end|> {% endfor %}"
                  "{% if add_generation_prompt %}<|im_start|> assistant : {% endif %}")
# Like Qwen3.5: the newest answer carries an empty thinking block, earlier ones lose it.
THINK_TEMPLATE = ("{% for m in messages %}<|im_start|> {{ m.role }} : "
                  "{% if m.role == 'assistant' and loop.last %}<think> </think> {% endif %}"
                  "{{ m.content }} <|im_end|> {% endfor %}"
                  "{% if add_generation_prompt %}<|im_start|> assistant : <think> </think> {% endif %}")


def chat_tokenizer(template: str = PLAIN_TEMPLATE):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    special = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    vocab = {t: i for i, t in enumerate(special + CHAT_WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>",
                                   eos_token="<|im_end|>", additional_special_tokens=["<|im_start|>"])
    fast.chat_template = template
    return fast


def no_embedding_model():
    """For a fixture: similar examples are found by words alone, so nothing is downloaded."""
    import pytest

    patch = pytest.MonkeyPatch()
    patch.setattr("medley_waters.finetune.recipe._encoder", lambda name=None: None)
    patch.setenv("MW_EMBEDDING_MODEL", "./no-such-model")  # and in jobs, which are other processes
    yield
    patch.undo()


def build_chat(root: Path) -> str:
    """A tiny chat model (Llama layout, random weights) for the fine-tuning tests."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    path = root / "tiny-chat"
    if not (path / "config.json").exists():
        tok = chat_tokenizer()
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128,
                          pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, bos_token_id=None,
                          initializer_range=0.08)  # spread-out random weights a small adapter can steer
        LlamaForCausalLM(cfg).save_pretrained(path)
        tok.save_pretrained(path)
    return str(path)
