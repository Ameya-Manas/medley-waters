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
