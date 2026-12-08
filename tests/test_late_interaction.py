"""Acceptance tests for SPEC Q-25 .. Q-34: ColBERT late interaction and ColPali page images.

ColBERT tests use tiny, randomly initialised checkpoints written here in both formats
(Stanford and PyLate), so they need no download. ColPali tests render real PDF pages with
pypdfium2 but swap the model for a small stand-in that scores pages by how much ink they
have. ``test_real_*`` (marked ``network``) use the real default models.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from medley_waters.rag import Rag
from medley_waters.rag.late_interaction import ColBERTEncoder, MultiVectorStore, maxsim
from medley_waters.rag.llm import (LLM, AnthropicLLM, Generation, OllamaLLM, OpenAILLM, TracedLLM,
                                   flatten, vision_llm)
from medley_waters.rag.config import LLMConfig

FAST = {"embedding.model": "hashing", "retrieval.reranker": None, "llm.provider": "extractive"}
WORDS = ("refund refunds return returns days delivery payment card warehouse pune opens closes "
         "error code scanner barcode restart hub shipping standard takes the a of to in is and "
         "within business how long do does what when where".split())


# ---- tiny ColBERT checkpoints ---------------------------------------------------------------
def _tokenizer(extra=()):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[unused0]",
                                         "[unused1]", "[Q]", "[D]", ".", ",", "?", "!"] + list(extra) + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    from tokenizers import processors

    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                       special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")


def _bert(vocab_size):
    import torch
    from transformers import BertConfig, BertModel

    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=vocab_size, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=128)
    return BertModel(cfg)


@pytest.fixture(scope="module")
def stanford_colbert(tmp_path_factory) -> str:
    """Stanford layout: BERT weights and linear.weight in one file, artifact.metadata."""
    import torch
    from safetensors.torch import save_file

    d = tmp_path_factory.mktemp("colbert-stanford")
    tok = _tokenizer()
    model = _bert(len(tok))
    model.save_pretrained(d)
    tok.save_pretrained(d)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    torch.manual_seed(1)
    state["linear.weight"] = torch.randn(8, 32)
    save_file(state, str(d / "model.safetensors"))
    (d / "artifact.metadata").write_text(json.dumps({
        "query_token_id": "[unused0]", "doc_token_id": "[unused1]", "query_maxlen": 12,
        "doc_maxlen": 16, "attend_to_mask_tokens": False, "dim": 8}), encoding="utf-8")
    return str(d)


@pytest.fixture(scope="module")
def pylate_colbert(tmp_path_factory) -> str:
    """PyLate layout: modules.json, a Transformer at the root, two Dense layers (one residual)."""
    import torch
    from safetensors.torch import save_file

    d = tmp_path_factory.mktemp("colbert-pylate")
    tok = _tokenizer()
    model = _bert(len(tok))
    model.save_pretrained(d)
    tok.save_pretrained(d)
    torch.manual_seed(2)
    (d / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Dense", "type": "pylate.models.Dense.Dense"},
        {"idx": 2, "name": "2", "path": "2_Dense", "type": "pylate.models.Dense.Dense"}]), encoding="utf-8")
    for name, (i, o, res) in {"1_Dense": (32, 16, True), "2_Dense": (16, 8, False)}.items():
        (d / name).mkdir()
        (d / name / "config.json").write_text(json.dumps({
            "in_features": i, "out_features": o, "bias": False, "use_residual": res,
            "activation_function": "torch.nn.modules.linear.Identity"}), encoding="utf-8")
        state = {"linear.weight": torch.randn(o, i)}
        if res:
            state["residual.weight"] = torch.randn(o, i)
        save_file(state, str(d / name / "model.safetensors"))
    (d / "config_sentence_transformers.json").write_text(json.dumps({
        "query_prefix": "[Q]", "document_prefix": "[D]", "query_length": 10, "document_length": 12,
        "do_query_expansion": False, "attend_to_expansion_tokens": False,
        "skiplist_words": [".", ",", "?", "!"]}), encoding="utf-8")
    return str(d)


@pytest.fixture()
def docs(tmp_path):
    d = tmp_path / "my docs"
    d.mkdir()
    (d / "returns.md").write_text("# Returns\n\nRefunds go to the card within 5 business days of delivery.\n",
                                  encoding="utf-8")
    (d / "warehouse.txt").write_text("The warehouse in Pune opens at 9 . Error code E1042 means the barcode "
                                     "scanner lost its connection , restart the scanner hub .\n", encoding="utf-8")
    (d / "faq.md").write_text("# Shipping\n\nStandard shipping takes 3 to 5 days.\n", encoding="utf-8")
    return d


# ---- Q-25 MaxSim and the multi-vector store -------------------------------------------------
def test_q25_maxsim_store_matches_brute_force():
    rng = np.random.default_rng(0)
    items = [rng.normal(size=(rng.integers(1, 30), 16)).astype(np.float32) for _ in range(40)]
    items = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in items]
    items[7] = np.zeros((0, 16), np.float32)  # an item without tokens never wins
    store = MultiVectorStore.from_items(items, 16)
    q = rng.normal(size=(6, 16)).astype(np.float32)
    want = np.array([maxsim(q, x.astype(np.float16).astype(np.float32)) for x in items])
    got = store.score(q, block_tokens=50)  # small blocks exercise the block loop
    finite = np.isfinite(want)
    assert np.allclose(got[finite], want[finite], atol=1e-3) and not np.isfinite(got[7])
    # a subset of items, in any order, scores the same
    sub = np.array([30, 2, 11])
    assert np.allclose(store.score(q, sub), want[sub], atol=1e-3)
    top = store.search(q, 5)
    assert [i for i, _ in top] == list(np.argsort(-np.where(finite, want, -np.inf))[:5])
    assert all(i not in {top[0][0]} for i, _ in store.search(q, 5, exclude={top[0][0]}))


def test_q27_centroid_search_finds_what_exact_search_finds(tmp_path):
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(20, 16))
    items = []
    for i in range(300):  # documents made of tokens near a few topic centres
        topics = rng.choice(20, 3, replace=False)
        toks = centers[rng.choice(topics, 25)] + 0.05 * rng.normal(size=(25, 16))
        items.append((toks / np.linalg.norm(toks, axis=1, keepdims=True)).astype(np.float32))
    store = MultiVectorStore.from_items(items, 16)
    store.train_centroids()
    assert store.centroids is not None and len(store.codes) == store.n_tokens
    store.save(tmp_path, "colbert-test")
    loaded = MultiVectorStore.load(tmp_path, "colbert-test")
    hits = 0
    for d in range(0, 300, 30):
        q = items[d][:8]  # a query that is part of document d
        exact = loaded.search(q, 1, "exact")[0][0]
        approx = loaded.search(q, 1, "centroid", nprobe=2, candidates=32)[0][0]
        hits += exact == approx
    assert hits >= 9  # the first stage keeps the right document almost always


# ---- Q-26 the encoder ----------------------------------------------------------------------
def test_q26_stanford_checkpoint_query_expansion_and_long_documents(stanford_colbert):
    enc = ColBERTEncoder(stanford_colbert, device="cpu")
    q = enc.encode_queries(["how long do refunds take"])[0]
    assert q.shape == (12, 8)  # padded with [MASK] to query_maxlen and every token kept
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5)
    short, = enc.encode_documents(["refunds take 5 days ."])
    assert short.shape[0] == 1 + 1 + 4 + 1  # [CLS] [D] four words [SEP]; "." skipped
    long_text = " ".join(["refunds within business days of delivery"] * 10)  # 60 words
    long, = enc.encode_documents([long_text])
    assert long.shape[0] > 16  # several windows of doc_maxlen, all tokens kept
    again = enc.encode_documents(["refunds take 5 days .", long_text])
    assert np.allclose(again[0], short, atol=1e-5) and np.allclose(again[1], long, atol=1e-5)


def test_q26_pylate_checkpoint_with_residual_projection(pylate_colbert):
    enc = ColBERTEncoder(pylate_colbert, device="cpu")
    q = enc.encode_queries(["how long do refunds take"])[0]
    assert q.shape == (1 + 1 + 5 + 1, 8)  # no query expansion in this checkpoint
    d, = enc.encode_documents(["refunds take 5 days , within business days ."])
    assert d.shape[1] == 8 and enc.dim == 8


def test_q26_not_a_colbert_checkpoint(tmp_path):
    tok = _tokenizer()
    _bert(len(tok)).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="not a ColBERT checkpoint"):
        ColBERTEncoder(str(tmp_path), device="cpu").encode_queries(["x"])


# ---- Q-27 indexing ---------------------------------------------------------------------------
def test_q27_colbert_index_is_incremental_and_versioned(docs, tmp_path, stanford_colbert):
    cb = {"colbert.enabled": True, "colbert.model": stanford_colbert, "colbert.device": "cpu"}
    rag = Rag.build([str(docs)], tmp_path / "idx", **FAST, **cb)
    rep = rag.last_report["colbert"]
    assert rep["encoded"] == len(rag.index.chunks) and rep["reused"] == 0 and rep["tokens"] > 0
    info = rag.info()["colbert"]
    assert info["model"] == stanford_colbert and info["dim"] == 8
    first = rag.index.manifest["stores"]["colbert"]
    assert (tmp_path / "idx" / f"{first}_tokens.npy").exists()
    rag2 = Rag.build(None, tmp_path / "idx")
    assert rag2.last_report["colbert"]["encoded"] == 0
    assert rag2.index.manifest["stores"]["colbert"] == first
    (docs / "faq.md").write_text("# Shipping\n\nExpress shipping takes 1 day.\n", encoding="utf-8")
    del rag, rag2  # open indexes memory-map the old vectors; Windows cannot delete them then
    import gc

    gc.collect()
    rag3 = Rag.build(None, tmp_path / "idx")
    rep3 = rag3.last_report["colbert"]
    assert rep3["encoded"] == 1 and rep3["reused"] == len(rag3.index.chunks) - 1
    second = rag3.index.manifest["stores"]["colbert"]
    assert second != first and not (tmp_path / "idx" / f"{first}_tokens.npy").exists()
    # stored vectors equal a fresh encoding of the same text
    from medley_waters.rag.chunking import search_text

    enc = ColBERTEncoder(stanford_colbert, device="cpu")
    for i, c in enumerate(rag3.index.chunks):
        assert np.allclose(rag3.index.colbert.item(i), enc.encode_documents([search_text(c)])[0], atol=2e-3)


def test_q27_ray_encoding_matches_local(docs, tmp_path, stanford_colbert):
    cb = {"colbert.enabled": True, "colbert.model": stanford_colbert, "colbert.device": "cpu"}
    a = Rag.build([str(docs)], tmp_path / "a", **FAST, **cb, **{"indexing.parallel": "off"})
    b = Rag.build([str(docs)], tmp_path / "b", **FAST, **cb, **{"indexing.parallel": "on"})
    assert np.array_equal(a.index.colbert.offsets, b.index.colbert.offsets)
    assert np.allclose(np.asarray(a.index.colbert.tokens, np.float32),
                       np.asarray(b.index.colbert.tokens, np.float32), atol=2e-3)


def test_q27_colbert_settings_need_reindexing(docs, tmp_path, stanford_colbert, pylate_colbert):
    Rag.build([str(docs)], tmp_path / "idx", **FAST, **{"colbert.enabled": True,
                                                        "colbert.model": stanford_colbert})
    with pytest.raises(ValueError, match="re-run"):
        Rag.load(tmp_path / "idx", **{"colbert.model": pylate_colbert})
    with pytest.raises(ValueError, match="colbert.search"):
        Rag.load(tmp_path / "idx", **{"colbert.search": "fast"})
    with pytest.raises(ValueError, match="colbert or colbert:<model>"):
        Rag.load(tmp_path / "idx", **{"retrieval.reranker": "colberty"})


# ---- Q-28 search -----------------------------------------------------------------------------
def test_q28_colbert_joins_the_fusion_and_can_be_left_out(docs, tmp_path, stanford_colbert):
    rag = Rag.build([str(docs)], tmp_path / "idx", **FAST, **{"colbert.enabled": True,
                                                              "colbert.model": stanford_colbert})
    hits = rag.search("error code scanner")
    assert all(h["scores"]["colbert"] is not None for h in hits)
    no = Rag.load(tmp_path / "idx", **{"retrieval.colbert": False})
    assert all("colbert" not in h["scores"] for h in no.search("error code scanner"))
    # ColBERT alone (the other retrievers off at query time)
    only = Rag.load(tmp_path / "idx")
    only.config.retrieval.bm25 = False
    only.config.retrieval.dense = False
    out = only.search("error code scanner")
    assert out and all(h["scores"]["bm25"] is None and h["scores"]["dense"] is None for h in out)
    # the trace records the ColBERT list
    res = rag.ask("error code scanner")
    from medley_waters.rag import trace

    t = trace.load(tmp_path / "idx", res["trace_id"])
    assert "colbert" in json.dumps(t)


def test_q28_colbert_reranker_uses_stored_vectors(docs, tmp_path, stanford_colbert, monkeypatch):
    rag = Rag.build([str(docs)], tmp_path / "idx", **FAST, **{"colbert.enabled": True,
                                                              "colbert.model": stanford_colbert})
    rr = Rag.load(tmp_path / "idx", **{"retrieval.reranker": "colbert", "retrieval.colbert": False})
    from medley_waters.rag import late_interaction

    def boom(self, texts):
        raise AssertionError("stored token vectors should be used")

    monkeypatch.setattr(late_interaction.ColBERTEncoder, "encode_documents", boom)
    hits = rr.retriever.search("refunds card", 3).hits
    assert [h.rerank for h in hits] == sorted([h.rerank for h in hits], reverse=True)
    assert rr.retriever.search("refunds card").confidence is None  # MaxSim is not a probability
    # a ColBERT reranker on an index without ColBERT vectors encodes the candidates now
    monkeypatch.undo()
    Rag.build([str(docs)], tmp_path / "plain", **FAST)
    plain = Rag.load(tmp_path / "plain", **{"retrieval.reranker": f"colbert:{stanford_colbert}"})
    assert plain.retriever.search("refunds card", 3).hits[0].rerank is not None
    del rag


# ---- Q-30 .. Q-33 ColPali pages --------------------------------------------------------------
def _minimal_pdf(pages):
    import test_rag

    return test_rag._minimal_pdf(pages)


class InkEncoder:
    """Stands in for a ColPali model: a page's patch vectors point one way in proportion to
    how much dark ink the page has, so the page with the most text scores highest."""

    name = "ink"
    images = 0

    def __init__(self, *a, **k):
        pass

    def encode_images(self, images):
        out = []
        for img in images:
            InkEncoder.images += 1
            ink = float((np.asarray(img.convert("L")) < 128).mean()) * 50
            v = np.array([[min(1.0, ink), 1.0 - min(1.0, ink)]] * 4, dtype=np.float32)
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return out

    def encode_queries(self, texts):
        return [np.array([[1.0, 0.0]] * 3, dtype=np.float32) for _ in texts]


@pytest.fixture()
def pdf_docs(tmp_path, monkeypatch):
    pytest.importorskip("pypdfium2")
    from medley_waters.rag import visual

    monkeypatch.setattr(visual, "get_encoder", lambda *a, **k: InkEncoder())
    InkEncoder.images = 0
    d = tmp_path / "pdfs"
    d.mkdir()
    (d / "report.pdf").write_bytes(_minimal_pdf([
        "Short page.",
        "Revenue grew 12 percent in 2025 while costs fell 3 percent and margins widened a lot.",
        "Table: region north 40, south 25, east 20, west 15 units shipped in the year."]))
    (d / "notes.md").write_text("# Notes\n\nRevenue figures are in the report.\n", encoding="utf-8")
    return d


VIS = {"visual.enabled": True, "visual.model": "vidore/colqwen2.5-v0.2"}


def test_q30_pages_are_rendered_embedded_and_searched(pdf_docs, tmp_path):
    rag = Rag.build([str(pdf_docs)], tmp_path / "idx", **FAST, **VIS)
    rep = rag.last_report["pages"]
    assert rep["pages"] == 3 and rep["rendered"] == 3 and rep["reused"] == 0
    assert rag.info()["pages"]["pages"] == 3
    pages = rag.index.pages
    assert all((tmp_path / "idx" / p["image"]).exists() for p in pages)
    assert "Revenue grew" in pages[1]["text"]  # the PDF text layer is kept
    hits = Rag.load(tmp_path / "idx", **{"retrieval.source": "pages"}).search("anything")
    assert [h["page"] for h in hits] == [2, 3, 1]  # most ink first
    assert all(h["kind"] == "page" and Path(h["image"]).exists() for h in hits)
    both = Rag.load(tmp_path / "idx").search("revenue")  # auto = both for a visual index
    assert {h.get("kind") for h in both} == {None, "page"}
    text = Rag.load(tmp_path / "idx", **{"retrieval.source": "text"}).search("revenue")
    assert all(h.get("kind") is None for h in text)


def test_q31_top_k_counts_pages_when_searching_pages_only(pdf_docs, tmp_path, capsys):
    from medley_waters.cli import main

    idx = str(tmp_path / "idx")
    Rag.build([str(pdf_docs)], idx, **FAST, **VIS)
    capsys.readouterr()
    assert main(["rag", "search", "revenue", "--index", idx, "--source", "pages", "--top-k", "2", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert len(hits) == 2 and all(h["kind"] == "page" for h in hits)


def test_q31_source_needs_a_visual_index(docs, tmp_path):
    Rag.build([str(docs)], tmp_path / "idx", **FAST)
    with pytest.raises(ValueError, match="--visual"):
        Rag.load(tmp_path / "idx", **{"retrieval.source": "pages"}).search("x")
    with pytest.raises(ValueError, match="retrieval.source"):
        Rag.load(tmp_path / "idx", **{"retrieval.source": "images"})


def test_q33_pages_are_incremental(pdf_docs, tmp_path):
    Rag.build([str(pdf_docs)], tmp_path / "idx", **FAST, **VIS)
    assert InkEncoder.images == 3
    again = Rag.build(None, tmp_path / "idx")
    assert again.last_report["pages"]["reused"] == 3 and InkEncoder.images == 3
    (pdf_docs / "extra.pdf").write_bytes(_minimal_pdf(["One more page with words."]))
    more = Rag.build(None, tmp_path / "idx")
    assert more.last_report["pages"]["rendered"] == 1 and InkEncoder.images == 4
    (pdf_docs / "report.pdf").unlink()
    fewer = Rag.build(None, tmp_path / "idx")
    assert len(fewer.index.pages) == 1
    assert len(list((tmp_path / "idx" / "pages").glob("*.jpg"))) == 1  # old images removed
    assert fewer.index.fingerprint != more.index.fingerprint


def test_q30_image_files_are_pages(tmp_path, monkeypatch):
    pytest.importorskip("pypdfium2")
    from PIL import Image

    from medley_waters.rag import visual

    monkeypatch.setattr(visual, "get_encoder", lambda *a, **k: InkEncoder())
    d = tmp_path / "imgs"
    d.mkdir()
    Image.new("RGB", (400, 300), "white").save(d / "scan.png")
    (d / "readme.md").write_text("# Scans\n\nA scanned receipt.\n", encoding="utf-8")
    rag = Rag.build([str(d)], tmp_path / "idx", **FAST, **VIS)
    assert [(p["title"], p["page"], p["text"]) for p in rag.index.pages] == [("scan.png", 1, "")]


# ---- Q-32 answers from page images -----------------------------------------------------------
class SeeingLLM(LLM):
    provider, model = "scripted", "vision"
    sees_images = True

    def __init__(self):
        self.calls = []

    def generate(self, system, messages, max_tokens=1024):
        self.calls.append(messages)
        return Generation("Revenue grew 12 percent [1].", 10, 5)


class BlindLLM(SeeingLLM):
    model = "blind"
    sees_images = False


def test_q32_vision_model_is_shown_page_images(pdf_docs, tmp_path):
    rag = Rag.build([str(pdf_docs)], tmp_path / "idx", **FAST, **VIS,
                    **{"retrieval.source": "pages", "agent.mode": "fast", "cache.answers": False})
    llm = SeeingLLM()
    rag._llm = llm
    out = rag.ask("How much did revenue grow?")
    content = llm.calls[-1][-1]["content"]
    images = [b for b in content if b["type"] == "image"]
    assert len(images) == 3 and all(Path(b["path"]).exists() for b in images)
    assert out["pages_read_as"] == "images" and out["vision_llm"] == "scripted:vision"
    assert out["sources"][0]["kind"] == "page" and out["sources"][0]["cited"]


def test_q32_blind_model_reads_the_text_layer_and_says_so(pdf_docs, tmp_path):
    rag = Rag.build([str(pdf_docs)], tmp_path / "idx", **FAST, **VIS,
                    **{"retrieval.source": "pages", "agent.mode": "fast", "cache.answers": False})
    blind = BlindLLM()
    rag._llm = blind
    out = rag.ask("How much did revenue grow?")
    sent = blind.calls[-1][-1]["content"]
    assert isinstance(sent, str) and "Revenue grew 12 percent" in sent
    assert out["pages_read_as"] == "text" and "cannot see images" in out["note"]


def test_q32_traced_llm_never_sends_images_to_a_blind_model(tmp_path):
    img = tmp_path / "p.jpg"
    img.write_bytes(b"\xff\xd8\xff")
    blind = BlindLLM()
    TracedLLM(blind).generate("s", [{"role": "user", "content": [
        {"type": "text", "text": "look:"}, {"type": "image", "path": str(img)}]}])
    assert isinstance(blind.calls[0][0]["content"], str) and "[image:" in blind.calls[0][0]["content"]
    assert flatten("plain") == "plain"


def test_q32_provider_image_formats(tmp_path):
    img = tmp_path / "p.jpg"
    img.write_bytes(b"\xff\xd8\xffdata")
    msg = {"role": "user", "content": [{"type": "text", "text": "Sources:"}, {"type": "image", "path": str(img)}]}
    a = AnthropicLLM._message(msg)["content"]
    assert a[1]["type"] == "image" and a[1]["source"]["media_type"] == "image/jpeg"
    o = OpenAILLM._message(msg)["content"]
    assert o[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    ol = OllamaLLM._message(msg)
    assert ol["content"] == "Sources:" and len(ol["images"]) == 1
    assert AnthropicLLM._message({"role": "user", "content": "x"}) == {"role": "user", "content": "x"}


def test_q32_choosing_the_vision_model(monkeypatch):
    from medley_waters.rag import llm as llm_mod

    seeing = SeeingLLM()
    assert vision_llm(LLMConfig(), seeing) is seeing
    blind = BlindLLM()
    assert vision_llm(LLMConfig(), blind) is None
    hf = llm_mod.HFLLM.__new__(llm_mod.HFLLM)
    v = vision_llm(LLMConfig(), hf, "cpu")
    assert isinstance(v, llm_mod.HFVisionLLM) and v.model == llm_mod.DEFAULT_MODELS["hf_vision_cpu"]
    v2 = vision_llm(LLMConfig(vision_model="Qwen/Qwen3-VL-8B-Instruct"), hf, "cpu")
    assert v2.model == "Qwen/Qwen3-VL-8B-Instruct"


def test_q30_model_class_from_name():
    from medley_waters.rag.visual import model_classes

    assert model_classes("vidore/colqwen2.5-v0.2")[0] == "ColQwen2_5"
    assert model_classes("vidore/colqwen2-v1.0")[0] == "ColQwen2"
    assert model_classes("ModernVBERT/colmodernvbert")[0] == "ColModernVBert"
    assert model_classes("vidore/colSmol-256M")[0] == "ColIdefics3"
    assert model_classes("vidore/colpali-v1.3")[0] == "ColPali"
    with pytest.raises(ValueError, match="colqwen"):
        model_classes("BAAI/bge-small-en-v1.5")


# ---- L-10 command line and P-1 MCP --------------------------------------------------------------
def test_cli_colbert_and_visual_flags(docs, tmp_path, capsys, stanford_colbert):
    from medley_waters.cli import main

    idx = str(tmp_path / "idx")
    assert main(["rag", "index", str(docs), "--index", idx, "--embedder", "hashing", "--reranker", "none",
                 "--llm", "extractive", "--colbert-model", stanford_colbert]) == 0
    out = capsys.readouterr().out
    assert "ColBERT" in out and "token vectors" in out
    assert main(["rag", "info", "--index", idx]) == 0
    assert "colbert:" in capsys.readouterr().out
    assert main(["rag", "search", "scanner error", "--index", idx, "--no-colbert", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert hits and all("colbert" not in h["scores"] for h in hits)
    assert main(["rag", "ask", "scanner error", "--index", idx, "--source", "text", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["answer"]


def test_mcp_exposes_late_interaction_options(docs, tmp_path, stanford_colbert):
    pytest.importorskip("mcp.server.mcpserver")
    import asyncio

    from mcp import Client

    from medley_waters.mcp_server import Workspace, build_server

    Rag.build([str(docs)], tmp_path / "mw-rag-index", **FAST, **{"colbert.enabled": True,
                                                                "colbert.model": stanford_colbert})
    server = build_server(Workspace([tmp_path]))

    async def go():
        async with Client(server) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            res = await c.call_tool("rag_search", {"query": "scanner", "colbert": False, "source": "text"})
            return tools, res

    tools, res = asyncio.run(go())
    for name, params in (("rag_search", {"source", "colbert"}),
                         ("rag_ask", {"source", "colbert", "vision_model"}),
                         ("rag_index", {"colbert", "colbert_model", "visual", "visual_model"})):
        assert params <= set(tools[name].input_schema["properties"]), name
    assert not res.is_error
    data = res.structured_content or json.loads(res.content[0].text)
    data = data.get("result", data)
    assert all("colbert" not in p["scores"] for p in data["passages"])


# ---- real models ---------------------------------------------------------------------------------
@pytest.mark.network
def test_real_colbert_ranks_the_right_chunk(docs, tmp_path):
    try:
        rag = Rag.build([str(docs)], tmp_path / "idx", **FAST, **{"colbert.enabled": True})
    except OSError as exc:  # no network to Hugging Face
        pytest.skip(str(exc))
    rag.config.retrieval.bm25 = False
    rag.config.retrieval.dense = False
    assert "warehouse" in rag.search("what does error E1042 mean")[0]["source"]


@pytest.mark.network
def test_real_colpali_on_a_rendered_page(tmp_path):
    pytest.importorskip("colpali_engine")
    d = tmp_path / "pdfs"
    d.mkdir()
    (d / "a.pdf").write_bytes(_minimal_pdf(["The capital of France is Paris.",
                                            "Bananas are rich in potassium."]))
    try:
        rag = Rag.build([str(d)], tmp_path / "idx", **FAST, **{"visual.enabled": True,
                                                              "visual.device": "cpu"})
    except OSError as exc:
        pytest.skip(str(exc))
    hits = Rag.load(tmp_path / "idx", **{"retrieval.source": "pages"}).search("Which fruit has potassium?")
    assert hits[0]["page"] == 2


def test_q31_eval_counts_the_source_page(pdf_docs, tmp_path):
    rag = Rag.build([str(pdf_docs)], tmp_path / "idx", **FAST, **VIS,
                    **{"retrieval.source": "pages", "chunking.strategy": "page"})
    rep = rag.evaluate(n_questions=3, answers=False)
    assert rep["recall@k"] is not None and rep["recall@k"] > 0
