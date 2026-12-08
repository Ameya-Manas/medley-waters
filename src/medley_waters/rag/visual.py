"""ColPali: search page images instead of extracted text (SPEC Q-30 .. Q-33).

A text pipeline first turns a PDF into text (pypdf), then chunks and embeds that text.
Whatever the extraction loses (tables flattened into a stream of numbers, charts,
diagrams, scanned pages with no text layer, the layout that says which number belongs
to which heading) cannot be found again.

ColPali-family models skip extraction. Each page is rendered as an image and a vision
language model turns it into one vector per image patch (about 700 to 1,000 patches of
a page, 128 numbers each), the same way ColBERT gives one vector per token. A question
is encoded into one vector per query token, and the page score is the same MaxSim:
for every query token, its best matching patch, summed. The answer is then written by a
model that can *see* the retrieved pages (Claude, an OpenAI model, or a local Qwen VL).

Models (``visual.model``, resolved when indexing): ``auto`` takes
``vidore/colqwen2.5-v0.2`` (3B) when a GPU is present and ``ModernVBERT/colmodernvbert``
(250M, usable on a CPU) otherwise. Any checkpoint that colpali-engine loads works: the
class is picked from the name (colqwen2.5, colqwen2, colqwen3, colpali, colsmol,
colidefics3, modernvbert, colgemma).

Rendering uses pypdfium2 (no system packages). Page images are stored as JPEG in
``<index>/pages/`` so the answering model can be shown them; the text layer of each PDF
page is kept too, for models that cannot see images and for citation checks.
"""
from __future__ import annotations

import io
import logging
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger("medley_waters")

_MODELS: dict[tuple, Any] = {}
_LOCK = threading.Lock()
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")

# name fragment -> (model class, processor class) in colpali_engine.models; first match wins
_CLASSES = (
    (("colqwen3.5", "colqwen3_5"), ("ColQwen3_5", "ColQwen3_5Processor")),
    (("colqwen3",), ("ColQwen3", "ColQwen3Processor")),
    (("colqwen2.5omni", "colqwen2_5omni", "colqwen-omni"), ("ColQwen2_5Omni", "ColQwen2_5OmniProcessor")),
    (("colqwen2.5", "colqwen2_5"), ("ColQwen2_5", "ColQwen2_5_Processor")),
    (("colqwen2",), ("ColQwen2", "ColQwen2Processor")),
    (("modernvbert",), ("ColModernVBert", "ColModernVBertProcessor")),
    (("colsmol", "colidefics"), ("ColIdefics3", "ColIdefics3Processor")),
    (("colgemma",), ("ColGemma3", "ColGemmaProcessor3")),
    (("colpali",), ("ColPali", "ColPaliProcessor")),
)


def _need(module: str):
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:  # SPEC I-4
        raise ImportError('Page-image retrieval (ColPali) needs the "visual" extra: '
                          'pip install "medley-waters[visual]"') from exc


def resolve_model(name: str, device: str = "auto") -> str:
    from .config import DEFAULT_VISUAL_CPU, DEFAULT_VISUAL_GPU
    from .embedders import resolve_device

    if name and name != "auto":
        return name
    return DEFAULT_VISUAL_GPU if resolve_device(device) == "cuda" else DEFAULT_VISUAL_CPU


def model_classes(name: str) -> tuple[str, str]:
    low = name.lower()
    for keys, classes in _CLASSES:
        if any(k in low for k in keys):
            return classes
    raise ValueError(f"Cannot tell which ColPali-family model {name!r} is. The name must contain one of: "
                     + ", ".join(k for keys, _ in _CLASSES for k in keys))


# ---- pages ---------------------------------------------------------------------------------
def render_pages(path: Path, dpi: int = 110, max_side: int = 1536):
    """(page number, PIL image, text layer) for every page of a PDF, or the image itself."""
    path = Path(path)
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        Image = _need("PIL.Image")
        img = Image.open(path).convert("RGB")
        img.thumbnail((max_side, max_side))
        yield 1, img, ""
        return
    pdfium = _need("pypdfium2")
    pdf = pdfium.PdfDocument(str(path))
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            try:
                img = page.render(scale=dpi / 72).to_pil().convert("RGB")
                img.thumbnail((max_side, max_side))
                try:
                    tp = page.get_textpage()
                    text = tp.get_text_range() or ""
                    tp.close()
                except Exception:  # a broken text layer must not lose the image
                    text = ""
            finally:
                page.close()
            yield i + 1, img, " ".join(text.replace("\r", "\n").split())
    finally:
        pdf.close()


def jpeg_bytes(img, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# ---- encoder --------------------------------------------------------------------------------
class ColPaliEncoder:
    """Multi-vector embeddings of page images and of queries (one vector per patch/token)."""

    def __init__(self, name: str, device: str = "auto", batch_size: int = 4) -> None:
        self.name = name
        self.device_policy = device
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from .embedders import resolve_device

            device = resolve_device(self.device_policy)
            key = (self.name, device)
            with _LOCK:
                if key not in _MODELS:
                    torch = _need("torch")
                    models = _need("colpali_engine.models")
                    cls_name, proc_name = model_classes(self.name)
                    dtype = torch.bfloat16 if device == "cuda" else torch.float32
                    model = getattr(models, cls_name).from_pretrained(self.name, dtype=dtype)
                    model.to(device).eval()
                    proc = getattr(models, proc_name).from_pretrained(self.name)
                    _MODELS[key] = (model, proc, device)
                self._model = _MODELS[key]
        return self._model

    def _embed(self, batch) -> list[np.ndarray]:
        import torch

        model, _, device = self._load()
        batch = batch.to(device)
        with torch.inference_mode():
            out = model(**batch).float()
        mask = batch["attention_mask"].bool()
        return [out[i][mask[i]].cpu().numpy().astype(np.float32) for i in range(out.shape[0])]

    def encode_images(self, images: list) -> list[np.ndarray]:
        _, proc, _ = self._load()
        vecs: list[np.ndarray] = []
        for s in range(0, len(images), self.batch_size):
            vecs.extend(self._embed(proc.process_images(images[s:s + self.batch_size])))
        return vecs

    def encode_queries(self, texts: list[str]) -> list[np.ndarray]:
        _, proc, _ = self._load()
        vecs: list[np.ndarray] = []
        for s in range(0, len(texts), 16):
            vecs.extend(self._embed(proc.process_queries(texts[s:s + 16])))
        return vecs


def get_encoder(name: str, device: str = "auto", batch_size: int = 4) -> ColPaliEncoder:
    return ColPaliEncoder(name, device, batch_size)


# ---- building the page store ------------------------------------------------------------------
def build_pages(files: list[Path], cfg, folder: Path, old_pages: Optional[list[dict]], old_store,
                say) -> tuple[list[dict], Any, dict]:
    """Render, embed and store the pages of ``files`` (PDFs and images). Pages of a file
    whose content hash is unchanged keep their vectors and image (Q-33)."""
    from .late_interaction import MultiVectorStore
    from .loaders import doc_key
    from .storage import atomic_write_bytes, file_sha256

    v = cfg.visual
    pages_dir = folder / "pages"
    reuse: dict[tuple[str, int], int] = {}
    for row, p in enumerate(old_pages or []):
        reuse[(p["sha"], p["page"])] = row
    records: list[dict] = []
    vectors: list[Optional[np.ndarray]] = []
    todo: list[tuple[int, Any]] = []  # (row, image) still to embed
    failed: dict[str, str] = {}
    encoder = None
    rendered = 0
    for f in files:
        key = doc_key(f)
        try:
            sha = file_sha256(f)
            if old_pages is not None and old_store is not None and any(k[0] == sha for k in reuse):
                kept = sorted((k[1], r) for k, r in reuse.items() if k[0] == sha)
                for page, r in kept:
                    rec = dict(old_pages[r])
                    rec.update(doc_id=key, source=str(f.resolve()), title=f.name)
                    records.append(rec)
                    vectors.append(old_store.item(r))
                continue
            for page, img, text in render_pages(f, v.dpi, v.max_image_side):
                name = f"{sha[:16]}-{page}.jpg"
                atomic_write_bytes(pages_dir / name, jpeg_bytes(img))
                records.append({"page_id": f"page:{sha[:12]}:{page}", "doc_id": key, "source": str(f.resolve()),
                                "title": f.name, "page": page, "image": f"pages/{name}", "text": text,
                                "sha": sha, "width": img.width, "height": img.height})
                vectors.append(None)
                todo.append((len(records) - 1, img))
                rendered += 1
                if len(todo) >= 64:  # embed as we go so rendered pages don't pile up in memory
                    encoder = encoder or get_encoder(v.model, v.device, v.batch_size)
                    _embed_todo(encoder, todo, vectors, say, len(records))
        except ImportError:
            raise
        except Exception as exc:
            failed[key] = f"{type(exc).__name__}: {exc}"
            log.warning("Could not render %s: %s", f, exc)
    if todo:
        encoder = encoder or get_encoder(v.model, v.device, v.batch_size)
        _embed_todo(encoder, todo, vectors, say, len(records))
    # drop records whose file failed half way, and images nobody uses any more
    keep = [i for i, r in enumerate(records) if r["doc_id"] not in failed and vectors[i] is not None]
    records = [records[i] for i in keep]
    vectors = [vectors[i] for i in keep]
    used = {Path(r["image"]).name for r in records}
    if pages_dir.exists():
        for img in pages_dir.glob("*.jpg"):
            if img.name not in used:
                try:
                    img.unlink()
                except OSError:
                    pass
    dim = vectors[0].shape[1] if vectors else 128
    store = MultiVectorStore.from_items(vectors, dim)
    report = {"pages": len(records), "rendered": rendered, "reused": len(records) - rendered,
              "failed": failed, "model": v.model, "tokens_per_page": round(store.n_tokens / max(1, len(records)))}
    return records, store, report


def _embed_todo(encoder, todo, vectors, say, total) -> None:
    say(f"ColPali: embedding {len(todo)} page images with {encoder.name} ({total} pages so far)")
    rows = [r for r, _ in todo]
    for r, vec in zip(rows, encoder.encode_images([img for _, img in todo])):
        vectors[r] = vec
    todo.clear()
