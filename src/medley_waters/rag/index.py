"""Building and updating a RAG index (SPEC Q-8, Q-9).

An index is a folder (default ``mw-rag-index``)::

    config.yaml      the RagConfig it was built with (ask/serve reuse it)
    manifest.json    every document: content hash, size, mtime, number of chunks
    chunks.jsonl     one chunk per line, row order = vector order
    vectors.npy      dense vectors (float32, normalised); absent when dense retrieval is off
    bm25.npz, bm25_vocab.json   keyword index; absent when BM25 is off
    colbert-<id>_tokens.npy, _offsets.npy (_centroids, _codes)   ColBERT token vectors (Q-27)
    pages.jsonl, pages-<id>_tokens.npy, _offsets.npy, pages/*.jpg   ColPali pages (Q-30)
    cache.sqlite     answer cache and conversation memory (Q-12, Q-13)

Indexing is incremental: a file whose size and modification time are unchanged is not
read again, a file whose content hash is unchanged is not re-parsed, and a chunk whose
text was already embedded reuses its vector. Only new or changed documents are parsed,
chunked and embedded; deleted documents drop out. The fingerprint (a hash of every
document hash and the index settings) changes whenever the content does, which is what
invalidates the answer cache.

Parsing and chunking run as Ray tasks, and embedding as a Ray Data actor pool (one model
per actor, on a GPU each when the cluster has them), once a corpus is large enough to
gain from it (``indexing.parallel``).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .bm25 import BM25Index
from .chunking import Chunk, chunk_document, search_text
from .config import RagConfig, dump_yaml, load_yaml
from .embedders import embedder_from_config
from .loaders import discover, parse_many
from .storage import atomic_write_bytes, atomic_write_json, atomic_write_text, file_sha256, read_json, text_sha

log = logging.getLogger("medley_waters")
FORMAT_VERSION = 1


def _parse_and_chunk(paths: list[str], cfg_dict: dict) -> list[dict]:
    """Worker body (local or Ray task): parse files and chunk them."""
    cfg = RagConfig.from_dict(cfg_dict)
    out = []
    for path, doc, error in parse_many(paths, cfg.documents.csv_rows_per_doc):
        if doc is None:
            out.append({"path": path, "error": error})
            continue
        chunks = chunk_document(doc, cfg.chunking)
        out.append({"path": path, "doc_id": doc.doc_id, "title": doc.title,
                     "chunks": [asdict(c) for c in chunks]})
    return out


def _use_ray(cfg: RagConfig, n_items: int, threshold: int) -> bool:
    mode = cfg.indexing.parallel
    if mode == "off":
        return False
    if mode == "on":
        return True
    return n_items >= threshold


def _ensure_ray() -> None:
    import ray

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False,
                 logging_level=logging.ERROR)


def _cluster_gpus() -> float:
    from ..devices import cluster_gpus

    return cluster_gpus()


class RagIndex:
    """Chunks, vectors and keyword index of one folder (load with ``RagIndex.load``)."""

    def __init__(self, folder: Path, config: RagConfig) -> None:
        self.folder = Path(folder)
        self.config = config
        self.chunks: list[Chunk] = []
        self.vectors: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Index] = None
        self.manifest: dict[str, Any] = {"files": {}}
        self._store = None
        self._embedder = None
        self._by_id: Optional[dict[str, Chunk]] = None
        self._row: Optional[dict[str, int]] = None
        self.colbert = None          # MultiVectorStore of chunk token vectors (Q-27)
        self.pages: list[dict] = []  # ColPali page records (Q-30)
        self.page_store = None       # MultiVectorStore of page patch vectors

    # ---- loading ----------------------------------------------------------------
    @classmethod
    def exists(cls, folder: str | os.PathLike) -> bool:
        return (Path(folder) / "manifest.json").exists()

    @classmethod
    def load(cls, folder: str | os.PathLike, overrides: Optional[dict] = None) -> "RagIndex":
        folder = Path(folder)
        if not cls.exists(folder):
            raise FileNotFoundError(f"No RAG index in {folder}. Build one with: mw rag index DOCS "
                                    f"--index {folder}")
        cfg = RagConfig.from_dict(load_yaml(folder / "config.yaml"))
        stored_sig = cfg.index_signature()
        if overrides:
            cfg.update(overrides)
            if cfg.index_signature() != stored_sig:
                raise ValueError("These settings change how documents are chunked or embedded; "
                                 "re-run `mw rag index` with them instead of passing them to ask")
        self = cls(folder, cfg)
        self.manifest = read_json(folder / "manifest.json", {"files": {}})
        self.chunks = []
        with open(folder / "chunks.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.chunks.append(Chunk(**json.loads(line)))
        if (folder / "vectors.npy").exists():
            self.vectors = np.load(folder / "vectors.npy")
        if cfg.retrieval.bm25:
            self.bm25 = BM25Index.load(folder) or BM25Index().fit([search_text(c) for c in self.chunks])
        from .late_interaction import MultiVectorStore

        stores = self.manifest.get("stores", {})
        if cfg.colbert.enabled and stores.get("colbert"):
            self.colbert = MultiVectorStore.load(folder, stores["colbert"])
        if cfg.visual.enabled and stores.get("pages") and (folder / "pages.jsonl").exists():
            with open(folder / "pages.jsonl", encoding="utf-8") as fh:
                self.pages = [json.loads(line) for line in fh if line.strip()]
            self.page_store = MultiVectorStore.load(folder, stores["pages"])
        return self

    # ---- accessors -----------------------------------------------------------------
    @property
    def fingerprint(self) -> str:
        return self.manifest.get("fingerprint", "")

    def chunk(self, chunk_id: str) -> Optional[Chunk]:
        if self._by_id is None:
            self._by_id = {c.chunk_id: c for c in self.chunks}
        return self._by_id.get(chunk_id)

    def chunk_row(self, chunk_id: str) -> Optional[int]:
        if self._row is None:
            self._row = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        return self._row.get(chunk_id)

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = embedder_from_config(self.config)
        return self._embedder

    @property
    def store(self):
        if self._store is None and self.vectors is not None:
            from .store import VectorStore

            self._store = VectorStore(self.vectors, self.config.store.vector_store)
        return self._store

    def info(self) -> dict[str, Any]:
        files = self.manifest.get("files", {})
        return {
            "index": str(self.folder),
            "documents": len(files),
            "chunks": len(self.chunks),
            "embedding_model": self.config.embedding.model if self.vectors is not None else None,
            "dimensions": int(self.vectors.shape[1]) if self.vectors is not None and self.vectors.ndim == 2 else None,
            "bm25": self.bm25 is not None,
            "contextual": self.config.contextual.enabled,
            "colbert": ({"model": self.config.colbert.model, "tokens": self.colbert.n_tokens,
                         "dim": int(self.colbert.tokens.shape[1]) if self.colbert.n_tokens else None,
                         "centroids": None if self.colbert.centroids is None else len(self.colbert.centroids)}
                        if self.colbert is not None else None),
            "pages": ({"model": self.config.visual.model, "pages": len(self.pages),
                       "documents": len({p["doc_id"] for p in self.pages}),
                       "vectors": self.page_store.n_tokens if self.page_store is not None else 0}
                      if self.config.visual.enabled else None),
            "contextualized_chunks": sum(1 for c in self.chunks if c.meta.get("context")),
            "vector_store": (self.store.kind if self.store is not None else None),
            "fingerprint": self.fingerprint,
            "updated": self.manifest.get("updated"),
            "sources": self.config.documents.paths,
            "failed": self.manifest.get("failed", {}),
        }

    # ---- building --------------------------------------------------------------------
    @classmethod
    def build(cls, folder: str | os.PathLike, config: RagConfig,
              progress: Optional[Callable[[str], None]] = None, llm=None,
              known: Optional[dict[str, np.ndarray]] = None) -> tuple["RagIndex", dict]:
        """Create or incrementally update the index in ``folder``. Returns (index, report).
        ``known`` holds vectors by the text they stand for, from the same embedding model (Q-49)."""
        folder = Path(folder)
        say = progress or (lambda msg: log.info(msg))
        t0 = time.time()
        old: Optional[RagIndex] = None
        if cls.exists(folder):
            try:
                old = cls.load(folder)
            except Exception as exc:  # unreadable or older format: rebuild from scratch
                log.warning("Rebuilding the index in %s: %s", folder, exc)
        if not config.documents.paths:
            raise ValueError("No documents given. Pass files or folders, e.g. mw rag index ./docs")
        if config.visual.enabled:  # "auto" becomes a concrete model, stored with the index
            from .visual import resolve_model

            config.visual.model = resolve_model(config.visual.model, config.visual.device)
        files = discover(config.documents.paths, config.documents.extensions,
                         config.documents.exclude, config.documents.recursive)
        visual_files = (discover(config.documents.paths, config.visual.extensions, config.documents.exclude,
                                 config.documents.recursive) if config.visual.enabled else [])
        if not files and not visual_files:
            raise ValueError(f"No supported documents found in {', '.join(config.documents.paths)} "
                             f"(types: {', '.join(config.documents.extensions)})")
        same_settings = old is not None and old.config.index_signature() == config.index_signature() \
            and old.manifest.get("format") == FORMAT_VERSION
        old_files = old.manifest.get("files", {}) if same_settings else {}

        # 1. which files changed? (size+mtime first, content hash only when those differ)
        unchanged, changed, entries = [], [], {}
        for f in files:
            key = f.resolve().as_posix()
            st = f.stat()
            prev = old_files.get(key)
            if prev and prev["size"] == st.st_size and prev["mtime"] == st.st_mtime_ns:
                unchanged.append(key)
                entries[key] = prev
                continue
            sha = file_sha256(f)
            if prev and prev["sha"] == sha:
                unchanged.append(key)
                entries[key] = {**prev, "size": st.st_size, "mtime": st.st_mtime_ns}
                continue
            changed.append(str(f))
            entries[key] = {"sha": sha, "size": st.st_size, "mtime": st.st_mtime_ns}
        current = set(entries)
        removed = [k for k in (old.manifest.get("files", {}) if old else {}) if k not in current]
        say(f"{len(files)} documents: {len(changed)} new or changed, {len(unchanged)} unchanged, "
            f"{len(removed)} removed")

        # 2. parse + chunk the changed files
        parsed = cls._parse(changed, config, say)
        failed: dict[str, str] = {}
        new_chunks: dict[str, list[Chunk]] = {}
        for item in parsed:
            if "error" in item:
                key = Path(item["path"]).resolve().as_posix()
                failed[key] = item["error"]
                entries.pop(key, None)
                log.warning("Could not read %s: %s", item["path"], item["error"])
                continue
            new_chunks[item["doc_id"]] = [Chunk(**c) for c in item["chunks"]]
            entries[item["doc_id"]]["chunks"] = len(item["chunks"])
            entries[item["doc_id"]]["title"] = item.get("title", "")

        # 3. assemble chunks: unchanged documents keep theirs, in their old order
        chunks: list[Chunk] = []
        keep = set(unchanged)
        if old is not None and same_settings:
            for c in old.chunks:
                if c.doc_id in keep:
                    chunks.append(c)
        for doc_id in sorted(new_chunks):
            chunks.extend(new_chunks[doc_id])

        # 3b. contextual retrieval: an LLM situates each new chunk in its document (Q-21)
        contexts = None
        if config.contextual.enabled and chunks:
            from .contextual import contextualize

            contexts = contextualize(chunks, {k: v["sha"] for k, v in entries.items()}, config,
                                     folder, say, llm=llm)

        # vectors are reused by the exact text that was embedded (context + chunk)
        reuse_rows: list[int] = []  # old row for each chunk, -1 = needs a vector
        old_by_text: dict[str, int] = {}
        if old is not None:
            same_embedder = (old.config.embedding.model == config.embedding.model
                             and old.vectors is not None and config.retrieval.dense)
            if same_embedder:
                for i, c in enumerate(old.chunks):
                    old_by_text.setdefault(text_sha(search_text(c)), i)
        for c in chunks:
            reuse_rows.append(old_by_text.get(text_sha(search_text(c)), -1))
        # 4. vectors: reuse what was embedded before, embed the rest
        vectors = None
        n_new = 0
        if config.retrieval.dense and chunks:
            known = known or {}
            need = [i for i, r in enumerate(reuse_rows) if r < 0 and search_text(chunks[i]) not in known]
            n_new = len(need)
            fresh = cls._embed([search_text(chunks[i]) for i in need], config, say) if need else None
            dim = (fresh.shape[1] if fresh is not None else len(next(iter(known.values()))) if known
                   else old.vectors.shape[1])
            vectors = np.zeros((len(chunks), dim), dtype=np.float32)
            for i, r in enumerate(reuse_rows):
                if r >= 0:
                    vectors[i] = old.vectors[r]
                elif (text := search_text(chunks[i])) in known:
                    vectors[i] = known[text]
            if fresh is not None:
                vectors[need] = fresh
        say(f"{len(chunks)} chunks ({n_new} embedded now, {len(chunks) - n_new} reused)")

        # 5. keyword index
        bm25 = BM25Index().fit([search_text(c) for c in chunks]) if config.retrieval.bm25 else None

        # 5b. ColBERT token vectors (Q-27), reused by text like the dense vectors
        colbert, colbert_report = None, None
        if config.colbert.enabled:
            colbert, colbert_report = cls._build_colbert(chunks, config, old, say)

        # 5c. ColPali page images (Q-30)
        pages, page_store, pages_report = [], None, None
        if config.visual.enabled:
            from .visual import build_pages

            same_visual = (old is not None and old.page_store is not None
                           and old.config.index_signature().get("visual") == config.index_signature().get("visual"))
            pages, page_store, pages_report = build_pages(
                visual_files, config, folder, old.pages if same_visual else None,
                old.page_store if same_visual else None, say)

        # 6. write everything, each file atomically, the manifest last
        folder.mkdir(parents=True, exist_ok=True)
        sig = config.index_signature()
        h = hashlib.sha256(json.dumps(sig, sort_keys=True).encode())
        for k in sorted(entries):
            h.update(f"{k}:{entries[k]['sha']}".encode())
        for doc_id, sha in sorted({(p["doc_id"], p["sha"]) for p in pages}):
            h.update(f"page:{doc_id}:{sha}".encode())
        fingerprint = h.hexdigest()[:20]
        if pages_report:
            failed.update(pages_report["failed"])
        # Multi-vector stores get a new file name per content version: a reader that has the
        # old files memory-mapped (Windows locks those) never blocks writing the new ones.
        stores = {}
        def saved(prefix: str, store) -> bool:  # same content version already on disk
            need = ["_tokens", "_offsets"] + (["_centroids", "_codes"] if store.centroids is not None else [])
            return all((folder / f"{prefix}{n}.npy").exists() for n in need)

        if colbert is not None:
            stores["colbert"] = f"colbert-{fingerprint[:10]}"
            if not saved(stores["colbert"], colbert):
                colbert.save(folder, stores["colbert"])
        if page_store is not None:
            stores["pages"] = f"pages-{fingerprint[:10]}"
            if not saved(stores["pages"], page_store):
                page_store.save(folder, stores["pages"])
            atomic_write_text(folder / "pages.jsonl",
                              "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages))
        manifest = {"format": FORMAT_VERSION, "signature": sig, "files": entries,
                    "fingerprint": fingerprint, "failed": failed, "stores": stores,
                    "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
        atomic_write_text(folder / "chunks.jsonl",
                          "".join(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in chunks))
        if vectors is not None:
            import io

            buf = io.BytesIO()
            np.save(buf, vectors)
            atomic_write_bytes(folder / "vectors.npy", buf.getvalue())
        elif (folder / "vectors.npy").exists():
            (folder / "vectors.npy").unlink()
        if bm25 is not None:
            bm25.save(folder)
        dump_yaml(config, folder / "config.yaml")
        atomic_write_json(folder / "manifest.json", manifest)
        if old is not None:  # let go of the old memory maps so that Windows can delete them
            old.colbert = old.page_store = None
            import gc

            gc.collect()
        cls._drop_old_stores(folder, set(stores.values()))

        index = cls.load(folder)
        report = {"documents": len(entries), "changed": len(changed), "unchanged": len(unchanged),
                  "removed": len(removed), "failed": failed, "chunks": len(chunks), "embedded": n_new,
                  "reused_vectors": len(chunks) - n_new if vectors is not None else 0,
                  "fingerprint": manifest["fingerprint"],
                  "content_changed": old is None or old.fingerprint != manifest["fingerprint"],
                  "contexts": contexts, "colbert": colbert_report, "pages": pages_report,
                  "seconds": round(time.time() - t0, 2)}
        return index, report

    @staticmethod
    def _drop_old_stores(folder: Path, keep: set[str]) -> None:
        for f in list(folder.glob("colbert-*.npy")) + list(folder.glob("pages-*.npy")):
            if f.name.rsplit("_", 1)[0] not in keep:
                try:
                    f.unlink()
                except OSError:  # still memory-mapped by a reader (Windows): next time
                    pass

    @classmethod
    def _build_colbert(cls, chunks: list[Chunk], config: RagConfig, old, say):
        """Token vectors for every chunk; chunks whose text was encoded before (same model
        and window) reuse them (Q-9, Q-27)."""
        from .late_interaction import MultiVectorStore, encode_documents_ray, encoder_from_config

        c = config.colbert
        reuse: dict[str, int] = {}
        if (old is not None and old.colbert is not None and old.config.colbert.model == c.model
                and old.config.colbert.document_length == c.document_length):
            for i, ch in enumerate(old.chunks):
                reuse.setdefault(text_sha(search_text(ch)), i)
        rows = [reuse.get(text_sha(search_text(ch)), -1) for ch in chunks]
        need = [i for i, r in enumerate(rows) if r < 0]
        fresh: list = []
        if need:
            texts = [search_text(chunks[i]) for i in need]
            if _use_ray(config, len(texts), config.indexing.min_chunks_for_ray):
                _ensure_ray()
                fresh = encode_documents_ray(texts, config, say)
            else:
                say(f"ColBERT: encoding {len(texts)} chunks with {c.model}")
                fresh = encoder_from_config(config).encode_documents(texts)
        new_iter = iter(fresh)
        items = [old.colbert.item(r) if r >= 0 else next(new_iter) for r in rows]
        dim = items[0].shape[1] if items else None
        store = MultiVectorStore.from_items(items, dim)
        if c.search == "centroid" or (c.search == "auto" and store.n_tokens > c.exact_max_tokens):
            say(f"ColBERT: clustering {store.n_tokens} token vectors for centroid search")
            store.train_centroids()
        report = {"model": c.model, "encoded": len(need), "reused": len(chunks) - len(need),
                  "tokens": store.n_tokens,
                  "tokens_per_chunk": round(store.n_tokens / max(1, len(chunks)), 1),
                  "centroids": None if store.centroids is None else len(store.centroids)}
        return store, report

    # ---- parallel steps -------------------------------------------------------------
    @staticmethod
    def _parse(paths: list[str], config: RagConfig, say) -> list[dict]:
        if not paths:
            return []
        cfg_dict = config.to_dict()
        if not _use_ray(config, len(paths), config.indexing.min_files_for_ray):
            return _parse_and_chunk(paths, cfg_dict)
        import ray

        _ensure_ray()
        size = max(1, config.indexing.files_per_task)
        task = ray.remote(num_cpus=1)(_parse_and_chunk)
        refs = [task.remote(paths[i:i + size], cfg_dict) for i in range(0, len(paths), size)]
        say(f"Parsing {len(paths)} documents in {len(refs)} Ray tasks")
        out: list[dict] = []
        for part in ray.get(refs):
            out.extend(part)
        return out

    @staticmethod
    def _embed(texts: list[str], config: RagConfig, say) -> np.ndarray:
        e = config.embedding
        if not _use_ray(config, len(texts), config.indexing.min_chunks_for_ray):
            say(f"Embedding {len(texts)} chunks with {e.model}")
            return embedder_from_config(config).encode_documents(texts)
        import ray

        from .embedders import RayEmbedActor

        _ensure_ray()
        gpus = _cluster_gpus() if e.device != "cpu" else 0
        cpus = int(ray.cluster_resources().get("CPU", 1))
        if gpus >= 1:
            actors, opts = int(gpus), {"num_gpus": 1, "num_cpus": 1}
        else:
            per = min(4, max(1, cpus))
            actors, opts = max(1, cpus // per), {"num_cpus": per}
        say(f"Embedding {len(texts)} chunks with {e.model} on {actors} Ray actor(s)"
            f"{' with a GPU each' if gpus >= 1 else ''}")
        ds = ray.data.from_items([{"key": i, "text": t} for i, t in enumerate(texts)])
        ds = ds.map_batches(RayEmbedActor, fn_constructor_args=(e.model, e.batch_size,
                                                                 e.query_instruction, e.device),
                            batch_size=max(e.batch_size * 4, 64), concurrency=actors, **opts)
        rows = ds.take_all()
        out = None
        for r in rows:
            v = np.asarray(r["vector"], dtype=np.float32)
            if out is None:
                out = np.zeros((len(texts), v.shape[0]), dtype=np.float32)
            out[int(r["key"])] = v
        return out
