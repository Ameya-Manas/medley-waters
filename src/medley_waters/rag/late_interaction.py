"""Late interaction: ColBERT text retrieval and the MaxSim engine (SPEC Q-25 .. Q-29).

A normal embedder squeezes a whole chunk into ONE vector before it ever sees the
question. A cross-encoder reads question and chunk together, which is accurate but
must run the model on every (question, chunk) pair at query time. ColBERT sits between
the two:

1. Every token of every chunk gets its own small vector (96 or 128 numbers), computed
   once, at indexing time, in context (the token "bank" in "river bank" and in "bank
   loan" gets different vectors).
2. At query time only the question is run through the model: one vector per query
   token (32 by default; short questions are padded with [MASK] tokens, which the
   model learned to use as soft query expansion).
3. The score of a chunk is **MaxSim**: for each query token, the similarity of its best
   matching chunk token, summed over the query tokens::

       score(q, d) = sum_i  max_j  q_i . d_j

   So every query term must find a good partner somewhere in the chunk; the
   interaction is "late" because it happens after both sides were encoded separately.

Storage: all token vectors of all chunks, stacked in one float16 matrix, plus an offset
array that says where each chunk starts. Search is exact (one matrix product with all
stored tokens, then a per-chunk max) up to ``colbert.exact_max_tokens``; beyond that a
PLAID-style first stage (k-means centroids of the token vectors, an inverted list per
centroid) picks candidate chunks and only those are scored exactly.

The encoder is written out here, on plain ``transformers``, instead of importing
PyLate: PyLate pins exact torch and sentence-transformers versions, and the few steps
below are what the technique is. It reads both checkpoint formats: PyLate's
(``modules.json`` + ``N_Dense`` projection layers) and the original Stanford one
(``artifact.metadata`` + a ``linear`` layer). It gives the same vectors as PyLate.

ColPali (``visual.py``) uses the same MaxSim store for page images.
"""
from __future__ import annotations

import json
import logging
import string
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger("medley_waters")

_ENCODERS: dict[tuple, "ColBERTEncoder"] = {}
_LOCK = threading.Lock()


def _hub_file(name: str, filename: str) -> Optional[str]:
    """Path of ``filename`` in a local folder or a Hugging Face repo, None if absent."""
    local = Path(name)
    if local.is_dir():
        p = local / filename
        return str(p) if p.exists() else None
    from transformers.utils import cached_file

    try:
        return cached_file(name, filename, _raise_exceptions_for_missing_entries=False,
                           _raise_exceptions_for_connection_errors=False)
    except OSError:
        return None


def _load_state(folder_file_prefix: str, name: str) -> dict:
    """The tensors of ``<prefix>model.safetensors`` (or ``pytorch_model.bin``)."""
    path = _hub_file(name, folder_file_prefix + "model.safetensors")
    if path:
        from safetensors.torch import load_file

        return load_file(path)
    path = _hub_file(name, folder_file_prefix + "pytorch_model.bin")
    if path:
        import torch

        return torch.load(path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"{name}: no weights in {folder_file_prefix or 'the repository root'}")


class ColBERTEncoder:
    """Token-level encoder of a ColBERT checkpoint (queries and documents)."""

    def __init__(self, name: str, device: str = "auto", batch_size: int = 32,
                 query_length: Optional[int] = None, document_length: Optional[int] = None) -> None:
        self.name = name
        self.device_policy = device
        self.batch_size = batch_size
        self._query_length = query_length
        self._document_length = document_length
        self._ready = False

    # ---- loading --------------------------------------------------------------------
    def _load(self) -> None:
        if self._ready:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # SPEC I-4
            raise ImportError('ColBERT needs the "rag" extra: pip install "medley-waters[rag]"') from exc
        from .embedders import resolve_device

        self.device = resolve_device(self.device_policy)
        name = self.name
        modules_path = _hub_file(name, "modules.json")
        layers: list[dict] = []
        settings: dict[str, Any] = {}
        subfolder = ""
        if modules_path:  # PyLate / sentence-transformers layout
            modules = json.loads(Path(modules_path).read_text(encoding="utf-8"))
            subfolder = modules[0].get("path", "") if modules else ""
            for m in modules[1:]:
                if "Dense" not in m.get("type", ""):
                    raise ValueError(f"{name}: unsupported module {m.get('type')} in modules.json")
                folder = m["path"].rstrip("/") + "/"
                cfg = json.loads(Path(_hub_file(name, folder + "config.json")).read_text(encoding="utf-8"))
                act = str(cfg.get("activation_function", "Identity"))
                if not act.endswith("Identity"):
                    raise ValueError(f"{name}: projection activation {act} is not supported")
                layers.append({"state": _load_state(folder, name), "residual": bool(cfg.get("use_residual")),
                               "in": cfg["in_features"], "out": cfg["out_features"]})
            st_path = _hub_file(name, "config_sentence_transformers.json")
            st = json.loads(Path(st_path).read_text(encoding="utf-8")) if st_path else {}
            settings = {"query_prefix": st.get("query_prefix", "[Q] "),
                        "document_prefix": st.get("document_prefix", "[D] "),
                        "query_length": st.get("query_length"), "document_length": st.get("document_length"),
                        "do_query_expansion": st.get("do_query_expansion", True),
                        "attend_to_expansion_tokens": st.get("attend_to_expansion_tokens", False),
                        "skiplist_words": st.get("skiplist_words")}
        else:  # Stanford ColBERT layout: BERT weights plus "linear.weight" in one file
            meta_path = _hub_file(name, "artifact.metadata")
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if meta_path else {}
            state = _load_state("", name)
            if "linear.weight" not in state:
                raise ValueError(f"{name} is not a ColBERT checkpoint (no projection layer). Use a "
                                 "ColBERT model, e.g. answerdotai/answerai-colbert-small-v1 or "
                                 "lightonai/LateOn")
            w = state["linear.weight"]
            layers.append({"state": {"linear.weight": w}, "residual": False, "in": w.shape[1], "out": w.shape[0]})
            settings = {"query_prefix": meta.get("query_token_id", "[unused0]"),
                        "document_prefix": meta.get("doc_token_id", "[unused1]"),
                        "query_length": meta.get("query_maxlen"), "document_length": meta.get("doc_maxlen"),
                        "do_query_expansion": True,
                        "attend_to_expansion_tokens": meta.get("attend_to_mask_tokens", False),
                        "skiplist_words": None}
        tok = AutoTokenizer.from_pretrained(name, subfolder=subfolder) if subfolder else AutoTokenizer.from_pretrained(name)
        from transformers.utils import logging as hf_logging

        level = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()  # the Stanford layout's linear.weight is not a BERT
        try:                              # weight; transformers would list it as "unexpected"
            model = (AutoModel.from_pretrained(name, subfolder=subfolder) if subfolder
                     else AutoModel.from_pretrained(name))
        finally:
            hf_logging.set_verbosity(level)
        model.to(self.device).eval()
        # Queries are padded with [MASK] (query expansion); decoder models use EOS.
        if tok.mask_token_id is not None:
            tok.pad_token_id = tok.mask_token_id
        elif tok.eos_token_id is not None:
            tok.pad_token_id = tok.eos_token_id
        self.tokenizer, self.model = tok, model
        self.projections = []
        for layer in layers:
            lin = torch.nn.Linear(layer["in"], layer["out"], bias="linear.bias" in layer["state"])
            lin.weight.data = layer["state"]["linear.weight"].float()
            if "linear.bias" in layer["state"]:
                lin.bias.data = layer["state"]["linear.bias"].float()
            res = None
            if layer["residual"] and layer["in"] != layer["out"]:
                res = torch.nn.Linear(layer["in"], layer["out"], bias=False)
                res.weight.data = layer["state"]["residual.weight"].float()
            self.projections.append((lin.to(self.device), layer["residual"],
                                     res.to(self.device) if res is not None else None))
        self.query_length = self._query_length or settings["query_length"] or 32
        self.document_length = self._document_length or settings["document_length"] or 180
        self.expand = bool(settings["do_query_expansion"])
        self.attend_expansion = bool(settings["attend_to_expansion_tokens"]) and self.expand
        self.query_prefix_id = tok.convert_tokens_to_ids(settings["query_prefix"]) if settings["query_prefix"] else None
        self.doc_prefix_id = (tok.convert_tokens_to_ids(settings["document_prefix"])
                              if settings["document_prefix"] else None)
        words = settings["skiplist_words"] if settings["skiplist_words"] is not None else list(string.punctuation)
        # (a punctuation mark missing from the vocabulary would map to [UNK]; keep [UNK] tokens)
        self.skiplist = {tok.convert_tokens_to_ids(w) for w in words} - {tok.unk_token_id}
        self.dim = self.projections[-1][0].out_features
        self._ready = True

    # ---- encoding --------------------------------------------------------------------
    def _project(self, hidden):
        for lin, residual, res in self.projections:
            out = lin(hidden)
            if residual:
                out = out + (res(hidden) if res is not None else hidden)
            hidden = out
        return hidden

    def _run(self, ids_batch: list[list[int]], attention: list[list[int]], keep: list[list[bool]]) -> list[np.ndarray]:
        import torch

        width = max(len(x) for x in ids_batch)
        pad = self.tokenizer.pad_token_id or 0
        ids = torch.full((len(ids_batch), width), pad, dtype=torch.long)
        att = torch.zeros((len(ids_batch), width), dtype=torch.long)
        for i, (x, a) in enumerate(zip(ids_batch, attention)):
            ids[i, :len(x)] = torch.tensor(x)
            att[i, :len(a)] = torch.tensor(a)
        kwargs = {"input_ids": ids.to(self.device), "attention_mask": att.to(self.device)}
        if "token_type_ids" in self.tokenizer.model_input_names and \
                getattr(self.model.config, "type_vocab_size", 0):
            kwargs["token_type_ids"] = torch.zeros_like(kwargs["input_ids"])
        with torch.inference_mode():
            hidden = self.model(**kwargs).last_hidden_state
            emb = torch.nn.functional.normalize(self._project(hidden).float(), p=2, dim=-1)
        out = []
        for i, k in enumerate(keep):
            mask = torch.zeros(width, dtype=torch.bool)
            mask[:len(k)] = torch.tensor(k)
            out.append(emb[i][mask.to(emb.device)].cpu().numpy().astype(np.float32))
        return out

    def _wrap(self) -> tuple[list[int], list[int]]:
        """Special tokens around a text, e.g. ([CLS], [SEP]) for BERT-style tokenizers."""
        specials = self.tokenizer("", add_special_tokens=True)["input_ids"]
        return (specials[:1], specials[1:]) if specials else ([], [])

    def _with_prefix(self, body: list[int], prefix_id: Optional[int]) -> list[int]:
        head, tail = self._wrap()
        # the [Q] / [D] marker goes right after [CLS]
        return head + ([prefix_id] if prefix_id is not None else []) + list(body) + tail

    def encode_queries(self, texts: list[str]) -> list[np.ndarray]:
        """One (n_tokens, dim) array per query. Short queries are padded with [MASK]
        to ``query_length`` and the padding tokens are kept: query expansion."""
        self._load()
        out: list[np.ndarray] = []
        special = sum(map(len, self._wrap()))
        room = self.query_length - special - (1 if self.query_prefix_id is not None else 0)
        for start in range(0, len(texts), self.batch_size):
            ids_b, att_b, keep_b = [], [], []
            for t in texts[start:start + self.batch_size]:
                body = self.tokenizer(t, add_special_tokens=False, truncation=False, verbose=False)["input_ids"][:max(1, room)]
                ids = self._with_prefix(body, self.query_prefix_id)
                att = [1] * len(ids)
                if self.expand and len(ids) < self.query_length:
                    n = self.query_length - len(ids)
                    ids = ids + [self.tokenizer.pad_token_id] * n
                    att = att + [1 if self.attend_expansion else 0] * n
                ids_b.append(ids)
                att_b.append(att)
                keep_b.append([True] * len(ids) if self.expand else [a == 1 for a in att])
            out.extend(self._run(ids_b, att_b, keep_b))
        return out

    def encode_documents(self, texts: list[str]) -> list[np.ndarray]:
        """One (n_tokens, dim) array per document, punctuation tokens dropped. A document
        longer than ``document_length`` is encoded in consecutive windows and the token
        vectors of every window are kept (MaxSim does not care how many there are)."""
        self._load()
        special = sum(map(len, self._wrap()))
        room = max(8, self.document_length - special - (1 if self.doc_prefix_id is not None else 0))
        windows: list[tuple[int, list[int]]] = []  # (document number, token ids)
        for d, t in enumerate(texts):
            body = self.tokenizer(t, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            for s in range(0, max(1, len(body)), room):
                windows.append((d, self._with_prefix(body[s:s + room], self.doc_prefix_id)))
        order = sorted(range(len(windows)), key=lambda i: -len(windows[i][1]))  # less padding
        vecs: list[Optional[np.ndarray]] = [None] * len(windows)
        for start in range(0, len(order), self.batch_size):
            part = order[start:start + self.batch_size]
            ids_b = [windows[i][1] for i in part]
            att_b = [[1] * len(x) for x in ids_b]
            keep_b = [[tid not in self.skiplist for tid in x] for x in ids_b]
            for i, v in zip(part, self._run(ids_b, att_b, keep_b)):
                vecs[i] = v
        per_doc: list[list[np.ndarray]] = [[] for _ in texts]
        for (d, _), v in zip(windows, vecs):
            per_doc[d].append(v)
        return [np.concatenate(p, axis=0) if p else np.zeros((0, self.dim), np.float32) for p in per_doc]


def get_encoder(name: str, device: str = "auto", batch_size: int = 32, query_length=None,
                document_length=None) -> ColBERTEncoder:
    key = (name, device, query_length, document_length)
    with _LOCK:
        if key not in _ENCODERS:
            _ENCODERS[key] = ColBERTEncoder(name, device, batch_size, query_length, document_length)
        enc = _ENCODERS[key]
    enc.batch_size = batch_size
    return enc


def encoder_from_config(cfg) -> ColBERTEncoder:
    c = cfg.colbert
    return get_encoder(c.model, c.device, c.batch_size, c.query_length, c.document_length)


# ---- MaxSim ------------------------------------------------------------------------------
def maxsim(query: np.ndarray, doc: np.ndarray) -> float:
    """score = sum over query tokens of the best dot product with any document token."""
    if not len(doc):
        return float("-inf")
    return float((np.asarray(doc, np.float32) @ np.asarray(query, np.float32).T).max(axis=0).sum())


class MultiVectorStore:
    """Token vectors of many items (chunks or pages), stacked: rows offsets[i]:offsets[i+1]
    belong to item i. Exact MaxSim, or PLAID-style centroid pruning for large stores."""

    def __init__(self, tokens: np.ndarray, offsets: np.ndarray, centroids: Optional[np.ndarray] = None,
                 codes: Optional[np.ndarray] = None) -> None:
        self.tokens = tokens
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.centroids = centroids
        self.codes = codes
        self._inverted: Optional[list[np.ndarray]] = None
        self._f32: Optional[np.ndarray] = None

    # Stored as float16 to halve the disk and memory; a store up to this size is also kept
    # as float32 in memory once searched, which saves converting it on every query.
    F32_CACHE_BYTES = 1 << 30

    def _rows(self, start: int, end: int) -> np.ndarray:
        if self._f32 is None and self.n_tokens * self.tokens.shape[1] * 4 <= self.F32_CACHE_BYTES:
            self._f32 = np.asarray(self.tokens, dtype=np.float32)
        if self._f32 is not None:
            return self._f32[start:end]
        return np.asarray(self.tokens[start:end], np.float32)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def n_tokens(self) -> int:
        return int(self.offsets[-1]) if len(self.offsets) else 0

    def item(self, i: int) -> np.ndarray:
        return np.asarray(self.tokens[self.offsets[i]:self.offsets[i + 1]], dtype=np.float32)

    # files ----------------------------------------------------------------------------------
    @classmethod
    def from_items(cls, items: list[np.ndarray], dim: Optional[int] = None) -> "MultiVectorStore":
        lens = [len(x) for x in items]
        offsets = np.zeros(len(items) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lens)
        d = dim or (items[0].shape[1] if items and items[0].ndim == 2 else 0)
        tokens = (np.concatenate([np.asarray(x, np.float16).reshape(-1, d) for x in items], axis=0)
                  if items else np.zeros((0, d), np.float16))
        return cls(tokens, offsets)

    def save(self, folder: Path, prefix: str) -> None:
        import io

        from .storage import atomic_write_bytes

        def put(name, arr):
            buf = io.BytesIO()
            np.save(buf, arr)
            atomic_write_bytes(folder / f"{prefix}{name}.npy", buf.getvalue())

        put("_tokens", np.asarray(self.tokens, dtype=np.float16))
        put("_offsets", self.offsets)
        for name, arr in (("_centroids", self.centroids), ("_codes", self.codes)):
            path = folder / f"{prefix}{name}.npy"
            if arr is not None:
                put(name, arr)
            elif path.exists():
                path.unlink()

    @classmethod
    def load(cls, folder: Path, prefix: str) -> Optional["MultiVectorStore"]:
        tok = folder / f"{prefix}_tokens.npy"
        if not tok.exists():
            return None
        opt = {}
        for name in ("centroids", "codes"):
            p = folder / f"{prefix}_{name}.npy"
            opt[name] = np.load(p) if p.exists() else None
        # memory-mapped: a large store is read from disk as it is searched
        return cls(np.load(tok, mmap_mode="r"), np.load(folder / f"{prefix}_offsets.npy"), **opt)

    # centroids (PLAID's first stage) -------------------------------------------------------
    def train_centroids(self, seed: int = 0) -> None:
        """k-means over the token vectors; each token remembers its nearest centroid."""
        n = self.n_tokens
        if n == 0:
            return
        k = int(min(n, 2 ** int(np.floor(np.log2(16 * np.sqrt(n))))))  # PLAID's rule of thumb
        rng = np.random.default_rng(seed)
        # about 16 training vectors per centroid is plenty for a first-stage filter
        size = min(n, max(k * 16, 65_536))
        sample = np.asarray(self.tokens[np.sort(rng.choice(n, size=size, replace=False))], np.float32)
        try:
            import faiss

            km = faiss.Kmeans(sample.shape[1], k, niter=10, seed=seed, spherical=True, verbose=False,
                              min_points_per_centroid=1)
            km.train(sample)
            cents = km.centroids
        except ImportError:
            from sklearn.cluster import MiniBatchKMeans

            cents = MiniBatchKMeans(k, random_state=seed, n_init=1, batch_size=4096).fit(sample).cluster_centers_
        cents = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
        self.centroids = np.asarray(cents, np.float32)
        codes = np.empty(n, dtype=np.int32)
        rows = max(1024, (1 << 25) // k)  # a (rows x k) similarity block stays near 128 MB
        for s in range(0, n, rows):
            block = np.asarray(self.tokens[s:s + rows], np.float32)
            codes[s:s + len(block)] = (block @ self.centroids.T).argmax(axis=1)
        self.codes = codes
        self._inverted = None

    def _inverted_lists(self) -> list[np.ndarray]:
        if self._inverted is None:
            owner = np.repeat(np.arange(len(self), dtype=np.int64), np.diff(self.offsets))
            order = np.argsort(self.codes, kind="stable")
            bounds = np.searchsorted(self.codes[order], np.arange(len(self.centroids) + 1))
            self._inverted = [np.unique(owner[order[bounds[c]:bounds[c + 1]]])
                              for c in range(len(self.centroids))]
        return self._inverted

    # search ---------------------------------------------------------------------------------
    def score(self, query: np.ndarray, items: Optional[np.ndarray] = None, block_tokens: int = 262_144) -> np.ndarray:
        """Exact MaxSim of ``query`` with every item (or the given item numbers)."""
        q = np.asarray(query, np.float32).T  # (dim, n_query_tokens)
        if items is None:
            items = np.arange(len(self))
        items = np.asarray(items, dtype=np.int64)
        out = np.full(len(items), -np.inf, dtype=np.float32)
        if not len(items):
            return out
        starts, ends = self.offsets[items], self.offsets[items + 1]
        contiguous = len(items) == len(self) and np.all(items == np.arange(len(self)))
        i = 0
        while i < len(items):  # blocks of items whose tokens fit in block_tokens
            j, total = i, 0
            while j < len(items) and (total == 0 or total + ends[j] - starts[j] <= block_tokens):
                total += ends[j] - starts[j]
                j += 1
            if contiguous:
                block = self._rows(starts[i], ends[j - 1])
            else:
                block = np.concatenate([self._rows(starts[t], ends[t]) for t in range(i, j)]) \
                    if total else np.zeros((0, q.shape[0]), np.float32)
            lens = (ends[i:j] - starts[i:j])
            nonempty = lens > 0
            if total:
                sims = block @ q  # (tokens, query tokens)
                cuts = np.concatenate([[0], np.cumsum(lens)[:-1]])[nonempty]
                best = np.maximum.reduceat(sims, cuts, axis=0)  # best token per (item, query token)
                out[i:j][nonempty] = best.sum(axis=1)
            i = j
        return out

    def search(self, query: np.ndarray, top: int, mode: str = "exact", nprobe: int = 4,
               candidates: int = 256, exclude: Optional[set[int]] = None) -> list[tuple[int, float]]:
        if not len(self):
            return []
        if mode == "centroid" and self.centroids is not None and self.codes is not None:
            items = self._candidates(query, nprobe, max(candidates, top))
        else:
            items = np.arange(len(self))
        if exclude:
            items = items[~np.isin(items, np.fromiter(exclude, dtype=np.int64))]
        scores = self.score(query, items)
        k = min(top, len(items))
        if k <= 0:
            return []
        best = np.argpartition(-scores, k - 1)[:k]
        best = best[np.lexsort((items[best], -scores[best]))]
        return [(int(items[b]), float(scores[b])) for b in best if np.isfinite(scores[b])]

    def _candidates(self, query: np.ndarray, nprobe: int, keep: int) -> np.ndarray:
        """PLAID-style: items that own a token in the nearest centroids of any query token,
        ranked by MaxSim computed on centroids instead of the tokens themselves."""
        qc = np.asarray(query, np.float32) @ self.centroids.T  # (query tokens, centroids)
        probe = np.argsort(-qc, axis=1)[:, :max(1, nprobe)]
        inverted = self._inverted_lists()
        cand = np.unique(np.concatenate([inverted[c] for c in np.unique(probe)] or [np.zeros(0, np.int64)]))
        if len(cand) <= keep:
            return cand
        # approximate score: each token replaced by its centroid
        starts, ends = self.offsets[cand], self.offsets[cand + 1]
        codes = np.concatenate([self.codes[s:e] for s, e in zip(starts, ends)])
        lens = ends - starts
        sims = qc[:, codes].T  # (tokens, query tokens)
        nonempty = lens > 0
        approx = np.full(len(cand), -np.inf, dtype=np.float32)
        cuts = np.concatenate([[0], np.cumsum(lens)[:-1]])[nonempty]
        approx[nonempty] = np.maximum.reduceat(sims, cuts, axis=0).sum(axis=1)
        return np.sort(cand[np.argpartition(-approx, keep - 1)[:keep]])


def search_mode(cfg, store: MultiVectorStore) -> str:
    c = cfg.colbert
    if c.search == "auto":
        return "centroid" if store.n_tokens > c.exact_max_tokens and store.centroids is not None else "exact"
    return c.search


class ColBERTReranker:
    """``retrieval.reranker: colbert``: rescore fused candidates by MaxSim (Q-28). Uses the
    index's stored token vectors when it has them, else encodes the candidates now."""

    calibrated = False  # MaxSim sums are not probabilities, so they give no confidence

    def __init__(self, cfg, index=None, model: Optional[str] = None) -> None:
        c = cfg.colbert
        self.index = index
        self.model_name = model or c.model
        self.name = f"colbert:{self.model_name}"
        self.encoder = get_encoder(self.model_name, c.device, c.batch_size, c.query_length, c.document_length)
        self.use_stored = (index is not None and getattr(index, "colbert", None) is not None
                           and index.config.colbert.model == self.model_name)

    def score_hits(self, query: str, hits, texts: list[str]) -> np.ndarray:
        q = self.encoder.encode_queries([query])[0]
        if self.use_stored:
            rows = [self.index.chunk_row(h.chunk_id) for h in hits]
            if all(r is not None for r in rows):
                return self.index.colbert.score(q, np.asarray(rows, dtype=np.int64))
        docs = self.encoder.encode_documents(texts)
        return np.asarray([maxsim(q, d) for d in docs], dtype=np.float32)


class RayColBERTActor:
    """Ray Data callable: one ColBERT encoder per actor (Q-8, Q-27). Token matrices have a
    different length per chunk, so each travels as float16 bytes plus its row count."""

    def __init__(self, model: str, batch_size: int, query_length, document_length, device: str) -> None:
        self.encoder = ColBERTEncoder(model, device, batch_size, query_length, document_length)

    def __call__(self, batch: dict) -> dict:
        vecs = self.encoder.encode_documents([str(t) for t in batch["text"]])
        return {"key": batch["key"], "n": np.asarray([len(v) for v in vecs], dtype=np.int64),
                "dim": np.asarray([v.shape[1] for v in vecs], dtype=np.int64),
                "tokens": [np.asarray(v, np.float16).tobytes() for v in vecs]}


def encode_documents_ray(texts: list[str], cfg, say) -> list[np.ndarray]:
    import ray

    from ..devices import cluster_gpus

    c = cfg.colbert
    gpus = cluster_gpus() if c.device != "cpu" else 0
    cpus = int(ray.cluster_resources().get("CPU", 1))
    if gpus >= 1:
        actors, opts = int(gpus), {"num_gpus": 1, "num_cpus": 1}
    else:
        per = min(4, max(1, cpus))
        actors, opts = max(1, cpus // per), {"num_cpus": per}
    say(f"ColBERT: encoding {len(texts)} chunks with {c.model} on {actors} Ray actor(s)"
        f"{' with a GPU each' if gpus >= 1 else ''}")
    ds = ray.data.from_items([{"key": i, "text": t} for i, t in enumerate(texts)])
    ds = ds.map_batches(RayColBERTActor, fn_constructor_args=(c.model, c.batch_size, c.query_length,
                                                              c.document_length, c.device),
                        batch_size=max(c.batch_size * 4, 64), concurrency=actors, **opts)
    out: list[Optional[np.ndarray]] = [None] * len(texts)
    for r in ds.take_all():
        arr = np.frombuffer(r["tokens"], dtype=np.float16).reshape(int(r["n"]), int(r["dim"]))
        out[int(r["key"])] = arr.astype(np.float32)
    return out  # type: ignore[return-value]
