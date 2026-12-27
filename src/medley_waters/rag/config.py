"""RAG configuration (SPEC section Q, rules Q-1 .. Q-3).

Every stage of the pipeline is configurable, and every setting has a default, so
three levels of control work the same way:

1. zero config: ``mw rag index ./docs`` then ``mw rag ask "..."``;
2. command-line flags (``--embedder``, ``--chunk-size``, ``--llm`` ...);
3. a full ``rag.yaml`` file (``mw rag init`` writes one with every default).

Later levels override earlier ones: defaults < rag.yaml < flags. The index folder keeps
the configuration it was built with (``config.yaml``), so ``ask`` needs no flags.
"""
from __future__ import annotations

import copy
import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER = "cross-encoder/ettin-reranker-17m-v1"
DEFAULT_COLBERT = "answerdotai/answerai-colbert-small-v1"
# ColPali-family page-image retrievers (Q-30): a 3B ColQwen on a GPU, a 250M model on a CPU.
DEFAULT_VISUAL_GPU = "vidore/colqwen2.5-v0.2"
DEFAULT_VISUAL_CPU = "ModernVBERT/colmodernvbert"
DEFAULT_INDEX_DIR = "mw-rag-index"
VISUAL_EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg", ".webp")
SOURCES = ("auto", "text", "pages", "both")
DOC_EXTENSIONS = (".pdf", ".docx", ".html", ".htm", ".md", ".markdown", ".txt", ".rst", ".csv",
                  ".tsv", ".json", ".jsonl")


@dataclass
class DocumentsConfig:
    paths: list[str] = field(default_factory=list)  # files, folders or globs
    extensions: list[str] = field(default_factory=lambda: list(DOC_EXTENSIONS))
    exclude: list[str] = field(default_factory=lambda: [".git", "__pycache__", "node_modules",
                                                        ".venv", "mw-rag-index*"])
    recursive: bool = True
    csv_rows_per_doc: int = 1  # CSV/TSV: one "document" per N rows, rendered as "col: value"


@dataclass
class ChunkingConfig:
    strategy: str = "recursive"  # recursive | fixed | page | none
    chunk_size: int = 250        # tokens (words and punctuation marks, see Q-5)
    chunk_overlap: int = 25
    # Put the document's title and the heading above a chunk in front of it for searching (Q-46).
    # The answering LLM reads the bare chunk, as with contextual retrieval.
    titles: bool = False
    # Markdown headings first (also produced for HTML and DOCX headings), then paragraphs,
    # lines, sentences, clauses and words.
    separators: list[str] = field(default_factory=lambda: ["\n# ", "\n## ", "\n### ", "\n\n", "\n",
                                                           ". ", "? ", "! ", "; ", ", ", " "])


@dataclass
class EmbeddingConfig:
    # A sentence-transformers / Hugging Face name, "openai:<model>", or "hashing" (no download,
    # lexical only; for tests and air-gapped machines).
    model: str = DEFAULT_EMBEDDER
    batch_size: int = 64
    query_instruction: Optional[str] = "auto"  # "auto": what the makers of the model say
    device: str = "auto"                       # auto | gpu | cpu (H-2)


@dataclass
class StoreConfig:
    vector_store: str = "auto"  # auto (faiss if installed, else numpy) | faiss | numpy


@dataclass
class RetrievalConfig:
    bm25: bool = True
    dense: bool = True
    fusion: str = "rrf"          # rrf | weighted
    rrf_k: int = 60
    dense_weight: float = 0.5    # for fusion="weighted"
    candidates: int = 50         # per retriever, before fusion
    top_k: int = 10              # passages given to the LLM
    # A cross-encoder name, "llm" / "llm:listwise" / "llm:pointwise" (the answering LLM
    # ranks the passages, Q-24), or None / "none" to turn reranking off.
    reranker: Optional[str] = DEFAULT_RERANKER
    rerank_candidates: int = 30  # fused passages the reranker scores
    llm_rerank_candidates: int = 20  # fewer for an LLM reranker: each passage costs prompt tokens
    llm_rerank_chars: int = 1000     # passage text shown to an LLM reranker
    llm_rerank_window: int = 10      # listwise: passages per LLM call (sliding window)
    # Late interaction (Q-25..Q-29): use the index's ColBERT token vectors as a third
    # retriever in the fusion. Only has an effect when the index was built with colbert on.
    colbert: bool = True
    colbert_weight: float = 0.5  # for fusion="weighted": ColBERT's share next to dense + BM25
    # Where answers come from (Q-31): text chunks, page images (ColPali), or both. auto =
    # both when the index has page vectors, else text.
    source: str = "auto"
    page_top_k: int = 3          # pages given to the LLM (as images when it can see them)
    # Question splitting at the rerank stage (Q-37): the LLM splits a question with several
    # conditions into 2-3 sub-questions; first-stage search still uses the whole question,
    # and the reranker scores each candidate against every sub-question (mean score).
    decompose: bool = False
    decompose_max_parts: int = 3


@dataclass
class LLMConfig:
    # auto | ollama | hf | anthropic | openai | extractive
    provider: str = "auto"
    model: Optional[str] = None  # provider default when None
    base_url: Optional[str] = None  # Ollama or an OpenAI-compatible server
    temperature: float = 0.0
    max_tokens: int = 1024
    allow_api: bool = True  # auto may choose an API provider when its key is set
    # Answers from page images (Q-32): the model that reads them. None = the provider's
    # default vision model (Claude and OpenAI: the answering model itself; hf: a local
    # Qwen VL model; ollama: the model when it can see images).
    vision_model: Optional[str] = None


@dataclass
class AgentConfig:
    mode: str = "auto"          # auto | fast | agent
    max_steps: int = 4          # searches the agent may run
    max_total_tokens: int = 20000  # generated-token budget across the agent loop
    escalate_below: float = 0.35  # auto: switch to agent when the best passage scores lower
    # Corrective RAG (Q-22): grade passages, re-search when none help, check the answer
    # against its sources and repair unsupported sentences. Off by default (more LLM calls).
    corrective: bool = False
    max_corrections: int = 1      # re-searches when no passage is relevant, and answer repairs
    # How the agent calls search (Q-36): "tools" = the provider's native tool calling,
    # "json" = a JSON object in the reply, "auto" = tools when the model supports them.
    protocol: str = "auto"
    exact_search: bool = True     # the agent may also look up exact text (find_text, Q-38)
    # Sufficient-context check (Q-40): after answering, the LLM judges whether the sources
    # are enough; if not, auto mode searches more (agent) and then abstains.
    abstain: bool = False
    # "Do you need RAG?" (Q-39): "auto" answers from the whole collection (mode full) when
    # it fits in long_context_tokens; None = the provider's default limit.
    long_context: str = "off"     # off | auto
    long_context_tokens: Optional[int] = None


@dataclass
class ColBERTConfig:
    """ColBERT late-interaction text retrieval (Q-25..Q-29). Off by default: it stores one
    small vector per token of every chunk (about 25x the space of one vector per chunk)."""
    enabled: bool = False
    model: str = DEFAULT_COLBERT    # any ColBERT checkpoint: PyLate or Stanford format
    batch_size: int = 32
    query_length: Optional[int] = None     # None: the checkpoint's own (usually 32)
    document_length: Optional[int] = None  # tokens per window (None: the checkpoint's own);
    # longer chunks are encoded in several windows whose token vectors are all kept
    search: str = "auto"            # auto | exact | centroid (PLAID-style candidate generation)
    exact_max_tokens: int = 2_000_000  # auto: exact MaxSim up to this many stored tokens
    nprobe: int = 4                 # centroid: nearest centroids per query token
    centroid_candidates: int = 256  # centroid: chunks kept by the approximate score for exact MaxSim
    device: str = "auto"            # auto | gpu | cpu


@dataclass
class VisualConfig:
    """ColPali page-image retrieval (Q-30..Q-33). Off by default: rendering and embedding a
    page costs far more than embedding its text, and is slow without a GPU."""
    enabled: bool = False
    # A ColPali-family checkpoint (ColQwen, ColPali, ColSmol, ColModernVBERT...) or "auto":
    # DEFAULT_VISUAL_GPU with a GPU, DEFAULT_VISUAL_CPU without. Resolved when indexing.
    model: str = "auto"
    extensions: list[str] = field(default_factory=lambda: list(VISUAL_EXTENSIONS))
    dpi: int = 110                 # PDF rendering resolution
    max_image_side: int = 1536     # stored page images are scaled down to this (pixels)
    batch_size: int = 4
    device: str = "auto"           # auto | gpu | cpu


@dataclass
class CacheConfig:
    answers: bool = True          # exact-question cache
    semantic: bool = False        # opt-in: reuse an answer to a near-identical question
    semantic_threshold: float = 0.95
    memory: bool = True           # short-term conversation memory
    memory_turns: int = 6
    long_term_memory: bool = False  # opt-in: recall relevant past Q&A from earlier sessions


@dataclass
class ContextualConfig:
    """Contextual retrieval (Q-21): an LLM writes a short context for every chunk, which is
    prepended to the chunk for BM25, embedding and reranking (the LLM still reads the bare
    chunk). Off by default: it costs one LLM call per chunk at indexing time."""
    enabled: bool = False
    provider: Optional[str] = None  # None: the llm section's provider and model
    model: Optional[str] = None
    max_doc_tokens: int = 6000      # document text shown with each chunk (a window around it)
    max_context_tokens: int = 120
    skip_rows: bool = True          # CSV/TSV rows are already "column: value" (self-describing)
    workers: int = 4                # parallel calls for API providers


@dataclass
class CitationsConfig:
    """Sentence-level citation checks (Q-23)."""
    verify: bool = False            # check every answer sentence against the sources it cites
    verifier: str = "llm"           # llm | nli (a small local entailment model, no LLM call)
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    nli_threshold: float = 0.5


@dataclass
class TracingConfig:
    """Per-answer traces (Q-18)."""
    enabled: bool = True
    keep: int = 200                 # newest traces kept in <index>/traces
    max_text_chars: int = 4000      # prompts and replies longer than this are cut in traces
    export: str = "none"            # none | otel | langfuse


@dataclass
class IndexingConfig:
    parallel: str = "auto"  # auto | on | off: Ray tasks for parsing, Ray Data for embedding
    files_per_task: int = 16
    min_files_for_ray: int = 32
    min_chunks_for_ray: int = 5000


@dataclass
class RagConfig:
    documents: DocumentsConfig = field(default_factory=DocumentsConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    store: StoreConfig = field(default_factory=StoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    indexing: IndexingConfig = field(default_factory=IndexingConfig)
    contextual: ContextualConfig = field(default_factory=ContextualConfig)
    citations: CitationsConfig = field(default_factory=CitationsConfig)
    tracing: TracingConfig = field(default_factory=TracingConfig)
    colbert: ColBERTConfig = field(default_factory=ColBERTConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)

    # ---- (de)serialisation -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "RagConfig":
        cfg = cls()
        cfg.update(data or {})
        return cfg

    def update(self, data: dict[str, Any]) -> "RagConfig":
        """Merge a nested dict (as in rag.yaml) or dotted keys ("llm.provider": "ollama")."""
        nested: dict[str, Any] = {}
        for key, value in (data or {}).items():  # dotted keys -> nested, validated once below
            if "." in key:
                section, name = key.split(".", 1)
                nested.setdefault(section, {})[name] = value
            else:
                nested.setdefault(key, {})
                if not isinstance(value, dict):
                    raise ValueError(f"RAG config section {key!r} must be a mapping")
                nested[key].update(value)
        for key, value in nested.items():
            if not hasattr(self, key):
                raise ValueError(f"Unknown RAG config section {key!r}; sections: "
                                 f"{', '.join(f.name for f in dataclasses.fields(self))}")
            section = getattr(self, key)
            if not isinstance(value, dict):
                raise ValueError(f"RAG config section {key!r} must be a mapping")
            names = {f.name for f in dataclasses.fields(section)}
            for name, v in value.items():
                if name not in names:
                    raise ValueError(f"Unknown setting {key}.{name}; options: {', '.join(sorted(names))}")
                setattr(section, name, v)
        self.validate()
        return self

    def copy(self) -> "RagConfig":
        return copy.deepcopy(self)

    def validate(self) -> None:
        checks = [
            (self.chunking.strategy, ("recursive", "fixed", "page", "none"), "chunking.strategy"),
            (self.retrieval.fusion, ("rrf", "weighted"), "retrieval.fusion"),
            (self.llm.provider, ("auto", "ollama", "hf", "anthropic", "openai", "extractive"),
             "llm.provider"),
            (self.agent.mode, ("auto", "fast", "agent", "full"), "agent.mode"),
            (self.agent.protocol, ("auto", "tools", "json"), "agent.protocol"),
            (self.agent.long_context, ("off", "auto"), "agent.long_context"),
            (self.store.vector_store, ("auto", "faiss", "numpy"), "store.vector_store"),
            (self.indexing.parallel, ("auto", "on", "off"), "indexing.parallel"),
            (self.embedding.device, ("auto", "gpu", "cpu"), "embedding.device"),
            (self.citations.verifier, ("llm", "nli"), "citations.verifier"),
            (self.tracing.export, ("none", "otel", "langfuse"), "tracing.export"),
            (self.retrieval.source, SOURCES, "retrieval.source"),
            (self.colbert.search, ("auto", "exact", "centroid"), "colbert.search"),
            (self.colbert.device, ("auto", "gpu", "cpu"), "colbert.device"),
            (self.visual.device, ("auto", "gpu", "cpu"), "visual.device"),
        ]
        if self.contextual.provider not in (None, "auto", "ollama", "hf", "anthropic", "openai"):
            raise ValueError("contextual.provider must be one of (None, 'auto', 'ollama', 'hf', "
                             f"'anthropic', 'openai'), got {self.contextual.provider!r}")
        rr = self.retrieval.reranker
        if isinstance(rr, str) and rr.startswith("colbert") and rr != "colbert" \
                and not rr.startswith("colbert:"):
            raise ValueError(f"retrieval.reranker {rr!r}: use colbert or colbert:<model>")
        if isinstance(rr, str) and rr.startswith("llm") and rr not in ("llm", "llm:listwise", "llm:pointwise"):
            raise ValueError(f"retrieval.reranker {rr!r}: use llm, llm:listwise or llm:pointwise")
        for value, allowed, name in checks:
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if not (self.retrieval.bm25 or self.retrieval.dense or self.colbert.enabled):
            raise ValueError("Turn on at least one retriever (retrieval.bm25, retrieval.dense "
                             "or colbert.enabled)")
        if self.chunking.chunk_size < 16:
            raise ValueError("chunking.chunk_size must be at least 16 tokens")
        if not 0 <= self.chunking.chunk_overlap < self.chunking.chunk_size:
            raise ValueError(f"chunking.chunk_overlap ({self.chunking.chunk_overlap}) must be >= 0 and below "
                             f"chunk_size ({self.chunking.chunk_size}); set --chunk-overlap too")
        if self.retrieval.reranker in ("none", "None", "", False):
            self.retrieval.reranker = None

    # ---- what decides whether an index must be rebuilt ----------------------------
    def index_signature(self) -> dict[str, Any]:
        """Settings that change the stored chunks or vectors (Q-9)."""
        sig = {"chunking": {k: v for k, v in dataclasses.asdict(self.chunking).items()
                            if k != "titles" or v},     # only when on, so older indexes keep their signature
               "embedding_model": self.embedding.model if self.retrieval.dense else None,
               "csv_rows_per_doc": self.documents.csv_rows_per_doc}
        if self.colbert.enabled:  # sections only enter when on, so older indexes keep theirs
            sig["colbert"] = {"model": self.colbert.model, "document_length": self.colbert.document_length}
        if self.visual.enabled:
            sig["visual"] = {"model": self.visual.model, "dpi": self.visual.dpi,
                             "max_image_side": self.visual.max_image_side}
        if self.contextual.enabled:  # only when on, so older indexes keep their signature
            c = self.contextual
            sig["contextual"] = {"provider": c.provider, "model": c.model, "skip_rows": c.skip_rows,
                                 "max_doc_tokens": c.max_doc_tokens}
        return sig

    def contextual_llm_config(self) -> "LLMConfig":
        """The LLM settings that write chunk contexts (the llm section unless overridden)."""
        out = copy.deepcopy(self.llm)
        if self.contextual.provider:
            out.provider = self.contextual.provider
            out.model = self.contextual.model
        elif self.contextual.model:
            out.model = self.contextual.model
        return out


def load_yaml(path: str | os.PathLike) -> dict[str, Any]:
    import yaml

    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of sections (documents, chunking, ...)")
    return data


def dump_yaml(cfg: RagConfig, path: str | os.PathLike) -> None:
    import yaml

    from .storage import atomic_write_text

    atomic_write_text(Path(path), yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True))
