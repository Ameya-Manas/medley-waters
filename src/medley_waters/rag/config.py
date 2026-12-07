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
DEFAULT_RERANKER = "BAAI/bge-reranker-base"
DEFAULT_INDEX_DIR = "mw-rag-index"
DOC_EXTENSIONS = (".pdf", ".docx", ".html", ".htm", ".md", ".markdown", ".txt", ".rst", ".csv",
                  ".tsv", ".json", ".jsonl")


@dataclass
class DocumentsConfig:
    paths: list[str] = field(default_factory=list)  # files, folders or globs
    extensions: list[str] = field(default_factory=lambda: list(DOC_EXTENSIONS))
    exclude: list[str] = field(default_factory=lambda: [".git", "__pycache__", "node_modules",
                                                        ".venv", "mw-rag-index"])
    recursive: bool = True
    csv_rows_per_doc: int = 1  # CSV/TSV: one "document" per N rows, rendered as "col: value"


@dataclass
class ChunkingConfig:
    strategy: str = "recursive"  # recursive | fixed | page | none
    chunk_size: int = 500        # tokens (words and punctuation marks, see Q-5)
    chunk_overlap: int = 50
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
    query_instruction: Optional[str] = "auto"  # "auto": the instruction bge models expect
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
    top_k: int = 5               # passages given to the LLM
    reranker: Optional[str] = DEFAULT_RERANKER  # None / "none" turns reranking off
    rerank_candidates: int = 30  # fused passages the reranker scores


@dataclass
class LLMConfig:
    # auto | ollama | hf | anthropic | openai | extractive
    provider: str = "auto"
    model: Optional[str] = None  # provider default when None
    base_url: Optional[str] = None  # Ollama or an OpenAI-compatible server
    temperature: float = 0.0
    max_tokens: int = 1024
    allow_api: bool = True  # auto may choose an API provider when its key is set


@dataclass
class AgentConfig:
    mode: str = "auto"          # auto | fast | agent
    max_steps: int = 4          # searches the agent may run
    max_total_tokens: int = 20000  # generated-token budget across the agent loop
    escalate_below: float = 0.35  # auto: switch to agent when the best passage scores lower


@dataclass
class CacheConfig:
    answers: bool = True          # exact-question cache
    semantic: bool = False        # opt-in: reuse an answer to a near-identical question
    semantic_threshold: float = 0.95
    memory: bool = True           # short-term conversation memory
    memory_turns: int = 6
    long_term_memory: bool = False  # opt-in: recall relevant past Q&A from earlier sessions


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
            (self.agent.mode, ("auto", "fast", "agent"), "agent.mode"),
            (self.store.vector_store, ("auto", "faiss", "numpy"), "store.vector_store"),
            (self.indexing.parallel, ("auto", "on", "off"), "indexing.parallel"),
            (self.embedding.device, ("auto", "gpu", "cpu"), "embedding.device"),
        ]
        for value, allowed, name in checks:
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if not (self.retrieval.bm25 or self.retrieval.dense):
            raise ValueError("Turn on at least one retriever (retrieval.bm25 or retrieval.dense)")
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
        return {"chunking": dataclasses.asdict(self.chunking),
                "embedding_model": self.embedding.model if self.retrieval.dense else None,
                "csv_rows_per_doc": self.documents.csv_rows_per_doc}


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
