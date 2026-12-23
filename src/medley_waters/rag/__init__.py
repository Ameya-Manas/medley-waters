"""Retrieval-augmented generation (SPEC section Q).

    from medley_waters import rag

    r = rag.index("./docs")                     # hybrid index: BM25 + vectors (incremental)
    out = r.ask("How long do refunds take?")    # auto mode: fast, escalating to an agent
    print(out["answer"]); out["sources"]
    r.evaluate()                                # recall@k and faithfulness on generated questions
    rag.serve("mw-rag-index")                   # Ray Serve endpoint

Importing this module is light: models load on first use.
"""
from __future__ import annotations

from .config import RagConfig
from .pipeline import MODES, Rag


def index(documents=None, index_dir: str = "mw-rag-index", config=None, **overrides) -> Rag:
    """Build or update an index from files, folders or globs; returns a ready ``Rag``."""
    return Rag.build(documents, index_dir, config, **overrides)


def load(index_dir: str = "mw-rag-index", **overrides) -> Rag:
    return Rag.load(index_dir, **overrides)


def serve(index_dir: str = "mw-rag-index", **kwargs):
    from .serving import serve_rag

    return serve_rag(index_dir, **kwargs)


__all__ = ["MODES", "Rag", "RagConfig", "index", "load", "serve"]
