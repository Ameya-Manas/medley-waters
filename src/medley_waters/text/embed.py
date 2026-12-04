"""Sentence embeddings for free-text columns (SPEC N-1 .. N-4).

A pretrained sentence-embedding model turns each text into a dense vector that
carries meaning (synonyms, paraphrases, context), which TF-IDF's word counts miss.
The model is pretrained and never fitted on the user's data, so an embedding depends
only on the text: the same text always gets the same vector. That makes a cache safe:
cross-validation folds, tuning trials and ensemble members reuse vectors instead of
re-encoding, and the driver can encode every training text once (``prime``) and ship
the vectors to the Ray workers.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import threading
from typing import Any, Iterable, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

log = logging.getLogger("medley_waters")

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_MODEL_ENV = "MW_EMBEDDING_MODEL"
TEXT_FEATURES = ("auto", "tfidf", "embeddings", "both")
MAX_PRIMED_TEXTS = 500_000  # above this the driver does not pre-encode (workers encode as needed)
BATCH_SIZE = 64

# model name -> {text: vector}. Process-wide, so every fold/trial in a process shares it.
_CACHE: dict[str, dict[str, np.ndarray]] = {}
_MODELS: dict[tuple[str, str], Any] = {}
_LOCK = threading.Lock()


def embeddings_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def require_embeddings() -> None:
    if not embeddings_installed():
        raise ImportError('Text embeddings need the "text" extra. Install with: '
                          'pip install "medley-waters[text]"')


def default_model() -> str:
    return os.environ.get(EMBEDDING_MODEL_ENV) or DEFAULT_EMBEDDING_MODEL


def resolve_text_features(value: Optional[str]) -> str:
    value = "auto" if value in (None, True) else ("tfidf" if value is False else str(value))
    if value not in TEXT_FEATURES:
        raise ValueError(f"Unknown text_features {value!r}; options: {TEXT_FEATURES}")
    if value in ("embeddings", "both"):
        require_embeddings()
    return value


def _device() -> str:
    """GPU when this process has one and the device policy allows it (SPEC H-2)."""
    from ..devices import device_policy, gpu_available_here

    if device_policy() == "cpu" or not gpu_available_here():
        return "cpu"
    return "cuda"


def _model(name: str):
    device = _device()
    key = (name, device)
    with _LOCK:
        if key not in _MODELS:
            require_embeddings()
            from sentence_transformers import SentenceTransformer

            _MODELS[key] = SentenceTransformer(name, device=device)
        return _MODELS[key]


def embed(texts: Iterable[str], model_name: str) -> np.ndarray:
    """Vectors for ``texts`` (float32, L2-normalised), reusing the cache."""
    texts = [str(t) for t in texts]
    cache = _CACHE.setdefault(model_name, {})
    missing = list(dict.fromkeys(t for t in texts if t not in cache))
    if missing:
        model = _model(model_name)
        vecs = model.encode(missing, batch_size=BATCH_SIZE, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
        for t, v in zip(missing, np.asarray(vecs, dtype=np.float32)):
            cache[t] = v
    if not texts:
        return np.zeros((0, dimension(model_name)), dtype=np.float32)
    return np.stack([cache[t] for t in texts])


def dimension(model_name: str) -> int:
    cache = _CACHE.get(model_name)
    if cache:
        return len(next(iter(cache.values())))
    m = _model(model_name)
    get = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
    return int(get())


def prime(texts: Iterable[str], model_name: str) -> dict[str, dict[str, np.ndarray]]:
    """Encode the unique ``texts`` once (on the driver, with all its threads) and return
    a cache snapshot that Ray workers install with ``install``."""
    uniq = list(dict.fromkeys(str(t) for t in texts))
    if len(uniq) > MAX_PRIMED_TEXTS:
        return {}
    embed(uniq, model_name)
    cache = _CACHE[model_name]
    return {model_name: {t: cache[t] for t in uniq}}


def install(snapshot: Optional[dict[str, dict[str, np.ndarray]]]) -> None:
    for name, vecs in (snapshot or {}).items():
        _CACHE.setdefault(name, {}).update(vecs)


def clear_cache() -> None:
    _CACHE.clear()


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Texts in, one dense embedding vector per row out (SPEC N-1).

    Nothing is learned from the data: ``fit`` only records the dimension. The model
    weights are not pickled with the pipeline; they load by name (from the Hugging Face
    cache, downloading once) when the pipeline first transforms data.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name

    def fit(self, X, y=None):
        texts = _texts(X)
        self.dim_ = embed(texts[:1], self.model_name).shape[1] if texts else dimension(self.model_name)
        self.prefix_ = str(X.columns[0]) if hasattr(X, "columns") else "text"
        return self

    def transform(self, X):
        return embed(_texts(X), self.model_name)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{self.prefix_}__emb{i}" for i in range(self.dim_)], dtype=object)


def _texts(X) -> list[str]:
    import pandas as pd

    if isinstance(X, pd.DataFrame):
        X = X.iloc[:, 0]
    s = pd.Series(np.asarray(X, dtype=object).ravel())
    return s.where(s.notna(), "").astype(str).tolist()


def text_columns(schema: dict[str, str]) -> list[str]:
    return [c for c, t in schema.items() if t == "text"]


def frame_texts(X, schema: Optional[dict[str, str]] = None) -> list[str]:
    """Every text value of the free-text columns of a DataFrame (for ``prime``)."""
    import pandas as pd

    if not isinstance(X, pd.DataFrame):
        return []
    from ..data import infer_schema

    schema = schema or infer_schema(X)
    out: list[str] = []
    for c in text_columns(schema):
        if c in X.columns:
            out += _texts(X[[c]])
    return out
