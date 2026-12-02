"""Paradigms: the top-level families of ML problems Medley-Waters supports."""
from __future__ import annotations

from enum import Enum


class Paradigm(str, Enum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"
    # Planned. The registry already accepts them so plugins can target them.
    CLUSTERING = "clustering"
    RAG = "rag"

    @classmethod
    def parse(cls, value: "str | Paradigm") -> "Paradigm":
        if isinstance(value, Paradigm):
            return value
        try:
            return cls(value.lower())
        except ValueError as exc:
            valid = ", ".join(p.value for p in cls)
            raise ValueError(f"Unknown paradigm {value!r}. Valid: {valid}") from exc


SUPERVISED = {Paradigm.REGRESSION, Paradigm.CLASSIFICATION}
