from __future__ import annotations

from typing import Any, Callable

from ..core.base import SklearnStyleEstimator


def sklearn_style(path: str) -> Callable[..., SklearnStyleEstimator]:
    """Builder for any class with a scikit-learn style API, imported lazily."""

    def builder(spec, params: dict[str, Any], **options: Any) -> SklearnStyleEstimator:
        return SklearnStyleEstimator(spec, path, **options, **params)

    return builder
