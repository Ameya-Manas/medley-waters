from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ..core.base import SklearnStyleEstimator


def sklearn_style(path: str) -> Callable[..., SklearnStyleEstimator]:
    """Builder for any class with a scikit-learn style API, imported lazily."""

    def builder(spec, params: dict[str, Any], **options: Any) -> SklearnStyleEstimator:
        return SklearnStyleEstimator(spec, path, **options, **params)

    return builder


def huber_delta(y) -> float:
    """Huber's switch point (SPEC G-3), in target units, from the training labels.

    The 90th percentile of |y - median(y)|, as scikit-learn's gradient boosting does
    for its adaptive Huber loss: the central 90% of rows get squared error, the rest
    absolute error. When most rows equal the median (e.g. mostly zeros) that is 0, so
    the median of the non-zero deviations is used instead.
    """
    y = np.asarray(y, dtype="float64").ravel()
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return 1.0
    dev = np.abs(y - np.median(y))
    delta = float(np.quantile(dev, 0.9))
    if delta <= 0 and np.any(dev > 0):
        delta = float(np.median(dev[dev > 0]))
    return delta if delta > 0 else 1.0


class ScaledLossEstimator(SklearnStyleEstimator):
    """A model whose loss has a scale parameter in target units (Huber's delta).

    ``scale_param="auto"`` (the default) is set from the training labels at fit time,
    so the same algorithm works whether the target is in cents or in millions.
    """

    def __init__(self, spec, factory, *, scale_param: str, **kwargs: Any) -> None:
        super().__init__(spec, factory, **kwargs)
        self.scale_param = scale_param

    def fit(self, X, y=None):
        if y is not None and self.params.get(self.scale_param, "auto") == "auto":
            from ..core.base import forward_target

            # in the units the model trains on (log units with a log target, SPEC Y)
            self.params[self.scale_param] = huber_delta(
                forward_target(y, "log" if self.log_target else None))
        return super().fit(X, y)


def scaled_loss(path: str, scale_param: str) -> Callable[..., ScaledLossEstimator]:
    def builder(spec, params: dict[str, Any], **options: Any) -> ScaledLossEstimator:
        return ScaledLossEstimator(spec, path, scale_param=scale_param, **options, **params)

    return builder
