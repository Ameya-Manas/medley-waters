"""Neural tabular models (SPEC M): TabICL and TabM, for regression and classification."""
from __future__ import annotations

from ..core import AlgorithmSpec, GpuSupport, Paradigm, register
from ..neural.common import neural_builder


def _tune():
    from ray import tune

    return tune


for _paradigm in (Paradigm.CLASSIFICATION, Paradigm.REGRESSION):
    register(AlgorithmSpec(
        name="tabicl", paradigm=_paradigm, family="neural",
        description=("TabICL v2: a pretrained tabular foundation model that predicts by "
                     "in-context learning, with no training. Strongest on small and medium "
                     "data; cost grows with rows, so auto mode uses it up to a row limit."),
        builder=neural_builder("medley_waters.neural.tabicl_model.TabICLModel"),
        default_params={},
        search_space=None,  # pretrained: nothing to tune
        requires=("torch", "tabicl"), tags=("foundation-model", "small-data", "gpu"),
        needs_scaling=True, whole_node=True,
        gpu=GpuSupport(params={"device": "cuda"}, requires=("torch",)),
    ))
    register(AlgorithmSpec(
        name="tabm", paradigm=_paradigm, family="neural",
        description=("TabM: one network holding an ensemble of 32 MLPs that share weights, "
                     "trained with early stopping. Strong deep tabular model that scales "
                     "to large data."),
        builder=neural_builder("medley_waters.neural.tabm_model.TabMModel"),
        default_params={"random_state": 0},
        search_space=lambda: {
            "learning_rate": _tune().loguniform(1e-4, 5e-3),
            "weight_decay": _tune().choice([0.0, 1e-4, 1e-3, 1e-2]),
            "dropout": _tune().uniform(0.0, 0.5),
            "n_blocks": _tune().randint(1, 5),
            "d_block": _tune().choice([128, 256, 512]),
        },
        requires=("torch", "tabm"), tags=("large-data", "gpu"),
        needs_scaling=True, native_multilabel=True, whole_node=True,
        gpu=GpuSupport(params={"device": "cuda"}, requires=("torch",)),
    ))
