"""Fine-tuned language models for text (SPEC N-6). Need the "text" extra."""
from __future__ import annotations

from ..core import AlgorithmSpec, GpuSupport, Paradigm, register
from ..text.finetune import DEFAULT_TEXT_MODEL, text_model_builder


def _tune():
    from ray import tune

    return tune


for _paradigm in (Paradigm.CLASSIFICATION, Paradigm.REGRESSION):
    register(AlgorithmSpec(
        name="text_transformer", paradigm=_paradigm, family="language-model",
        description=("Fine-tunes a pretrained language model (default "
                     f"{DEFAULT_TEXT_MODEL}) on the rows written as text. Best on free text; "
                     "slow without a GPU."),
        builder=text_model_builder,
        default_params={"model_name": None, "epochs": 2, "learning_rate": 3e-5,
                        "batch_size": 32, "max_length": 128},
        search_space=lambda: {"learning_rate": _tune().loguniform(1e-5, 1e-4),
                              "epochs": _tune().choice([2, 3, 4])},
        requires=("torch", "transformers"), tags=("text", "gpu", "slow-on-cpu"),
        native_multilabel=True, whole_node=True,
        gpu=GpuSupport(params={"device": "cuda"}, requires=("torch",)),
    ))
