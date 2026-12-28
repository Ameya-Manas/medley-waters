"""Fine-tune a small open language model on your own examples (SPEC section FT).

    from medley_waters import finetune

    finetune.advise("support.csv")                     # is it worth it, or does something simpler do?
    finetune.check("support.csv")                      # reads the data, tests memory, estimates time
    model = finetune.train("support.csv")              # LoRA fine-tuning (Ray Train), then a comparison
    model.report["comparison"]["verdict"]              # did it beat the original model?
    model.predict("new_questions.csv")                 # the input table plus the answer column
    finetune.load("mw-models/support-sft-...")
    finetune.serve("mw-models/support-sft-...")        # Ray Serve endpoint

Importing this module is light: PyTorch, Transformers and TRL load only when needed.
"""
from __future__ import annotations

from .data import Examples, load_examples, split_examples
from .model import FineTunedModel, load
from .settings import FinetuneError, Settings, describe_options, require_finetune
from .advice import advise
from .launch import check, resume, train


def serve(model, **kwargs):
    """Answer questions over HTTP with Ray Serve (SPEC FT-28); see `finetune/serving.py`."""
    from .serving import serve_finetuned

    return serve_finetuned(model, **kwargs)


__all__ = ["Examples", "FineTunedModel", "FinetuneError", "Settings", "advise", "check", "describe_options",
           "load", "load_examples", "require_finetune", "resume", "serve", "split_examples", "train"]
