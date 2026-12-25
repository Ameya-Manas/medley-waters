"""Which language model has the ideas, and what it may see (SPEC AG-9, AG-10)."""
from __future__ import annotations

import json
import re
from typing import Any, Optional
from urllib.parse import urlparse

PROVIDERS = ("auto", "ollama", "hf", "anthropic", "openai", "none")
HINT = ("For ideas from a language model, start Ollama (https://ollama.com; ollama pull qwen3.5:9b fits a PC with "
        "16 GB), set ANTHROPIC_API_KEY or OPENAI_API_KEY, or name one with --llm")
SMALL_BILLIONS = 9  # below this, ideas were of little use in our trials


def choose_llm(name: str = "auto", *, url: Optional[str] = None, local_only: bool = False, device: str = "auto"):
    """``"ollama:qwen3.5:9b"``, ``"hf:Qwen/Qwen3.5-4B"``, ``"anthropic"``, ``"openai:MODEL"``,
    ``"auto"`` or ``"none"``. Returns a model with a ``generate`` method, or None for "none".
    The same choice as in ``mw rag`` (SPEC Q-11); ``url`` is an Ollama or OpenAI-compatible server.
    One difference: without a GPU, "auto" does not download a small model that would hardly help."""
    from ..rag.config import LLMConfig
    from ..rag.embedders import resolve_device
    from ..rag.llm import choose_provider, make_llm, traced

    provider, _, model = str(name or "auto").partition(":")
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown language model {name!r}. Start with one of {', '.join(PROVIDERS)}, "
                         "e.g. ollama:qwen3.5:9b or anthropic")
    if provider == "none":
        return None
    cfg = LLMConfig(provider=provider, model=model or None, base_url=url, allow_api=not local_only)
    if provider == "auto" and choose_provider(cfg) in ("hf", "extractive") and resolve_device(device) != "cuda":
        return None
    llm = make_llm(cfg, device)
    if not llm.generative:
        return None
    if local_only and is_online(llm):
        raise ValueError(f"--local-only does not allow {llm.name}")
    return traced(llm)


def is_online(llm) -> bool:
    """Does what the model reads leave this machine?"""
    inner = getattr(llm, "inner", llm)
    if inner.provider == "anthropic":
        return True
    address = getattr(inner, "base_url", None) or getattr(inner, "base", None)
    if inner.provider == "openai" and not address:
        return True
    if address:
        host = (urlparse(address if "//" in address else f"//{address}").hostname or "").lower()
        return host not in ("localhost", "127.0.0.1", "::1", "0.0.0.0")
    return False


def is_small(llm) -> bool:
    """A model whose name says that it has fewer than 9 billion parameters."""
    if is_online(llm):
        return False
    sizes = re.findall(r"(\d+(?:\.\d+)?)[bB](?![a-zA-Z])", str(llm.model))
    return bool(sizes) and float(sizes[-1]) < SMALL_BILLIONS


def read_json(text: str) -> Optional[Any]:
    """The first JSON object or list in a reply, forgiving code fences and trailing commas."""
    text = re.sub(r"```(?:json)?", "", text)
    decoder = json.JSONDecoder(strict=False)
    for candidate in (text, re.sub(r",(\s*[}\]])", r"\1", text)):
        for m in re.finditer(r"[{\[]", candidate):
            try:
                value, _ = decoder.raw_decode(candidate, m.start())
            except ValueError:
                continue
            if isinstance(value, dict) and value or isinstance(value, list) and any(isinstance(v, dict) for v in value):
                return value
    return None
