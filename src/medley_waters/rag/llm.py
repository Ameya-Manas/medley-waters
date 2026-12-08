"""Language models that write answers (SPEC Q-11).

Providers (``llm.provider``):
- ``ollama``: a local Ollama server (no key). Default model ``qwen2.5:3b`` if pulled,
  otherwise the first model the server has.
- ``hf``: a Hugging Face chat model run in-process with transformers (no key). Default
  ``Qwen/Qwen2.5-3B-Instruct`` on a GPU, ``Qwen/Qwen2.5-1.5B-Instruct`` on a CPU.
- ``anthropic``: Claude through the Anthropic SDK (``ANTHROPIC_API_KEY`` or an
  ``ant auth login`` profile). Default ``claude-opus-5-5``.
- ``openai``: OpenAI, or any OpenAI-compatible server with ``base_url`` (vLLM, LM
  Studio, llama.cpp). Default ``gpt-5-mini``.
- ``extractive``: no language model; the answer is the most relevant sentences of the
  retrieved passages, with citations.
- ``auto`` (default): Ollama if a server is running with a model; else Claude, then
  OpenAI, when their key is set (``allow_api``); else the local Hugging Face model when
  transformers is installed; else extractive.

Page images (Q-32): a message's ``content`` may be a list of blocks,
``{"type": "text", "text": ...}`` and ``{"type": "image", "path": ...}``. Every provider
that can see images turns an image block into its own format (base64 for Claude and
OpenAI, the ``images`` field for Ollama, PIL images for a local Qwen VL model).
``vision_llm()`` picks the model that reads page images.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

log = logging.getLogger("medley_waters")

DEFAULT_MODELS = {
    "ollama": "qwen2.5:3b",
    "hf_gpu": "Qwen/Qwen2.5-3B-Instruct",
    "hf_cpu": "Qwen/Qwen2.5-1.5B-Instruct",
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-5-mini",
    "hf_vision_gpu": "Qwen/Qwen3-VL-4B-Instruct",
    "hf_vision_cpu": "Qwen/Qwen3-VL-2B-Instruct",
}
OLLAMA_URL = "http://localhost:11434"
_HF: dict[tuple, Any] = {}
_HF_LOCK = threading.Lock()


@dataclass
class Generation:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


def image_b64(path: str) -> tuple[str, str]:
    """(media type, base64 data) of an image file."""
    import base64

    ext = os.path.splitext(path)[1].lower()
    media = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(ext, "image/jpeg")
    with open(path, "rb") as fh:
        return media, base64.b64encode(fh.read()).decode("ascii")


def flatten(content) -> str:
    """Text of a message content (images become a short placeholder)."""
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") if b.get("type") == "text" else f"[image: {b.get('path', '')}]"
                     for b in content)


def has_images(messages) -> bool:
    return any(isinstance(m.get("content"), list) and any(b.get("type") == "image" for b in m["content"])
               for m in messages)


class LLM:
    provider = ""
    model = ""
    generative = True
    sees_images = False  # can read image blocks (Q-32)
    # Providers that can cache a long, repeated prompt prefix take ``cached_prefix`` in
    # generate(); for the others TracedLLM puts it at the start of the first user message.
    supports_cached_prefix = False

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}" if self.model else self.provider

    def generate(self, system: str, messages: list[dict[str, str]], max_tokens: int = 1024) -> Generation:
        raise NotImplementedError  # pragma: no cover


class ExtractiveLLM(LLM):
    provider = "extractive"
    generative = False

    def generate(self, system, messages, max_tokens=1024):
        raise RuntimeError("The extractive provider does not generate text")


# ---- Ollama (local server, plain HTTP) ---------------------------------------------
def _ollama_base(base_url: Optional[str]) -> str:
    url = (base_url or os.environ.get("OLLAMA_HOST") or OLLAMA_URL).strip()
    if not url.startswith("http"):
        url = "http://" + url
    if ":" not in url.split("//", 1)[1]:
        url += ":11434"
    return url.rstrip("/").replace("0.0.0.0", "localhost")


def ollama_models(base_url: Optional[str] = None, timeout: float = 0.5) -> Optional[list[str]]:
    """Models on a running Ollama server, or None when no server answers."""
    try:
        with urllib.request.urlopen(_ollama_base(base_url) + "/api/tags", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m.get("name") or m.get("model") for m in data.get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        return None


class OllamaLLM(LLM):
    provider = "ollama"

    def __init__(self, model: Optional[str], base_url: Optional[str], temperature: float) -> None:
        self.base = _ollama_base(base_url)
        self.temperature = temperature
        if not model:
            available = ollama_models(base_url, timeout=2) or []
            default = DEFAULT_MODELS["ollama"]
            if default in available or not available:
                model = default
            else:
                model = available[0]
        self.model = model

    @property
    def sees_images(self) -> bool:
        """Ollama reports a "vision" capability for models that take images."""
        if not hasattr(self, "_vision"):
            self._vision = False
            try:
                req = urllib.request.Request(self.base + "/api/show", data=json.dumps({"model": self.model}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self._vision = "vision" in (json.loads(resp.read().decode("utf-8")).get("capabilities") or [])
            except (urllib.error.URLError, OSError, ValueError):
                pass
        return self._vision

    @staticmethod
    def _message(m: dict) -> dict:
        if isinstance(m.get("content"), str):
            return m
        images = [image_b64(b["path"])[1] for b in m["content"] if b.get("type") == "image"]
        text = "\n".join(b.get("text", "") for b in m["content"] if b.get("type") == "text")
        return {"role": m["role"], "content": text, **({"images": images} if images else {})}

    def generate(self, system, messages, max_tokens=1024):
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": system}] + [self._message(m) for m in messages],
                "options": {"temperature": self.temperature, "num_predict": max_tokens}}
        req = urllib.request.Request(self.base + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            if exc.code == 404:
                raise RuntimeError(f"Ollama has no model {self.model!r}. Run: ollama pull {self.model}") from exc
            raise RuntimeError(f"Ollama error {exc.code}: {detail}") from exc
        return Generation(data.get("message", {}).get("content", ""),
                          int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0))


# ---- Hugging Face transformers (in-process) ------------------------------------------
class HFLLM(LLM):
    provider = "hf"

    def __init__(self, model: Optional[str], temperature: float, device: str = "auto") -> None:
        from .embedders import resolve_device

        self.device = resolve_device(device)
        self.model = model or DEFAULT_MODELS["hf_gpu" if self.device == "cuda" else "hf_cpu"]
        self.temperature = temperature

    def _load(self):
        key = (self.model, self.device)
        with _HF_LOCK:
            if key not in _HF:
                try:
                    import torch
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                except ImportError as exc:
                    raise ImportError('A local Hugging Face LLM needs the "rag" extra: '
                                      'pip install "medley-waters[rag]"') from exc
                tok = AutoTokenizer.from_pretrained(self.model)
                dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
                mdl = AutoModelForCausalLM.from_pretrained(self.model, dtype=dtype)
                mdl.to(self.device).eval()
                _HF[key] = (tok, mdl)
            return _HF[key]

    def generate(self, system, messages, max_tokens=1024):
        import torch

        tok, mdl = self._load()
        chat = [{"role": "system", "content": system}] + [{"role": m["role"], "content": flatten(m["content"])}
                                                          for m in messages]
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to(self.device)
        kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "pad_token_id": tok.eos_token_id}
        if self.temperature and self.temperature > 0:
            kwargs.update(do_sample=True, temperature=self.temperature)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            out = mdl.generate(**enc, **kwargs)
        new = out[0][enc["input_ids"].shape[1]:]
        return Generation(tok.decode(new, skip_special_tokens=True).strip(),
                          int(enc["input_ids"].shape[1]), int(len(new)))


class HFVisionLLM(LLM):
    """A local vision-language model (default Qwen3-VL) that reads page images (Q-32)."""

    provider = "hf"
    sees_images = True

    def __init__(self, model: Optional[str], temperature: float, device: str = "auto") -> None:
        from .embedders import resolve_device

        self.device = resolve_device(device)
        self.model = model or DEFAULT_MODELS["hf_vision_gpu" if self.device == "cuda" else "hf_vision_cpu"]
        self.temperature = temperature

    def _load(self):
        key = ("vision", self.model, self.device)
        with _HF_LOCK:
            if key not in _HF:
                try:
                    import torch
                    from transformers import AutoModelForImageTextToText, AutoProcessor
                except ImportError as exc:
                    raise ImportError('A local vision model needs the "visual" extra: '
                                      'pip install "medley-waters[visual]"') from exc
                proc = AutoProcessor.from_pretrained(self.model)
                dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
                mdl = AutoModelForImageTextToText.from_pretrained(self.model, dtype=dtype)
                mdl.to(self.device).eval()
                _HF[key] = (proc, mdl)
            return _HF[key]

    def generate(self, system, messages, max_tokens=1024):
        import torch
        from PIL import Image

        proc, mdl = self._load()
        chat = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for m in messages:
            if isinstance(m["content"], str):
                chat.append({"role": m["role"], "content": [{"type": "text", "text": m["content"]}]})
            else:
                chat.append({"role": m["role"], "content": [
                    {"type": "image", "image": Image.open(b["path"]).convert("RGB")} if b.get("type") == "image"
                    else {"type": "text", "text": b.get("text", "")} for b in m["content"]]})
        enc = proc.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to(self.device)
        kwargs: dict[str, Any] = {"max_new_tokens": max_tokens}
        if self.temperature and self.temperature > 0:
            kwargs.update(do_sample=True, temperature=self.temperature)
        else:
            kwargs.update(do_sample=False)
        with torch.inference_mode():
            out = mdl.generate(**enc, **kwargs)
        new = out[0][enc["input_ids"].shape[1]:]
        return Generation(proc.decode(new, skip_special_tokens=True).strip(),
                          int(enc["input_ids"].shape[1]), int(len(new)))


# ---- Claude (Anthropic SDK) ----------------------------------------------------------
class AnthropicLLM(LLM):
    provider = "anthropic"
    supports_cached_prefix = True
    sees_images = True

    @staticmethod
    def _message(m: dict) -> dict:
        if isinstance(m.get("content"), str):
            return m
        blocks = []
        for b in m["content"]:
            if b.get("type") == "image":
                media, data = image_b64(b["path"])
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
            else:
                blocks.append({"type": "text", "text": b.get("text", "")})
        return {"role": m["role"], "content": blocks}

    def __init__(self, model: Optional[str]) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError('Claude needs the anthropic package: pip install "medley-waters[rag]"') from exc
        self.model = model or DEFAULT_MODELS["anthropic"]
        self.client = anthropic.Anthropic()

    def generate(self, system, messages, max_tokens=1024, cached_prefix: Optional[str] = None):
        # Thinking is adaptive by default on current models. The server-side fallback
        # re-runs a refused request on a fallback model inside the same call.
        messages = [self._message(m) for m in messages]
        if cached_prefix:  # e.g. the whole document when contextualizing its chunks (Q-21):
            # cached once, then read at a tenth of the price for every other chunk
            first = messages[0]
            messages = [{"role": first["role"], "content": [
                {"type": "text", "text": cached_prefix, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": first["content"]}]}] + list(messages[1:])
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max(max_tokens, 4096),
            system=system,
            messages=messages,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude declined to answer this request")
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
        u = response.usage
        return Generation(text.strip(), int(u.input_tokens or 0), int(u.output_tokens or 0))


# ---- OpenAI and OpenAI-compatible servers --------------------------------------------
class OpenAILLM(LLM):
    provider = "openai"

    def __init__(self, model: Optional[str], base_url: Optional[str], temperature: float) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError('OpenAI needs the openai package: pip install "medley-waters[rag]"') from exc
        self.model = model or DEFAULT_MODELS["openai"]
        self.base_url = base_url
        self.temperature = temperature
        kwargs: dict[str, Any] = {}
        if base_url:
            kwargs["base_url"] = base_url
            kwargs["api_key"] = os.environ.get("OPENAI_API_KEY") or "not-needed"
        self.client = OpenAI(**kwargs)
        # OpenAI's own models take images; for another server, say so with llm.vision_model
        self.sees_images = not base_url

    @staticmethod
    def _message(m: dict) -> dict:
        if isinstance(m.get("content"), str):
            return m
        parts = []
        for b in m["content"]:
            if b.get("type") == "image":
                media, data = image_b64(b["path"])
                parts.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})
            else:
                parts.append({"type": "text", "text": b.get("text", "")})
        return {"role": m["role"], "content": parts}

    def generate(self, system, messages, max_tokens=1024):
        messages = [self._message(m) for m in messages]
        kwargs: dict[str, Any] = {}
        if self.base_url:  # local servers honour temperature; OpenAI reasoning models reject it
            kwargs["temperature"] = self.temperature
        resp = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": system}] + messages,
            max_completion_tokens=max(max_tokens, 2048) if not self.base_url else max_tokens, **kwargs)
        text = resp.choices[0].message.content or ""
        u = resp.usage
        return Generation(text.strip(), int(getattr(u, "prompt_tokens", 0) or 0),
                          int(getattr(u, "completion_tokens", 0) or 0))


# ---- selection --------------------------------------------------------------------------
def choose_provider(cfg) -> str:
    """What ``provider="auto"`` resolves to on this machine (see module docstring)."""
    if cfg.provider != "auto":
        return cfg.provider
    if ollama_models(cfg.base_url):
        return "ollama"
    if cfg.allow_api:
        if os.environ.get("ANTHROPIC_API_KEY") and importlib.util.find_spec("anthropic"):
            return "anthropic"
        if os.environ.get("OPENAI_API_KEY") and importlib.util.find_spec("openai"):
            return "openai"
    if importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"):
        return "hf"
    log.warning("No language model found (no Ollama server, API key or transformers); "
                "answers will be extracted sentences")
    return "extractive"


def make_llm(cfg, device: str = "auto") -> LLM:
    provider = choose_provider(cfg)
    if provider == "ollama":
        return OllamaLLM(cfg.model, cfg.base_url, cfg.temperature)
    if provider == "hf":
        return HFLLM(cfg.model, cfg.temperature, device)
    if provider == "anthropic":
        return AnthropicLLM(cfg.model)
    if provider == "openai":
        return OpenAILLM(cfg.model, cfg.base_url, cfg.temperature)
    return ExtractiveLLM()


def vision_llm(cfg, llm: LLM, device: str = "auto") -> Optional[LLM]:
    """The model that answers from page images (Q-32), or None when none is available:
    the answering LLM when it sees images (Claude, OpenAI, an Ollama vision model), else
    ``llm.vision_model`` for its provider, else a local Qwen VL model when the answering
    LLM is a local Hugging Face one."""
    inner = getattr(llm, "inner", llm)
    provider = inner.provider
    if cfg.vision_model:
        if provider == "ollama":
            return OllamaLLM(cfg.vision_model, cfg.base_url, cfg.temperature)
        if provider == "anthropic":
            return AnthropicLLM(cfg.vision_model)
        if provider == "openai":
            v = OpenAILLM(cfg.vision_model, cfg.base_url, cfg.temperature)
            v.sees_images = True  # named as a vision model by the user
            return v
        if provider == "hf":
            return HFVisionLLM(cfg.vision_model, cfg.temperature, device)
        return None
    if inner.generative and inner.sees_images:
        return inner
    if provider == "hf":
        return HFVisionLLM(None, cfg.temperature, device)
    return None


# ---- tracing wrapper --------------------------------------------------------------------
class TracedLLM(LLM):
    """Wraps any LLM: records each call in the current trace (Q-18) and keeps running
    totals (calls, tokens, seconds) that evaluation uses to report cost."""

    def __init__(self, inner: LLM) -> None:
        self.inner = inner
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.seconds = 0.0

    provider = property(lambda self: self.inner.provider)
    model = property(lambda self: self.inner.model)
    generative = property(lambda self: self.inner.generative)
    sees_images = property(lambda self: self.inner.sees_images)
    name = property(lambda self: self.inner.name)

    def usage(self) -> dict[str, Any]:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "seconds": round(self.seconds, 3)}

    def generate(self, system, messages, max_tokens=1024, purpose: str = "llm",
                 cached_prefix: Optional[str] = None) -> Generation:
        import time

        from . import trace

        if cached_prefix and not getattr(self.inner, "supports_cached_prefix", False):
            first = messages[0]
            messages = [{"role": first["role"], "content": f"{cached_prefix}\n\n{first['content']}"}] \
                + list(messages[1:])
            cached_prefix = None
        if has_images(messages) and not self.inner.sees_images:  # never send images blind
            messages = [{"role": m["role"], "content": flatten(m["content"])} for m in messages]
        with trace.span(f"llm:{purpose}", "generation", provider=self.inner.provider,
                        model=self.inner.model, system=system,
                        messages=(([{"role": "user", "content": "[cached prefix] " + cached_prefix}]
                                   if cached_prefix else [])
                                  + [{"role": m["role"], "content": flatten(m["content"])} for m in messages]),
                        images=sum(1 for m in messages if isinstance(m.get("content"), list)
                                   for b in m["content"] if b.get("type") == "image")) as sp:
            t0 = time.time()
            if cached_prefix:
                gen = self.inner.generate(system, messages, max_tokens, cached_prefix=cached_prefix)
            else:
                gen = self.inner.generate(system, messages, max_tokens)
            dt = time.time() - t0
            sp.set(reply=gen.text, input_tokens=gen.input_tokens, output_tokens=gen.output_tokens)
        self.calls += 1
        self.input_tokens += gen.input_tokens
        self.output_tokens += gen.output_tokens
        self.seconds += dt
        return gen


def traced(llm: LLM) -> TracedLLM:
    return llm if isinstance(llm, TracedLLM) else TracedLLM(llm)
