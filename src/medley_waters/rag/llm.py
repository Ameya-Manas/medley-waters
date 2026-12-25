"""Language models that write answers (SPEC Q-11).

Providers (``llm.provider``):
- ``ollama``: a local Ollama server (no key). Default model ``qwen3.5:4b`` if pulled,
  otherwise the first model the server has.
- ``hf``: a Hugging Face chat model run in-process with transformers (no key). Default
  ``Qwen/Qwen3.5-4B`` on a GPU, ``Qwen/Qwen3.5-2B`` on a CPU (Q-35), with thinking off.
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

Tool calls (Q-36): ``generate(..., tools=[...])`` offers functions to the model in the
provider's own format (Claude ``tools``, OpenAI ``tools``, Ollama ``tools``, the chat
template's tools for a local model) and returns them in ``Generation.tool_calls``. In the
messages, a turn that called tools is ``{"role": "assistant", "content": text,
"tool_calls": [{"id", "name", "arguments"}]}`` and each result is ``{"role": "tool",
"tool_call_id": id, "name": name, "content": text}``; every provider converts them.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medley_waters")

DEFAULT_MODELS = {
    "ollama": "qwen3.5:4b",
    "hf_gpu": "Qwen/Qwen3.5-4B",
    "hf_cpu": "Qwen/Qwen3.5-2B",
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-5-mini",
    "hf_vision_gpu": "Qwen/Qwen3-VL-4B-Instruct",
    "hf_vision_cpu": "Qwen/Qwen3-VL-2B-Instruct",
}
OLLAMA_URL = "http://localhost:11434"
_HF: dict[tuple, Any] = {}
_HF_LOCK = threading.Lock()


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:12])

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class Generation:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list = field(default_factory=list)  # ToolCall, when tools were offered (Q-36)
    raw: Any = None  # provider-specific assistant content to send back unchanged (Claude)

    def as_message(self) -> dict:
        """The assistant turn to append to the conversation."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            msg["tool_calls"] = [c.to_dict() for c in self.tool_calls]
        if self.raw is not None:
            msg["_raw"] = self.raw
        return msg


def tool_schema(name: str, description: str, params: dict[str, str], required=None) -> dict:
    """A provider-neutral function definition: every parameter is a string."""
    return {"name": name, "description": description,
            "parameters": {"type": "object",
                           "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
                           "required": list(required if required is not None else params)}}


_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def strip_thinking(text: str) -> str:
    """Drop a reasoning block that a model printed before its reply."""
    text = _THINK.sub("", text)
    if "</think>" in text:  # the opening tag was in the prompt
        text = text.split("</think>", 1)[1]
    return text.strip()


def parse_text_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Tool calls that a local model wrote as text: ``<tool_call>{"name", "arguments"}</tool_call>``
    (Qwen2.5 / Qwen3) or ``<tool_call><function=name><parameter=p>v</parameter>...`` (Qwen3.5).
    Returns the text without them, and the calls."""
    calls: list[ToolCall] = []
    for block in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S):
        block = block.strip()
        fn = re.search(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", block, re.S)
        if fn:
            args = {k: v.strip() for k, v in re.findall(r"<parameter=([^>\s]+)>(.*?)(?:</parameter>|$)",
                                                         fn.group(2), re.S)}
            calls.append(ToolCall(fn.group(1).strip(), args))
            continue
        try:
            obj = json.loads(block)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments") or obj.get("parameters") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            calls.append(ToolCall(str(obj["name"]), args if isinstance(args, dict) else {}))
    rest = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", text, flags=re.S).strip()
    return rest, calls


def image_b64(path: str) -> tuple[str, str]:
    """(media type, base64 data) of an image file."""
    import base64

    ext = os.path.splitext(path)[1].lower()
    media = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(ext, "image/jpeg")
    with open(path, "rb") as fh:
        return media, base64.b64encode(fh.read()).decode("ascii")


def flatten(content) -> str:
    """Text of a message content (images become a short placeholder)."""
    if content is None:
        return ""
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
    # Takes ``tools`` (and ``tool_choice``) in generate() and returns Generation.tool_calls (Q-36).
    supports_tools = False

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}" if self.model else self.provider

    def generate(self, system: str, messages: list[dict[str, str]], max_tokens: int = 1024) -> Generation:
        raise NotImplementedError  # pragma: no cover

    def unload(self) -> None:
        """Give a local model's memory back; the next call loads it again. Nothing for an API."""


def plain_messages(messages: list[dict]) -> list[dict]:
    """Tool turns written as ordinary text, for a model that was not given tools."""
    out = []
    for m in messages:
        if m.get("role") == "tool":
            out.append({"role": "user", "content": f"Result of {m.get('name', 'tool')}:\n{flatten(m['content'])}"})
        elif m.get("tool_calls"):
            calls = "; ".join(f"{c['name']}({json.dumps(c['arguments'])})" for c in m["tool_calls"])
            out.append({"role": "assistant", "content": (flatten(m.get("content")) + f"\n[called {calls}]").strip()})
        else:
            out.append({k: v for k, v in m.items() if k != "_raw"})
    merged: list[dict] = []  # some chat templates need user and assistant turns to alternate
    for m in out:
        if merged and merged[-1]["role"] == m["role"] == "user" and isinstance(m["content"], str) \
                and isinstance(merged[-1]["content"], str):
            merged[-1] = {"role": "user", "content": merged[-1]["content"] + "\n\n" + m["content"]}
        else:
            merged.append(m)
    return merged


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
    supports_tools = True  # set to False when the server says the model cannot use tools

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
        if m.get("role") == "tool":
            return {"role": "tool", "content": flatten(m["content"]), "tool_name": m.get("name", "")}
        if m.get("tool_calls"):
            return {"role": "assistant", "content": flatten(m.get("content")),
                    "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                   for c in m["tool_calls"]]}
        if isinstance(m.get("content"), str):
            return {"role": m["role"], "content": m["content"]}
        images = [image_b64(b["path"])[1] for b in m["content"] if b.get("type") == "image"]
        text = "\n".join(b.get("text", "") for b in m["content"] if b.get("type") == "text")
        return {"role": m["role"], "content": text, **({"images": images} if images else {})}

    def unload(self) -> None:
        try:
            req = urllib.request.Request(self.base + "/api/generate", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"model": self.model, "keep_alive": 0}).encode("utf-8"))
            urllib.request.urlopen(req, timeout=10).close()
        except (urllib.error.URLError, OSError):  # it also leaves by itself after a while
            pass

    def _context(self, characters: int, max_tokens: int) -> Optional[int]:
        """Ollama cuts a long prompt silently at 4,096 tokens (its default below 24 GB of GPU
        memory), so ask for more when needed. Never less than before: a change reloads the model."""
        need = characters // 3 + max_tokens
        size = next((n for n in (4096, 8192, 16384, 32768, 65536) if n >= need), 131072)
        self._num_ctx = max(size, getattr(self, "_num_ctx", 4096))
        return self._num_ctx if self._num_ctx > 4096 else None

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.base + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate(self, system, messages, max_tokens=1024, tools=None, tool_choice="auto"):
        use_tools = bool(tools) and self.supports_tools and tool_choice != "none"
        if not use_tools and any(m.get("role") == "tool" or m.get("tool_calls") for m in messages) \
                and not self.supports_tools:
            messages = plain_messages(messages)
        body: dict[str, Any] = {
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}] + [self._message(m) for m in messages],
            "options": {"temperature": self.temperature, "num_predict": max_tokens}}
        if use_tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        context = self._context(sum(len(str(m.get("content"))) for m in body["messages"])
                                + len(json.dumps(body.get("tools") or "")), max_tokens)
        if context:
            body["options"]["num_ctx"] = context
        if getattr(self, "_think_off", True):
            body["think"] = False  # thinking models (Qwen3.5) answer directly; Q-35
        while True:
            try:
                data = self._post(body)
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                if exc.code == 404:
                    raise RuntimeError(f"Ollama has no model {self.model!r}. Run: ollama pull {self.model}") from exc
                if exc.code == 400 and "tools" in body and "tool" in detail.lower():
                    log.info("Ollama model %s does not support tools; using the JSON protocol", self.model)
                    self.supports_tools = False
                    return self.generate(system, messages, max_tokens)
                if exc.code == 400 and "think" in body and "think" in detail.lower():
                    self._think_off = False
                    body.pop("think")
                    continue
                raise RuntimeError(f"Ollama error {exc.code}: {detail}") from exc
        msg = data.get("message", {}) or {}
        calls = [ToolCall(c["function"]["name"], c["function"].get("arguments") or {})
                 for c in (msg.get("tool_calls") or []) if c.get("function", {}).get("name")]
        text = strip_thinking(msg.get("content", "") or "")
        if use_tools and not calls:  # some models print the call as text
            text, calls = parse_text_tool_calls(text)
        return Generation(text, int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0),
                          tool_calls=calls)


# ---- Hugging Face transformers (in-process) ------------------------------------------
def _gpu_dtype(model: str):
    """bf16, except for weights stored in fp16, such as a merged fine-tuned model: bf16 would
    round away part of what fine-tuning changed (FT-3)."""
    import torch
    from transformers import AutoConfig

    stored = getattr(AutoConfig.from_pretrained(model), "dtype", None)
    return torch.float16 if stored in (torch.float16, "float16") else torch.bfloat16


class HFLLM(LLM):
    provider = "hf"

    def __init__(self, model: Optional[str], temperature: float, device: str = "auto") -> None:
        from .embedders import resolve_device

        self.device = resolve_device(device)
        self.model = model or DEFAULT_MODELS["hf_gpu" if self.device == "cuda" else "hf_cpu"]
        self.temperature = temperature

    @property
    def supports_tools(self) -> bool:
        """The model's chat template renders tools (Qwen2.5, Qwen3, Qwen3.5, Llama 3.1+...)."""
        tok, _ = self._load()
        return "tools" in str(getattr(tok, "chat_template", "") or "")

    @staticmethod
    def _template_message(m: dict) -> dict:
        if m.get("role") == "tool":
            return {"role": "tool", "content": flatten(m["content"]), "name": m.get("name", "")}
        out = {"role": m["role"], "content": flatten(m.get("content"))}
        if m.get("tool_calls"):
            out["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in m["tool_calls"]]
        return out

    def unload(self) -> None:
        import gc

        with _HF_LOCK:
            found = _HF.pop((self.model, self.device), None) is not None
        if found:
            gc.collect()
            if self.device == "cuda":
                import torch

                torch.cuda.empty_cache()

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
                dtype = _gpu_dtype(self.model) if self.device == "cuda" else torch.float32
                mdl = AutoModelForCausalLM.from_pretrained(self.model, dtype=dtype)
                mdl.to(self.device).eval()
                _HF[key] = (tok, mdl)
            return _HF[key]

    def generate(self, system, messages, max_tokens=1024, tools=None, tool_choice="auto"):
        import torch

        tok, mdl = self._load()
        use_tools = bool(tools) and tool_choice != "none" and self.supports_tools
        if not self.supports_tools:
            messages = plain_messages(messages)
        chat = [{"role": "system", "content": system}] + [self._template_message(m) for m in messages]
        extra: dict[str, Any] = {"tools": [{"type": "function", "function": t} for t in tools]} if use_tools else {}
        template = str(getattr(tok, "chat_template", "") or "")
        if "enable_thinking" in template:
            extra["enable_thinking"] = False  # Qwen3 / Qwen3.5: answer without a reasoning block (Q-35)
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **extra)
        enc = tok(prompt, return_tensors="pt").to(self.device)
        stop = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
                if isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_token_id", None)]
        kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "pad_token_id": tok.pad_token_id or stop[0],
                                  "eos_token_id": stop}
        if self.temperature and self.temperature > 0:
            kwargs.update(do_sample=True, temperature=self.temperature)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            out = mdl.generate(**enc, **kwargs)
        new = out[0][enc["input_ids"].shape[1]:]
        text = strip_thinking(tok.decode(new, skip_special_tokens=True))
        calls: list[ToolCall] = []
        if use_tools:
            text, calls = parse_text_tool_calls(text)
        return Generation(text, int(enc["input_ids"].shape[1]), int(len(new)), tool_calls=calls)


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
    supports_tools = True

    @classmethod
    def _messages(cls, messages: list[dict]) -> list[dict]:
        """Tool results of one turn go together in one user message, as Claude expects."""
        out: list[dict] = []
        for m in messages:
            if m.get("role") == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"],
                         "content": cls._message({"role": "user", "content": m["content"]})["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                        and out[-1]["content"] and out[-1]["content"][-1].get("type") == "tool_result":
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif m.get("_raw") is not None:  # Claude's own blocks, thinking included, sent back as they were
                out.append({"role": "assistant", "content": m["_raw"]})
            elif m.get("tool_calls"):
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]}
                           for c in m["tool_calls"]]
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append(cls._message(m))
        merged: list[dict] = []  # e.g. "stop searching" right after tool results: one user turn
        for m in out:
            if merged and merged[-1]["role"] == m["role"] == "user":
                def blocks(c):
                    return [{"type": "text", "text": c}] if isinstance(c, str) else list(c)
                merged[-1] = {"role": "user", "content": blocks(merged[-1]["content"]) + blocks(m["content"])}
            else:
                merged.append(m)
        return merged

    @staticmethod
    def _message(m: dict) -> dict:
        if isinstance(m.get("content"), str):
            return {"role": m["role"], "content": m["content"]}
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

    def generate(self, system, messages, max_tokens=1024, cached_prefix: Optional[str] = None,
                 tools=None, tool_choice="auto"):
        # Thinking is adaptive by default on current models. The server-side fallback
        # re-runs a refused request on a fallback model inside the same call.
        messages = self._messages(messages)
        if cached_prefix:  # e.g. the whole document when contextualizing its chunks (Q-21):
            # cached once, then read at a tenth of the price for every other chunk
            first = messages[0]
            messages = [{"role": first["role"], "content": [
                {"type": "text", "text": cached_prefix, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": first["content"]}]}] + list(messages[1:])
        kwargs: dict[str, Any] = {}
        if tools:  # tools stay defined while the history holds tool calls; "none" stops new ones
            kwargs["tools"] = [{"name": t["name"], "description": t["description"],
                                "input_schema": t["parameters"]} for t in tools]
            kwargs["tool_choice"] = {"type": "none" if tool_choice == "none" else "auto"}
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max(max_tokens, 4096),
            system=system,
            messages=messages,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **kwargs,
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude declined to answer this request")
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
        calls = [ToolCall(b.name, dict(b.input or {}), b.id) for b in response.content
                 if getattr(b, "type", "") == "tool_use"]
        raw = None
        if calls:
            raw = [b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else b for b in response.content]
        u = response.usage
        return Generation(text.strip(), int(u.input_tokens or 0), int(u.output_tokens or 0),
                          tool_calls=calls, raw=raw)


# ---- OpenAI and OpenAI-compatible servers --------------------------------------------
class OpenAILLM(LLM):
    provider = "openai"
    supports_tools = True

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
        if m.get("role") == "tool":
            return {"role": "tool", "tool_call_id": m["tool_call_id"], "content": flatten(m["content"])}
        if m.get("tool_calls"):
            return {"role": "assistant", "content": flatten(m.get("content")) or None,
                    "tool_calls": [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                   for c in m["tool_calls"]]}
        if isinstance(m.get("content"), str):
            return {"role": m["role"], "content": m["content"]}
        parts = []
        for b in m["content"]:
            if b.get("type") == "image":
                media, data = image_b64(b["path"])
                parts.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})
            else:
                parts.append({"type": "text", "text": b.get("text", "")})
        return {"role": m["role"], "content": parts}

    def generate(self, system, messages, max_tokens=1024, tools=None, tool_choice="auto"):
        messages = [self._message(m) for m in messages]
        kwargs: dict[str, Any] = {}
        if self.base_url:  # local servers honour temperature; OpenAI reasoning models reject it
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]
            kwargs["tool_choice"] = "none" if tool_choice == "none" else "auto"
        kwargs.update(model=self.model, messages=[{"role": "system", "content": system}] + messages,
                      max_completion_tokens=max(max_tokens, 2048) if not self.base_url else max_tokens)
        if self.base_url and getattr(self, "_think_off", True):  # vLLM, llama.cpp, SGLang; as with Ollama (Q-35)
            try:
                resp = self.client.chat.completions.create(
                    **kwargs, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            except Exception as exc:
                if getattr(exc, "status_code", None) not in (400, 422):
                    raise
                self._think_off = False  # a server that does not know the setting
                resp = self.client.chat.completions.create(**kwargs)
        else:
            resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        text = strip_thinking(msg.content or "")
        calls = []
        for c in getattr(msg, "tool_calls", None) or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except ValueError:
                args = {}
            calls.append(ToolCall(c.function.name, args if isinstance(args, dict) else {}, c.id))
        if tools and not calls and "<tool_call>" in text:  # a local server that returns calls as text
            text, calls = parse_text_tool_calls(text)
        u = resp.usage
        return Generation(text, int(getattr(u, "prompt_tokens", 0) or 0),
                          int(getattr(u, "completion_tokens", 0) or 0), tool_calls=calls)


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
    supports_tools = property(lambda self: bool(getattr(self.inner, "supports_tools", False)))
    supports_cached_prefix = property(lambda self: bool(getattr(self.inner, "supports_cached_prefix", False)))
    name = property(lambda self: self.inner.name)

    def unload(self) -> None:
        self.inner.unload()

    def usage(self) -> dict[str, Any]:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "seconds": round(self.seconds, 3)}

    def generate(self, system, messages, max_tokens=1024, purpose: str = "llm",
                 cached_prefix: Optional[str] = None, tools=None, tool_choice: str = "auto") -> Generation:
        import time

        from . import trace

        if tools and not self.supports_tools:
            tools = None
        if not tools and any(m.get("role") == "tool" or m.get("tool_calls") for m in messages) \
                and not self.supports_tools:
            messages = plain_messages(messages)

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
                                  + [{"role": m["role"], "content": flatten(m.get("content"))
                                      + "".join(f"\n[tool call {c['name']}({json.dumps(c['arguments'])})]"
                                                for c in m.get("tool_calls") or [])} for m in messages]),
                        tools=[t["name"] for t in tools] if tools else None,
                        images=sum(1 for m in messages if isinstance(m.get("content"), list)
                                   for b in m["content"] if b.get("type") == "image")) as sp:
            t0 = time.time()
            kwargs: dict[str, Any] = {}
            if cached_prefix:
                kwargs["cached_prefix"] = cached_prefix
            if tools:
                kwargs.update(tools=tools, tool_choice=tool_choice)
            gen = self.inner.generate(system, messages, max_tokens, **kwargs)
            dt = time.time() - t0
            sp.set(reply=gen.text, input_tokens=gen.input_tokens, output_tokens=gen.output_tokens,
                   **({"tool_calls": [c.to_dict() for c in gen.tool_calls]} if gen.tool_calls else {}))
        self.calls += 1
        self.input_tokens += gen.input_tokens
        self.output_tokens += gen.output_tokens
        self.seconds += dt
        return gen


def traced(llm: LLM) -> TracedLLM:
    return llm if isinstance(llm, TracedLLM) else TracedLLM(llm)
