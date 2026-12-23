"""Serving a fine-tuned model with Ray Serve (SPEC FT-28 .. FT-30).

HTTP:
    GET  /<route>    -> info (base model, training, comparison with the original)
    POST /<route>    {"question": "Where is my order?"}          one question
                     {"questions": ["...", "..."]}               several
                     {"messages": [{"role": "user", ...}]}       a conversation
                     {"instances": [{"question": "..."}]}        rows with the training file's columns
                     optional "max_new_tokens": 200
    POST /<route>/v1/chat/completions, GET /<route>/v1/models    for programs that speak OpenAI's
                     chat format (no streaming)
"""
from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from ray import serve

from .data import row_messages
from .model import FineTunedModel, load
from .settings import FinetuneError

MAX_NEW_TOKENS = 2048  # no single request may hold the model longer than this
BATCH = 8


class Requests:
    """Turns request bodies into conversations and answers into responses. No Ray here."""

    def __init__(self, model: FineTunedModel, name: str) -> None:
        self.model, self.name = model, name
        self.default_new = int(model.report["generation"]["max_new_tokens"])

    def _new_tokens(self, value: Any) -> int:
        if value is None:
            return self.default_new
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_NEW_TOKENS:
            raise FinetuneError(f"max_new_tokens must be a whole number from 1 to {MAX_NEW_TOKENS}")
        return value

    def _question(self, text: Any) -> list[dict[str, str]]:
        if not isinstance(text, str) or not text.strip():
            raise FinetuneError("A question must be a non-empty text")
        return self._conversation([{"role": "user", "content": text}])

    def _conversation(self, messages: Any) -> list[dict[str, str]]:
        ok = isinstance(messages, list) and messages and all(
            isinstance(m, dict) and isinstance(m.get("content"), str)
            and m.get("role") in ("system", "user", "assistant") for m in messages)
        if not ok or messages[-1]["role"] != "user":
            raise FinetuneError("messages must be a list of {\"role\": \"system|user|assistant\", \"content\": text} "
                                "that ends with a user message")
        chat = [{"role": m["role"], "content": m["content"]} for m in messages]
        system = self.model.settings.system
        if system and chat[0]["role"] != "system":  # as in training
            chat = [{"role": "system", "content": system}] + chat
        return chat

    def _row(self, row: Any) -> list[dict[str, str]]:
        shape = self.model.shape
        need = shape.columns.get("messages") or shape.columns["prompt"]
        if not isinstance(row, dict) or need not in row:
            raise FinetuneError(f"Each instance must be an object with the column {need!r}")
        chat, why = row_messages(row, shape, self.model.settings.system, with_answer=False)
        if chat is None:
            raise FinetuneError(f"An instance cannot be used: {why}")
        return chat

    def parse(self, body: Any) -> tuple[list[list[dict[str, str]]], int, str]:
        """(conversations, longest answer in tokens, which key was used)."""
        kinds = {"question": lambda v: [self._question(v)], "messages": lambda v: [self._conversation(v)],
                 "questions": lambda v: [self._question(q) for q in v], "instances": lambda v: [self._row(r) for r in v]}
        used = [k for k in kinds if isinstance(body, dict) and k in body]
        if len(used) != 1:
            raise FinetuneError("The body must contain exactly one of: " + ", ".join(kinds))
        kind, value = used[0], body[used[0]]
        if kind in ("questions", "instances") and (not isinstance(value, list) or not value):
            raise FinetuneError(f"{kind} must be a non-empty list")
        return kinds[kind](value), self._new_tokens(body.get("max_new_tokens")), kind

    def parse_openai(self, body: Any) -> tuple[list[dict[str, str]], int]:
        if not isinstance(body, dict):
            raise FinetuneError("The body must be a JSON object")
        if body.get("stream"):
            raise FinetuneError("Streaming is not supported; send \"stream\": false")
        if body.get("n") not in (None, 1):
            raise FinetuneError("Only one answer per request (n = 1)")
        messages = body.get("messages")
        if isinstance(messages, list):  # content may come as a list of text parts
            messages = [{**m, "content": "".join(p.get("text", "") for p in m["content"] if isinstance(p, dict))}
                        if isinstance(m, dict) and isinstance(m.get("content"), list) else m for m in messages]
        return self._conversation(messages), self._new_tokens(body.get("max_completion_tokens") or body.get("max_tokens"))

    def openai_response(self, answer: str, cut: bool = False) -> dict[str, Any]:
        return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
                "model": self.name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "length" if cut else "stop"}]}


@serve.deployment
class FineTunedDeployment:
    def __init__(self, folder: str, name: str, device: Optional[str] = None, threads: Optional[int] = None) -> None:
        if threads:
            import torch

            torch.set_num_threads(threads)
        self.model, self.device = load(folder), device
        self.requests = Requests(self.model, name)
        self.model.warm_up(device)  # so the first request does not wait for loading

    @serve.batch(max_batch_size=BATCH, batch_wait_timeout_s=0.02)
    async def answer(self, asked: list[tuple[list[dict[str, str]], int]]) -> list[str]:
        """Questions that arrive together are answered together."""
        out: list[Any] = [None] * len(asked)
        for new in sorted({n for _, n in asked}):
            at = [i for i, (_, n) in enumerate(asked) if n == new]
            answers = await asyncio.to_thread(self.model.answer, [asked[i][0] for i in at], new, BATCH, self.device)
            for i, a in zip(at, answers):
                out[i] = a
        return out

    async def __call__(self, request) -> Any:
        from starlette.responses import JSONResponse

        path = request.url.path.rstrip("/")
        openai = path.endswith("/v1/chat/completions")
        if request.method == "GET":
            if path.endswith("/v1/models"):
                return {"object": "list", "data": [{"id": self.requests.name, "object": "model", "created": 0,
                                                    "owned_by": "medley-waters"}]}
            return self.model.info()
        try:
            body = await request.json()
            if openai:
                chat, new = self.requests.parse_openai(body)
                answer = await self.answer((chat, new))
                return self.requests.openai_response(answer, self.model.count_tokens(answer) >= new)
            chats, new, kind = self.requests.parse(body)
            answers = list(await asyncio.gather(*(self.answer((c, new)) for c in chats)))
            return {"answer": answers[0]} if kind in ("question", "messages") else {"answers": answers}
        except ValueError as exc:  # bad input, including broken JSON: the reason, not a stack trace (S-4)
            error = {"message": str(exc), "type": "invalid_request_error"} if openai else str(exc)
            return JSONResponse({"error": error}, status_code=400)


def serve_finetuned(model: FineTunedModel | str | Path, *, name: Optional[str] = None,
                    route_prefix: Optional[str] = None, num_replicas: int = 1, device: Optional[str] = None,
                    blocking: bool = False):
    """Deploy a fine-tuned model on Ray Serve; returns the handle. Each replica holds the
    whole model: on its own GPU when there is one, otherwise on an equal part of the CPUs."""
    import ray

    from ..devices import cluster_gpus, device_policy

    model = model if isinstance(model, FineTunedModel) else load(model)
    name = name or model.folder.resolve().name
    if num_replicas < 1:
        raise FinetuneError("num_replicas must be at least 1")
    if not ray.is_initialized():
        ray.init(include_dashboard=False, log_to_driver=False, ignore_reinit_error=True)
    policy, gpus = device_policy(device), int(cluster_gpus())
    if policy == "gpu" and not gpus:
        raise FinetuneError("No GPU found (mw doctor shows what mw can see)")
    if policy != "cpu" and gpus:
        if num_replicas > gpus:
            raise FinetuneError(f"{num_replicas} replicas need {num_replicas} GPUs; there {'is' if gpus == 1 else 'are'} {gpus}")
        resources, threads = {"num_cpus": 1, "num_gpus": 1}, None
    else:
        # Ray limits a process to the threads of the CPUs it reserves, and one is slow here.
        threads = max(1, (int(ray.cluster_resources().get("CPU", 1)) - 1) // num_replicas)
        resources = {"num_cpus": threads, "num_gpus": 0}
    app = FineTunedDeployment.options(name=name, num_replicas=num_replicas, ray_actor_options=resources).bind(
        str(model.folder.resolve()), name, device, threads)
    return serve.run(app, name=name, route_prefix=route_prefix or f"/{name}", blocking=blocking)
