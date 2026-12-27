"""Serving a RAG index with Ray Serve (SPEC Q-16).

HTTP:
    GET  /<route>   -> index info (documents, chunks, models, settings)
    POST /<route>   {"question": "...", "mode": "auto|fast|agent", "session": "id",
                     "top_k": 10, "use_cache": true}
                    or {"search": "...", "top_k": 10} for passages only
"""
from __future__ import annotations

from typing import Any, Optional

from ray import serve


@serve.deployment
class RagDeployment:
    def __init__(self, index_dir: str, overrides: Optional[dict] = None) -> None:
        from .pipeline import Rag

        self.rag = Rag.load(index_dir, **(overrides or {}))

    def info(self) -> dict[str, Any]:
        return self.rag.info()

    def handle(self, body: dict) -> dict[str, Any]:
        if "search" in body:
            return {"hits": self.rag.search(str(body["search"]), body.get("top_k"))}
        if "question" not in body:
            return {"error": "Body must contain 'question' (or 'search')"}
        return self.rag.ask(str(body["question"]), mode=body.get("mode"),
                            session=str(body.get("session") or "default"),
                            use_cache=bool(body.get("use_cache", True)), top_k=body.get("top_k"))

    async def __call__(self, request) -> dict[str, Any]:
        if request.method == "GET":
            return self.info()
        try:
            body = await request.json()
            if not isinstance(body, dict):
                return {"error": "Body must be a JSON object"}
            return self.handle(body)
        except Exception as exc:  # bad input -> JSON error, not a stack trace (S-4)
            return {"error": f"{type(exc).__name__}: {exc}"}


def serve_rag(index_dir: str, *, name: str = "rag", route_prefix: Optional[str] = None,
              num_replicas: int | str = 1, overrides: Optional[dict] = None,
              ray_actor_options: Optional[dict] = None, blocking: bool = False):
    """Deploy an index on Ray Serve. A replica asks for a GPU when the cluster has one and a
    local model (embedder, reranker or Hugging Face LLM) would use it."""
    if ray_actor_options is None:
        from ..devices import cluster_gpus

        ray_actor_options = {"num_cpus": 1, "num_gpus": 1 if cluster_gpus() >= 1 else 0}
    app = RagDeployment.options(name=name, num_replicas=num_replicas,
                                ray_actor_options=ray_actor_options).bind(str(index_dir), overrides)
    return serve.run(app, name=name, route_prefix=route_prefix or f"/{name}", blocking=blocking)
