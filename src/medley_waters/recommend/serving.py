"""Serving a recommender with Ray Serve (SPEC U-15).

HTTP:
    GET  /<route>    -> info (algorithm, metrics, columns, users, items)
    POST /<route>    {"user": "42", "k": 10}                 top k for a user
                     {"users": ["42", "7"], "k": 10}         several users
                     {"items": ["1193", "661"], "k": 10}     an anonymous history
                     {"similar_to": "1193", "k": 10}         items like this one
                     optional "include_seen": true, "columns": ["title"]
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from ray import serve

from .recommender import Recommender


def _records(df) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", default_handler=str))


@serve.deployment
class RecommenderDeployment:
    def __init__(self, model: Recommender | str) -> None:
        self.rec = Recommender.load(model) if isinstance(model, (str, Path)) else model

    def handle(self, body: dict[str, Any]) -> dict[str, Any]:
        k = int(body.get("k", 10))
        cols = body.get("columns")
        excl = False if body.get("include_seen") else (True if body.get("exclude_seen") else None)
        dials = {"diversity": float(body.get("diversity", 0.0)), "calibrate": float(body.get("calibrate", 0.0))}
        if "similar_to" in body:
            df = self.rec.similar(body["similar_to"], k=k, with_columns=cols)
        elif "users" in body:
            df = self.rec.recommend_many(body["users"], k=k, exclude_seen=excl, with_columns=cols, **dials)
        elif "items" in body:
            df = self.rec.recommend(items=body["items"], k=k, exclude_seen=excl, with_columns=cols, **dials)
        elif "user" in body:
            df = self.rec.recommend(body["user"], k=k, exclude_seen=excl, with_columns=cols, **dials)
        else:
            return {"error": "Body must contain 'user', 'users', 'items' or 'similar_to'"}
        out: dict[str, Any] = {"recommendations": _records(df)}
        if df.attrs.get("source"):
            out["source"] = df.attrs["source"]
        return out

    async def __call__(self, request) -> dict[str, Any]:
        if request.method == "GET":
            return self.rec.info()
        try:
            body = await request.json()
            return self.handle(body)
        except Exception as exc:  # bad input -> JSON error, not a stack trace (S-4)
            return {"error": str(exc).strip("'\"")}


def serve_recommender(model: Recommender | str, *, name: Optional[str] = None,
                      route_prefix: Optional[str] = None, num_replicas: int | str = 1,
                      blocking: bool = False):
    """Deploy a recommender (object or saved folder) on Ray Serve; returns the handle.
    Scoring is a few matrix products, so replicas run on the CPU."""
    if not isinstance(model, Recommender):
        name = name or Path(str(model)).name
        model = Recommender.load(model)
    name = name or "recommender"
    app = RecommenderDeployment.options(name=name, num_replicas=num_replicas,
                                        ray_actor_options={"num_cpus": 1, "num_gpus": 0}).bind(model)
    return serve.run(app, name=name, route_prefix=route_prefix or f"/{name}", blocking=blocking)
