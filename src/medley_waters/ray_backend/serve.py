"""Serving with Ray Serve.

One deployment class serves any TrainedModel, whatever the paradigm.

HTTP:
    GET  /<route>          -> model info (algorithm, metrics, features, classes)
    POST /<route>          {"instances": [[...], ...]}            (rows of numbers)
                       or  {"instances": [{"feat": 1.2, ...}, ...]} (records)
                       optional "return_proba": true for classifiers
                       optional "explain": true adds SHAP contributions per row (SPEC X-7)
                       and "explain_class": "LABEL" picks the class to explain
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from ray import serve

from .model import TrainedModel


@serve.deployment
class ModelDeployment:
    def __init__(self, model: TrainedModel | str) -> None:
        self.model = TrainedModel.load(model) if isinstance(model, (str, Path)) else model

    def predict(self, instances: list, return_proba: bool = False, explain: bool = False,
                explain_class: Any = None) -> dict[str, Any]:
        out: dict[str, Any] = {"predictions": np.asarray(self.model.predict(instances)).tolist()}
        if return_proba and self.model.estimator.supports_proba:
            out["probabilities"] = np.asarray(self.model.predict_proba(instances)).tolist()
            out["classes"] = self.model.classes
        if explain:
            table = self.model.explain(instances, explain_class=explain_class)
            out["explanations"] = json.loads(table.to_json(orient="records"))
        return out

    def info(self) -> dict[str, Any]:
        return self.model.info()

    async def __call__(self, request) -> dict[str, Any]:
        if request.method == "GET":
            return self.info()
        body = await request.json()
        if "instances" not in body:
            return {"error": "Body must contain 'instances': a list of rows or records"}
        try:
            return self.predict(body["instances"], bool(body.get("return_proba", False)),
                                bool(body.get("explain", False)), body.get("explain_class"))
        except Exception as exc:  # surface bad input as a JSON error, not a 500
            return {"error": str(exc)}


def serve_model(
    model: TrainedModel | str,
    *,
    name: Optional[str] = None,
    route_prefix: Optional[str] = None,
    num_replicas: int | str = 1,
    ray_actor_options: Optional[dict[str, Any]] = None,
    blocking: bool = False,
):
    """Deploy a model (object or saved directory) on Ray Serve. Returns a DeploymentHandle.

    num_replicas="auto" turns on Ray Serve autoscaling.
    """
    if not isinstance(model, TrainedModel):
        model = TrainedModel.load(model)
    name = name or model.key.replace("/", "-")
    if ray_actor_options is None:  # SPEC S-3: GPU replica only for GPU-trained models
        from ..devices import cluster_gpus

        wants_gpu = model.estimator.device_used_ == "gpu" and cluster_gpus() > 0
        ray_actor_options = {"num_cpus": 1, "num_gpus": 1 if wants_gpu else 0}
    route_prefix = route_prefix or f"/{name}"
    app = ModelDeployment.options(
        name=name, num_replicas=num_replicas, ray_actor_options=ray_actor_options,
    ).bind(model)
    return serve.run(app, name=name, route_prefix=route_prefix, blocking=blocking)


def shutdown() -> None:
    serve.shutdown()
