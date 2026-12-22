"""GPU detection and device policy (SPEC H-1 .. H-3).

Rule of thumb: use a GPU when one is really available to *this process* (inside a
Ray worker that means one Ray assigned to it), and the algorithm has a GPU
implementation installed. Otherwise use the CPU.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from functools import lru_cache
from typing import Any

DEVICE_ENV = "MW_DEVICE"
DEVICES = ("auto", "gpu", "cpu")


def device_policy(requested: str | None = None) -> str:
    """Env var MW_DEVICE wins, then the argument, then 'auto'."""
    value = (os.environ.get(DEVICE_ENV) or requested or "auto").lower()
    if value in ("cuda",):
        value = "gpu"
    if value not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {value!r}")
    return value


@lru_cache(maxsize=1)
def local_gpus() -> list[dict[str, Any]]:
    """GPUs physically visible to this machine (not only to this process)."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout
            gpus = []
            for line in out.strip().splitlines():
                name, mem = [p.strip() for p in line.split(",")]
                gpus.append({"name": name, "memory_mb": int(float(mem))})
            return gpus
        except Exception:
            pass
    if importlib.util.find_spec("torch"):
        try:
            import torch

            return [{"name": torch.cuda.get_device_name(i),
                     "memory_mb": torch.cuda.get_device_properties(i).total_memory // 2**20}
                    for i in range(torch.cuda.device_count())]
        except Exception:
            pass
    return []


def _in_ray_worker() -> bool:
    try:
        import ray

        return ray.is_initialized() and ray.get_runtime_context().worker.mode == ray.WORKER_MODE
    except Exception:
        return False


def gpu_available_here() -> bool:
    """Is a GPU usable by the current process right now?"""
    if _in_ray_worker():
        import ray

        return len(ray.get_gpu_ids()) > 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return False
    return len(local_gpus()) > 0


def cluster_gpus() -> float:
    """GPUs in the Ray cluster (0 when Ray is not running)."""
    try:
        import ray

        if ray.is_initialized():
            return float(ray.cluster_resources().get("GPU", 0))
    except Exception:
        pass
    return 0.0


def backends() -> dict[str, dict[str, Any]]:
    """Which GPU-capable libraries are installed, and whether their build supports CUDA."""
    out: dict[str, dict[str, Any]] = {}

    def has(mod: str) -> bool:
        return importlib.util.find_spec(mod) is not None

    if has("xgboost"):
        import xgboost

        out["xgboost"] = {"installed": True, "version": xgboost.__version__,
                          "cuda_build": bool(xgboost.build_info().get("USE_CUDA"))}
    else:
        out["xgboost"] = {"installed": False}
    if has("lightgbm"):
        import lightgbm

        out["lightgbm"] = {"installed": True, "version": lightgbm.__version__,
                           "cuda_build": None}  # only known by trying (see H-4)
    else:
        out["lightgbm"] = {"installed": False}
    if has("catboost"):
        import catboost

        out["catboost"] = {"installed": True, "version": catboost.__version__, "cuda_build": True}
    else:
        out["catboost"] = {"installed": False}
    out["cuml"] = {"installed": has("cuml")}
    if has("torch"):
        import torch

        out["torch"] = {"installed": True, "version": torch.__version__,
                        "cuda_build": torch.version.cuda is not None}
    else:
        out["torch"] = {"installed": False}
    # SPEC N: text embeddings and fine-tuned language models ("text" extra)
    out["sentence_transformers"] = {"installed": has("sentence_transformers")}
    out["transformers"] = {"installed": has("transformers")}
    # SPEC Q: retrieval-augmented generation ("rag" extra)
    out["faiss"] = {"installed": has("faiss")}
    out["pypdf"] = {"installed": has("pypdf")}
    out["python_docx"] = {"installed": has("docx")}
    out["anthropic"] = {"installed": has("anthropic")}
    out["openai"] = {"installed": has("openai")}
    # SPEC FT: LLM fine-tuning ("finetune" extra)
    for mod in ("trl", "peft", "bitsandbytes"):
        out[mod] = {"installed": has(mod)}
    return out


def hardware() -> dict[str, Any]:
    """JSON report of devices and GPU backends (SPEC H-1, A-4)."""
    gpus = local_gpus()
    return {
        "local_gpus": gpus,
        "cluster_gpus": cluster_gpus(),
        "device_policy": device_policy(),
        "backends": backends(),
        "install_hint": install_hint(gpus),
    }


def nvidia_card_without_driver() -> bool:
    """Linux: an NVIDIA card is on the PCI bus but no driver is loaded (SPEC I-3)."""
    if not os.path.isdir("/sys/bus/pci/devices") or shutil.which("nvidia-smi"):
        return False
    try:
        for dev in os.listdir("/sys/bus/pci/devices"):
            base = os.path.join("/sys/bus/pci/devices", dev)
            with open(os.path.join(base, "vendor")) as f:
                vendor = f.read().strip()
            with open(os.path.join(base, "class")) as f:
                cls = f.read().strip()
            # 0x10de = NVIDIA; class 0x03xxxx = display controller
            if vendor == "0x10de" and cls.startswith("0x03"):
                return not os.path.exists("/proc/driver/nvidia/version")
    except OSError:
        return False
    return False


def install_hint(gpus: list | None = None) -> str:
    gpus = local_gpus() if gpus is None else gpus
    if gpus:
        return ('pip install "medley-waters[gpu]"  # CUDA builds of XGBoost/CatBoost, '
                "cuML (Linux) and PyTorch")
    if nvidia_card_without_driver():
        return ("an NVIDIA GPU is present but its driver is not installed (nvidia-smi not "
                "found): install the NVIDIA driver, then run mw doctor again")
    return 'pip install "medley-waters[boosting]"  # no GPU found; CPU builds only'
