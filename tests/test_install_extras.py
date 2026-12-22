"""SPEC I-5, I-6: every extra installs from plain PyPI on Python 3.10 to 3.13."""
import re
import sys
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib") if sys.version_info >= (3, 11) else pytest.importorskip("tomli")

EXTRAS = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())[
    "project"]["optional-dependencies"]


def test_cuml_floor_skips_placeholder_releases():
    """I-6: cuml-cu12 < 25.10 is a stub that needs pypi.nvidia.com and has no 3.13 wheel."""
    cuml = [r for r in EXTRAS["gpu"] if r.startswith("cuml")]
    assert len(cuml) == 1
    assert re.match(r"cuml-cu12>=25\.10\b", cuml[0])
    assert "platform_system == 'Linux'" in cuml[0]


def test_all_leaves_out_gpu():
    """I-6: "all" must not pull cuML; GPU machines add the "gpu" extra."""
    assert not any("cuml" in r for r in EXTRAS["all"])
    assert "gpu" not in EXTRAS["all"][0]


def test_driver_hint(monkeypatch):
    """I-3: an NVIDIA card without a driver gets a driver hint, not a pip command."""
    from medley_waters import devices

    monkeypatch.setattr(devices, "nvidia_card_without_driver", lambda: True)
    assert "driver" in devices.install_hint(gpus=[])
    monkeypatch.setattr(devices, "nvidia_card_without_driver", lambda: False)
    assert "boosting" in devices.install_hint(gpus=[])


def test_finetune_extra_needs_python_311():
    """FT-19, I-5: TRL and PEFT need 3.11, so on 3.10 the extra must resolve to nothing."""
    assert EXTRAS["finetune"] and all("python_version >= '3.11'" in r for r in EXTRAS["finetune"])
    assert "finetune" in EXTRAS["all"][0]
    assert any(r.startswith("trl") and "<2" in r for r in EXTRAS["finetune"])


def test_finetune_says_what_is_missing(monkeypatch):
    """FT-19: a sentence, not an ImportError from deep inside a library."""
    from medley_waters.finetune import settings

    monkeypatch.setattr(settings.sys, "version_info", (3, 10, 0))
    with pytest.raises(ValueError, match="Python 3.11 or newer"):
        settings.require_finetune()
