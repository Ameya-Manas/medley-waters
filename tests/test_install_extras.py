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
