"""SPEC T-6: Ray Tune's experiment snapshot survives a file held open (Windows lock)."""
import logging

import pytest
import ray
from sklearn.datasets import make_regression

import medley_waters as mw
from medley_waters.ray_backend import _compat
from medley_waters.ray_backend._compat import _patched_save_to_dir, patch_tune_snapshot_race


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    ray.init(num_cpus=2, ignore_reinit_error=True, include_dashboard=False)
    yield
    ray.shutdown()


class _Syncer:
    def __init__(self, log):
        self.log = log

    def wait(self):
        self.log.append("wait")


class _Storage:
    def __init__(self, log):
        self.syncer = _Syncer(log)


class _Controller:
    def __init__(self, fail_times):
        self.log = []
        self._storage = _Storage(self.log)
        self.fail_times = fail_times


def _flaky_save(self):
    self.log.append("save")
    if self.fail_times > 0:
        self.fail_times -= 1
        raise PermissionError(13, "Permission denied")
    return "saved"


def test_waits_for_previous_copy_then_retries_a_locked_write(monkeypatch):
    monkeypatch.setattr(_compat, "FIRST_DELAY_S", 0.0)
    ctrl = _Controller(fail_times=2)
    assert _patched_save_to_dir(_flaky_save)(ctrl) == "saved"
    assert ctrl.log == ["wait", "save", "wait", "save", "wait", "save"]


def test_gives_up_after_the_retry_budget(monkeypatch):
    monkeypatch.setattr(_compat, "FIRST_DELAY_S", 0.0)
    ctrl = _Controller(fail_times=_compat.RETRIES + 1)
    with pytest.raises(PermissionError):
        _patched_save_to_dir(_flaky_save)(ctrl)


def test_patch_is_installed_once():
    from ray.tune.execution.tune_controller import TuneController

    assert patch_tune_snapshot_race()
    first = TuneController.save_to_dir
    assert patch_tune_snapshot_race()
    assert TuneController.save_to_dir is first


def test_real_training_survives_a_locked_snapshot(monkeypatch, caplog):
    """Simulate Windows: every snapshot write hits a lock on its first try, including
    the final one Ray logs as 'Experiment state snapshotting failed'. With the fix the
    retry succeeds and nothing is logged."""
    from ray.tune.execution.tune_controller import TuneController

    patch_tune_snapshot_race()
    original = TuneController.save_to_dir.__wrapped__
    calls = {"n": 0}

    def locked_once(self, *a, **k):
        calls["n"] += 1
        if calls["n"] % 2 == 1:
            raise PermissionError(13, "Permission denied: experiment_state.json")
        return original(self, *a, **k)

    monkeypatch.setattr(TuneController, "save_to_dir", locked_once)
    monkeypatch.setattr(_compat, "FIRST_DELAY_S", 0.0)
    assert patch_tune_snapshot_race()  # wraps the locked version

    X, y = make_regression(n_samples=200, n_features=5, random_state=0)
    with caplog.at_level(logging.ERROR, logger="ray.tune"):
        model = mw.train("regression", "ridge", X, y, cv=0)
    assert calls["n"] >= 4  # at least the first and the final snapshot, each retried
    assert "snapshotting failed" not in caplog.text
    assert model.predict(X[:3]).shape == (3,)
