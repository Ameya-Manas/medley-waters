"""Work around a Ray Tune race that breaks experiment snapshots on Windows (SPEC T-6).

Ray Tune saves its experiment state (``experiment_state-<time>.json``) into a
local staging folder and copies that folder to the storage path in a
background thread. When it saves again, it rewrites the same file *before*
waiting for the previous copy to finish. On Linux that is harmless; on Windows
a file that another thread (or an antivirus scanner) still has open cannot be
opened for writing, so the save fails with ``PermissionError: [Errno 13]``.
Ray logs this as "Experiment state snapshotting failed".

Our tuners are internal and never resumed, so the snapshot is not needed for
the result, but the error is alarming and can repeat. The fix wraps
``TuneController.save_to_dir`` so that it

1. waits for the in-flight copy to finish before rewriting the file, and
2. retries the write a few times on ``PermissionError`` (transient locks).

The patch touches Ray internals, so it is guarded: if Ray changes and the
names are gone, it is skipped and Ray behaves as before.
"""
from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)

_PATCHED_FLAG = "_mw_snapshot_patched"
RETRIES = 5
FIRST_DELAY_S = 0.1


def _patched_save_to_dir(original):
    def save_to_dir(self, *args, **kwargs):
        syncer = getattr(getattr(self, "_storage", None), "syncer", None)
        delay = FIRST_DELAY_S
        for attempt in range(RETRIES + 1):
            if syncer is not None and hasattr(syncer, "wait"):
                try:
                    syncer.wait()  # let the previous copy release the file
                except Exception as e:  # a failed earlier copy must not block this save
                    logger.debug("previous experiment-state sync failed: %s", e)
            try:
                return original(self, *args, **kwargs)
            except PermissionError:
                if attempt == RETRIES:
                    raise
                time.sleep(delay)
                delay *= 2

    save_to_dir.__wrapped__ = original
    setattr(save_to_dir, _PATCHED_FLAG, True)
    return save_to_dir


def patch_tune_snapshot_race() -> bool:
    """Install the fix once per process. Returns True if the patch is active."""
    try:
        from ray.tune.execution.tune_controller import TuneController
    except ImportError:  # Ray layout changed: leave Ray as it is
        return False
    current = getattr(TuneController, "save_to_dir", None)
    if current is None:
        return False
    if getattr(current, _PATCHED_FLAG, False):
        return True
    TuneController.save_to_dir = _patched_save_to_dir(current)
    return True
