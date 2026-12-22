"""progress.jsonl: one line per event, for the screen, an agent or a UI (SPEC FT-4)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

FILE = "progress.jsonl"


class Progress:
    def __init__(self, folder: str | Path, started: Optional[float] = None, silent: bool = False) -> None:
        self.path, self.silent = Path(folder) / FILE, silent
        self.started = started or time.time()

    def write(self, stage: str, message: str = "", **data: Any) -> None:
        if self.silent:  # with several GPUs, only the first process reports
            return
        row = {"stage": stage, "message": message, "seconds": round(time.time() - self.started, 1), **data}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def duration(seconds: float) -> str:
    s = int(round(seconds))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s" if s < 600 else f"{round(s / 60)} min"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


class Follow:
    """Calls `show` with each new line while the training job runs in another process."""

    def __init__(self, folder: str | Path, show: Optional[Callable[[dict], None]]) -> None:
        self.path, self.show = Path(folder) / FILE, show
        self.at = self.path.stat().st_size if self.path.exists() else 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _read(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "rb") as fh:
            fh.seek(self.at)
            data = fh.read()
        whole = data[: data.rfind(b"\n") + 1]  # a line still being written waits for the next look
        self.at += len(whole)
        for line in whole.decode("utf-8", errors="replace").splitlines():
            try:
                self.show(json.loads(line))
            except ValueError:
                continue

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            self._read()

    def __enter__(self) -> "Follow":
        if self.show:
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self.show:
            self._stop.set()
            self._thread.join()
            self._read()
