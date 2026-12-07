"""Background jobs for the MCP server (SPEC P-5).

Training a model can take minutes or hours, longer than an MCP client waits for one tool
call. So ``train_model``, ``predict``, ``explain`` (with data) and ``rag_index`` start a
*job*: a separate ``python -m medley_waters ...`` process, the same command a user would
type. The tool returns a job id; ``job_status`` shows progress (the last lines of the
log) and the result when it ends.

Why a separate process and not a thread:
- Ray, PyTorch and the boosting libraries print to stdout/stderr and hold locks; in
  their own process they cannot disturb the MCP connection.
- A job can be cancelled for real (the whole process tree is killed).
- A crash (out of memory...) ends the job, not the server.

Each job keeps two files in ``<state>/jobs/``: ``<id>.json`` (what was run and its
state) and ``<id>.log`` (everything the command printed). The model folder or prediction
file is written where the user asked, inside the workspace.
"""
from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

FINAL = ("succeeded", "failed", "cancelled", "lost")


@dataclass
class Job:
    id: str
    kind: str
    argv: list[str]
    title: str
    created: float
    status: str = "queued"  # queued -> running -> succeeded | failed | cancelled; lost
    started: Optional[float] = None
    ended: Optional[float] = None
    returncode: Optional[int] = None
    pid: Optional[int] = None
    outputs: dict[str, str] = field(default_factory=dict)  # e.g. {"model": path}
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("created", "started", "ended"):  # readable local times
            d[k] = None if d[k] is None else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(d[k]))
        now = time.time()
        d["seconds"] = round((self.ended or now) - (self.started or now), 1) if self.started else 0.0
        d["command"] = "mw " + " ".join(_quote(a) for a in self.argv)
        del d["argv"]
        return d


def _quote(a: str) -> str:
    return f'"{a}"' if (" " in a or not a) else a


class JobManager:
    """Runs jobs one or a few at a time; the rest wait in a queue."""

    def __init__(self, folder: Path, max_parallel: int = 1, cwd: Optional[Path] = None,
                 python: Optional[str] = None) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.cwd = cwd
        self.python = python or sys.executable
        self._slots = threading.Semaphore(max(1, int(max_parallel)))
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._finishers: dict[str, Callable[[Job], Optional[dict]]] = {}
        self._load_previous()

    # ---- persistence -------------------------------------------------------------------
    def _meta(self, job_id: str) -> Path:
        return self.folder / f"{job_id}.json"

    def log_path(self, job_id: str) -> Path:
        return self.folder / f"{job_id}.log"

    def _save(self, job: Job) -> None:
        tmp = self._meta(job.id).with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(job), indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self._meta(job.id))

    def _load_previous(self) -> None:
        """Jobs from an earlier server run are listed too. One that had not ended when
        that server stopped cannot be followed any more: it is marked 'lost'."""
        for f in sorted(self.folder.glob("*.json")):
            try:
                job = Job(**json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                continue
            if job.status not in FINAL:
                job.status = "lost"
                job.error = ("the MCP server stopped while this job was queued or running; "
                             "its log and any output it wrote are still on disk")
                job.ended = job.ended or time.time()
                self._save(job)
            self._jobs[job.id] = job

    # ---- running -----------------------------------------------------------------------
    def submit(self, kind: str, argv: list[str], title: str, *, outputs: Optional[dict] = None,
               finish: Optional[Callable[[Job], Optional[dict]]] = None) -> Job:
        job_id = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        job = Job(id=job_id, kind=kind, argv=list(argv), title=title, created=time.time(),
                  outputs=dict(outputs or {}))
        with self._lock:
            self._jobs[job_id] = job
            if finish is not None:
                self._finishers[job_id] = finish
            self._save(job)
        threading.Thread(target=self._run, args=(job,), name=f"mw-job-{job_id}", daemon=True).start()
        return job

    def _run(self, job: Job) -> None:
        with self._slots:
            with self._lock:
                if job.status == "cancelled":
                    return
                job.status, job.started = "running", time.time()
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
                   "RAY_AIR_NEW_OUTPUT": "0"}
            kwargs: dict[str, Any] = {}
            if os.name == "nt":
                # No console window pops up when the server runs under Claude Desktop, and
                # the job gets its own process group so it can be stopped as a tree.
                kwargs["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                           | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            else:
                kwargs["start_new_session"] = True
            try:
                with open(self.log_path(job.id), "w", encoding="utf-8", errors="replace") as log:
                    log.write(f"$ {job.public()['command']}\n")
                    log.flush()
                    proc = subprocess.Popen([self.python, "-m", "medley_waters", *job.argv],
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            cwd=str(self.cwd) if self.cwd else None, env=env, **kwargs)
                    with self._lock:
                        self._procs[job.id], job.pid = proc, proc.pid
                        cancelled = job.status == "cancelled"
                        self._save(job)
                    if cancelled:  # cancel_job arrived while the process was starting
                        _kill_tree(proc)
                    code = proc.wait()
            except OSError as exc:
                code, job.error = -1, f"could not start: {exc}"
            # The status turns final only after the result is read, so a caller that sees
            # "succeeded" also sees the result.
            final = "succeeded" if code == 0 else "failed"
            error = job.error or (None if code == 0 else _last_error(self.log_path(job.id)))
            result = None
            finish = self._finishers.pop(job.id, None)
            if code == 0 and finish is not None and job.status != "cancelled":
                try:
                    result = finish(job)
                except Exception as exc:  # the job ran; only reading its output failed
                    error = f"finished, but reading its output failed: {exc}"
            with self._lock:
                self._procs.pop(job.id, None)
                job.returncode, job.result, job.error = code, result, error
                if job.status != "cancelled":
                    job.status, job.ended = final, time.time()
                self._save(job)

    # ---- queries -----------------------------------------------------------------------
    def get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"No job {job_id!r}. Known jobs: {', '.join(list(self._jobs)[-10:]) or 'none'}")
        return job

    def list(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created)

    def tail(self, job_id: str, lines: int = 15) -> list[str]:
        path = self.log_path(job_id)
        if lines <= 0 or not path.exists():
            return []
        with open(path, "rb") as fh:  # read only the end of a long log
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 64 * 1024))
            text = fh.read().decode("utf-8", errors="replace")
        rows = [r for r in text.replace("\r", "\n").splitlines() if r.strip()]
        return rows[-lines:]

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        with self._lock:
            if job.status in FINAL:
                return job
            job.status = "cancelled"
            job.ended = time.time()
            proc = self._procs.get(job_id)
            self._save(job)
        if proc is not None:
            _kill_tree(proc)
        return job

    def shutdown(self) -> None:
        """Stop running jobs when the server exits, so no orphan training is left behind."""
        for job_id in list(self._procs):
            self.cancel(job_id)


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop a job and everything it started (Ray starts helper processes)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
        except OSError:
            pass


def _last_error(log: Path) -> Optional[str]:
    try:
        rows = [r for r in log.read_text(encoding="utf-8", errors="replace").splitlines() if r.strip()]
    except OSError:
        return None
    for r in reversed(rows):
        if r.startswith("error:"):
            return r[len("error:"):].strip()
    return rows[-1] if rows else None
