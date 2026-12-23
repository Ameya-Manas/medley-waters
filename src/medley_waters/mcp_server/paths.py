"""Which files the MCP server may touch (SPEC P-4).

An agent sends paths as plain strings. Before the server reads or writes anything, each
path is resolved (``~`` expanded, relative paths taken from the first root, ``..`` and
symlinks followed) and MUST land inside one of the workspace roots the user gave with
``mw mcp --root``. Remote URIs (``s3://``, ``https://``...) are refused unless the user
started the server with ``--allow-remote``.

Windows: drive letters and case are compared with ``os.path.normcase``, and a path on
another drive than every root is simply outside.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_GLOB = re.compile(r"[*?\[]")


class PathNotAllowed(ValueError):
    """A path outside the workspace roots, or a remote URI that is not allowed."""


def _norm(p: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def is_inside(path: str | Path, root: str | Path) -> bool:
    """True when ``path`` is ``root`` itself or below it (both already resolved)."""
    p, r = _norm(path), _norm(root)
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:  # different drives on Windows
        return False


@dataclass
class Workspace:
    roots: list[Path]
    allow_remote: bool = False
    models_dir: Optional[Path] = None
    rag_index: Optional[Path] = None
    state_dir: Optional[Path] = None

    def __post_init__(self) -> None:
        if not self.roots:
            raise ValueError("The MCP server needs at least one workspace root")
        self.roots = [Path(os.path.expanduser(str(r))).resolve() for r in self.roots]
        for r in self.roots:
            if not r.is_dir():
                raise ValueError(f"Workspace root {r} is not a folder")
        home = self.roots[0]
        self.models_dir = self.path(self.models_dir or home / "mw-models", must_exist=False)
        default_index = os.environ.get("MW_RAG_INDEX") or "mw-rag-index"
        self.rag_index = self.path(self.rag_index or default_index, must_exist=False)
        self.state_dir = self.path(self.state_dir or home / ".mw-mcp", must_exist=False)

    @property
    def home(self) -> Path:
        return self.roots[0]

    # ---- resolving ----------------------------------------------------------------------
    def path(self, value: str | os.PathLike, *, must_exist: bool = True, what: str = "path") -> Path:
        """Resolve a local path and check it is inside a root. Raises PathNotAllowed."""
        text = str(value).strip()
        if not text:
            raise PathNotAllowed(f"Empty {what}")
        if text.startswith("file://"):
            text = text[len("file://"):]
        if "://" in text:
            raise PathNotAllowed(f"{what} {text!r} is a remote URI; local paths only "
                                 "(the user can start the server with --allow-remote)")
        p = Path(os.path.expanduser(text))
        if not p.is_absolute():
            p = self.home / p
        p = p.resolve()  # follows .. and symlinks, so a link cannot point outside
        if not any(is_inside(p, r) for r in self.roots):
            raise PathNotAllowed(f"{what} {value!s} is outside the workspace roots "
                                 f"({', '.join(str(r) for r in self.roots)})")
        if must_exist and not p.exists():
            raise PathNotAllowed(f"{what} {value!s} does not exist (looked at {p})")
        return p

    def model_folder(self, value: str, what: str = "model") -> Path:
        """A folder by its name under the models folder, or by its path. Either way the
        result is checked: joining an absolute path or ".." to a folder leaves that folder."""
        named = self.models_dir / str(value).strip()
        return self.path(named if named.is_dir() else value, what=what)

    def data_location(self, value: str, what: str = "data") -> str:
        """A dataset location for ``mw train/predict``: a file, a folder, a glob, or (only
        with allow_remote) a URI. Returns the string to pass on."""
        text = str(value).strip()
        if "://" in text and not text.startswith("file://"):
            if not self.allow_remote:
                raise PathNotAllowed(f"{what} {text!r} is a remote URI; the server only reads local "
                                     "files unless started with --allow-remote")
            return text
        if _GLOB.search(text):
            # Check the fixed part before the first wildcard, and refuse '..' after it.
            parts = Path(os.path.expanduser(text)).parts
            fixed = []
            for part in parts:
                if _GLOB.search(part):
                    break
                fixed.append(part)
            rest = parts[len(fixed):]
            if ".." in rest:
                raise PathNotAllowed(f"{what} {text!r}: '..' after a wildcard is not allowed")
            base = self.path(Path(*fixed) if fixed else ".", what=what)
            return str(base.joinpath(*rest))
        return str(self.path(text, what=what))

    def describe(self) -> dict:
        return {"roots": [str(r) for r in self.roots], "allow_remote": self.allow_remote,
                "models_dir": str(self.models_dir), "rag_index": str(self.rag_index),
                "jobs_dir": str(self.state_dir / "jobs")}
