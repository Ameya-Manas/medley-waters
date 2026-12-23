"""MCP server: lets AI agents (Claude Desktop, Claude Code, Cursor, VS Code...) use
medley-waters through tools (SPEC section P). Start it with ``mw mcp``.

    from medley_waters.mcp_server import build_server, Workspace

    server = build_server(Workspace(roots=["D:/Learn/Medley-Waters"]))
    server.run()            # stdio, as an MCP client launches it

Needs the ``mcp`` extra: ``pip install "medley-waters[mcp]"``.
"""
from __future__ import annotations

from typing import Optional

from .paths import PathNotAllowed, Workspace


def require_mcp() -> None:
    try:
        import mcp.server.mcpserver  # noqa: F401
    except ImportError as exc:
        raise ImportError('The MCP server needs the "mcp" package (version 2 or later): '
                          'pip install "medley-waters[mcp]"') from exc


def build_server(workspace: Workspace, **kwargs):
    require_mcp()
    from .server import build_server as _build

    return _build(workspace, **kwargs)


def run(workspace: Workspace, *, transport: str = "stdio", host: str = "127.0.0.1",
        port: int = 8765, max_jobs: int = 1, path: Optional[str] = None,
        keep_jobs: bool = False, allow_code: bool = False) -> None:
    """Run until the client disconnects (stdio) or Ctrl+C (HTTP). Running jobs are stopped
    on exit so no training is left orphaned, unless keep_jobs (they then finish on their
    own and write their output, but job_status of a later server shows them as 'lost')."""
    server = build_server(workspace, max_jobs=max_jobs, allow_code=allow_code)
    try:
        if transport == "stdio":
            server.run("stdio")
        else:
            kwargs = {"host": host, "port": port}
            if path:
                kwargs["streamable_http_path"] = path
            server.run("streamable-http", **kwargs)
    finally:
        if not keep_jobs:
            server.jobs.shutdown()


__all__ = ["PathNotAllowed", "Workspace", "build_server", "require_mcp", "run"]
