"""Per-answer traces: every step of an answer, with its inputs, outputs and timing (SPEC Q-18).

A trace is a tree of *spans*. ``Rag.ask`` opens one trace per question; inside it each
step opens a span: rewriting a follow-up, the cache lookup, every search (and inside it
the BM25 list, the dense list, the fusion and the reranker's scores), every LLM call (the
prompt, the reply, tokens and seconds), the agent's decisions, passage grading and the
citation checks. Spans nest through ``contextvars``, so code deep inside the retriever
adds to the current trace without it being passed around; with no trace open the calls
do nothing.

Traces are written to ``<index>/traces/<id>.json`` (the newest ``tracing.keep`` are kept)
and shown by ``mw rag trace``. With ``tracing.export`` set to ``otel`` they are also sent
to any OpenTelemetry collector (``OTEL_EXPORTER_OTLP_ENDPOINT``), or with ``langfuse`` to
Langfuse's OpenTelemetry endpoint (``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY``,
``LANGFUSE_HOST``). Span attributes follow the OpenTelemetry GenAI conventions
(``gen_ai.request.model``, ``gen_ai.usage.input_tokens`` ...) plus Langfuse's
``langfuse.observation.*`` names, so LLM calls show up as generations there.
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import secrets
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

log = logging.getLogger("medley_waters")

_TRACE: contextvars.ContextVar[Optional["Trace"]] = contextvars.ContextVar("mw_rag_trace", default=None)
_SPAN: contextvars.ContextVar[Optional["Span"]] = contextvars.ContextVar("mw_rag_span", default=None)
_OFF: contextvars.ContextVar[bool] = contextvars.ContextVar("mw_rag_trace_off", default=False)

# kinds, named as Langfuse observation types so an export maps one to one
KINDS = ("span", "generation", "retriever", "agent", "evaluator", "event", "chain", "guardrail")


class Span:
    __slots__ = ("name", "kind", "start", "end", "attrs", "children", "_max")

    def __init__(self, name: str, kind: str = "span", max_chars: int = 4000, **attrs) -> None:
        self.name = name
        self.kind = kind if kind in KINDS else "span"
        self.start = time.time()
        self.end: Optional[float] = None
        self._max = max_chars
        self.attrs: dict[str, Any] = {}
        self.children: list[Span] = []
        self.set(**attrs)

    def set(self, **attrs) -> "Span":
        for k, v in attrs.items():
            self.attrs[k] = _clip(v, self._max)
        return self

    @property
    def seconds(self) -> float:
        return round((self.end or time.time()) - self.start, 4)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "start": round(self.start, 4),
                "seconds": self.seconds, "attrs": self.attrs,
                "children": [c.to_dict() for c in self.children]}


class _NoSpan:
    """Returned when no trace is open: accepts the same calls and does nothing."""

    def set(self, **attrs) -> "_NoSpan":
        return self


NO_SPAN = _NoSpan()


def _clip(value: Any, max_chars: int) -> Any:
    if isinstance(value, str):
        return value if len(value) <= max_chars else value[:max_chars] + f"... [{len(value) - max_chars} more chars]"
    if isinstance(value, dict):
        return {str(k): _clip(v, max_chars) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clip(v, max_chars) for v in value]
    if isinstance(value, float):
        return round(value, 4)
    if value is None or isinstance(value, (int, bool)):
        return value
    try:  # numpy scalars and the like
        return round(float(value), 4)
    except (TypeError, ValueError):
        return str(value)


class Trace:
    def __init__(self, name: str, max_chars: int = 4000, **attrs) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")  # no ':' so the file name works on Windows
        self.id = f"{stamp}-{secrets.token_hex(3)}"
        self.max_chars = max_chars
        self.root = Span(name, "chain", max_chars, **attrs)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "format": 1, **self.root.to_dict()}


def current() -> Optional[Trace]:
    return _TRACE.get()


@contextmanager
def start_trace(name: str, enabled: bool = True, max_chars: int = 4000, **attrs) -> Iterator[Optional[Trace]]:
    """Open a trace for the duration of the block (no-op when disabled or one is open)."""
    if not enabled or _OFF.get() or _TRACE.get() is not None:
        yield None
        return
    tr = Trace(name, max_chars, **attrs)
    t_tok = _TRACE.set(tr)
    s_tok = _SPAN.set(tr.root)
    try:
        yield tr
    finally:
        tr.root.end = time.time()
        _SPAN.reset(s_tok)
        _TRACE.reset(t_tok)


@contextmanager
def suspended() -> Iterator[None]:
    """Run a block without tracing (evaluation runs many questions)."""
    t_tok = _TRACE.set(None)
    s_tok = _SPAN.set(None)
    o_tok = _OFF.set(True)
    try:
        yield
    finally:
        _OFF.reset(o_tok)
        _SPAN.reset(s_tok)
        _TRACE.reset(t_tok)


@contextmanager
def span(name: str, kind: str = "span", **attrs) -> Iterator[Span | _NoSpan]:
    tr = _TRACE.get()
    parent = _SPAN.get()
    if tr is None or parent is None:
        yield NO_SPAN
        return
    sp = Span(name, kind, tr.max_chars, **attrs)
    parent.children.append(sp)
    tok = _SPAN.set(sp)
    try:
        yield sp
    except BaseException as exc:
        sp.set(error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        sp.end = time.time()
        _SPAN.reset(tok)


def event(name: str, **attrs) -> None:
    """A step with no duration, e.g. a decision."""
    tr = _TRACE.get()
    parent = _SPAN.get()
    if tr is None or parent is None:
        return
    sp = Span(name, "event", tr.max_chars, **attrs)
    sp.end = sp.start
    parent.children.append(sp)


# ---- storage -------------------------------------------------------------------------------
def traces_dir(index_folder: str | os.PathLike) -> Path:
    return Path(index_folder) / "traces"


def save(tr: Trace, index_folder: str | os.PathLike, keep: int = 200) -> Path:
    from .storage import atomic_write_json

    folder = traces_dir(index_folder)
    path = folder / f"{tr.id}.json"
    atomic_write_json(path, tr.to_dict())
    files = sorted(folder.glob("*.json"))
    for old in files[:max(0, len(files) - max(1, keep))]:
        try:
            old.unlink()
        except OSError:  # Windows: another process may hold it; try again next time
            pass
    return path


def list_traces(index_folder: str | os.PathLike) -> list[Path]:
    folder = traces_dir(index_folder)
    return sorted(folder.glob("*.json")) if folder.exists() else []


def load(index_folder: str | os.PathLike, trace_id: Optional[str] = None) -> dict[str, Any]:
    """A saved trace by id (or a unique prefix / suffix of it); the newest when None."""
    files = list_traces(index_folder)
    if not files:
        raise FileNotFoundError(f"No traces in {traces_dir(index_folder)} yet: ask a question first")
    if trace_id in (None, "", "last", "latest"):
        path = files[-1]
    else:
        p = Path(trace_id)
        if p.suffix == ".json" and p.exists():
            path = p
        else:
            found = [f for f in files if f.stem == trace_id] or \
                [f for f in files if f.stem.startswith(trace_id) or f.stem.endswith(trace_id)]
            if len(found) != 1:
                raise FileNotFoundError(f"No single trace matches {trace_id!r} "
                                        f"({len(found)} found; list them with mw rag trace --list)")
            path = found[0]
    return json.loads(path.read_text(encoding="utf-8"))


# ---- rendering (ASCII only, so Windows consoles show it) ------------------------------------
_SKIP_ATTRS = {"system", "messages", "reply", "prompt", "passages", "lists", "candidates",
               "verdicts", "claims", "context"}


def _short(v: Any, n: int = 90) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=True, default=str)
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


def render(trace: dict[str, Any], full: bool = False) -> str:
    """A tree of the steps. ``full`` also prints prompts, replies and score lists."""
    lines = [f"Trace {trace['id']}  {trace['seconds']:.2f}s  {_short(trace['attrs'].get('question', ''), 80)}"]
    summary = {k: v for k, v in trace["attrs"].items() if k != "question"}
    if summary:
        lines.append("  " + "  ".join(f"{k}={_short(v, 40)}" for k, v in summary.items()))

    def walk(node: dict, prefix: str, last: bool) -> None:
        branch = "`- " if last else "|- "
        attrs = node.get("attrs", {})
        brief = "  ".join(f"{k}={_short(v, 60)}" for k, v in attrs.items() if k not in _SKIP_ATTRS)
        dur = "" if node["kind"] == "event" else f" {node['seconds'] * 1000:.0f}ms"
        lines.append(f"{prefix}{branch}{node['name']} [{node['kind']}]{dur}  {brief}".rstrip())
        child_prefix = prefix + ("   " if last else "|  ")
        if full:
            for k in sorted(set(attrs) & _SKIP_ATTRS):
                v = attrs[k]
                text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=True, indent=1, default=str)
                body = text.splitlines() or [""]
                lines.append(f"{child_prefix}  {k}:")
                lines.extend(f"{child_prefix}    {ln}" for ln in body)
        else:
            for k in ("candidates", "lists"):  # a short view of scores
                if k in attrs and isinstance(attrs[k], dict):
                    for name, top in attrs[k].items():
                        top = top[:3] if isinstance(top, list) else top
                        lines.append(f"{child_prefix}  {name}: {_short(top, 110)}")
                elif k in attrs and isinstance(attrs[k], list):
                    lines.append(f"{child_prefix}  {k}: {_short(attrs[k][:3], 110)}")
        kids = node.get("children", [])
        for i, c in enumerate(kids):
            walk(c, child_prefix, i == len(kids) - 1)

    kids = trace.get("children", [])
    for i, c in enumerate(kids):
        walk(c, "", i == len(kids) - 1)
    return "\n".join(lines)


def summarize(trace: dict[str, Any]) -> dict[str, Any]:
    """Totals over a trace: LLM calls, tokens, seconds per step kind."""
    out = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "llm_seconds": 0.0,
           "searches": 0, "search_seconds": 0.0}

    def walk(n):
        if n["kind"] == "generation":
            out["llm_calls"] += 1
            out["input_tokens"] += int(n["attrs"].get("input_tokens") or 0)
            out["output_tokens"] += int(n["attrs"].get("output_tokens") or 0)
            out["llm_seconds"] += n["seconds"]
        elif n["kind"] == "retriever" and n["name"] == "search":
            out["searches"] += 1
            out["search_seconds"] += n["seconds"]
        for c in n.get("children", []):
            walk(c)

    walk(trace)
    out["llm_seconds"] = round(out["llm_seconds"], 3)
    out["search_seconds"] = round(out["search_seconds"], 3)
    return out


# ---- OpenTelemetry / Langfuse export --------------------------------------------------------
_OTEL: dict[str, Any] = {}


def set_otel_exporter(exporter) -> None:
    """Use this span exporter (tests use an in-memory one) instead of OTLP over HTTP."""
    _OTEL.clear()
    _OTEL["exporter"] = exporter


def _langfuse_settings() -> tuple[str, dict[str, str]]:
    import base64

    pk, sk = os.environ.get("LANGFUSE_PUBLIC_KEY"), os.environ.get("LANGFUSE_SECRET_KEY")
    if not (pk and sk):
        raise RuntimeError("tracing.export=langfuse needs LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY "
                           "(and LANGFUSE_HOST unless you use https://cloud.langfuse.com)")
    host = (os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL")
            or "https://cloud.langfuse.com").rstrip("/")
    auth = base64.b64encode(f"{pk}:{sk}".encode()).decode()
    return f"{host}/api/public/otel/v1/traces", {"Authorization": f"Basic {auth}",
                                                  "x-langfuse-ingestion-version": "4"}


def _provider(target: str):
    key = f"provider:{target}"
    if key in _OTEL:
        return _OTEL[key]
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    except ImportError as exc:
        raise ImportError('Exporting traces needs the "tracing" extra: pip install '
                          '"medley-waters[tracing]"') from exc
    exporter = _OTEL.get("exporter")
    if exporter is None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        if target == "langfuse":
            endpoint, headers = _langfuse_settings()
            exporter = OTLPSpanExporter(endpoint=endpoint, headers=headers)
        else:  # endpoint and headers from OTEL_EXPORTER_OTLP_* environment variables
            exporter = OTLPSpanExporter()
    provider = TracerProvider(resource=Resource.create({"service.name": "medley-waters-rag"}))
    # Simple (synchronous) processor: a CLI process exits right after answering.
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    _OTEL[key] = provider
    return provider


def _otel_attrs(node: dict, session: Optional[str]) -> dict[str, Any]:
    a = node.get("attrs", {})
    out: dict[str, Any] = {"langfuse.observation.type": node["kind"] if node["kind"] != "event" else "event",
                           "mw.kind": node["kind"]}
    for k, v in a.items():
        if v is None:
            continue
        out[f"mw.{k}"] = v if isinstance(v, (str, bool, int, float)) else json.dumps(v, default=str)
    if node["kind"] == "generation":
        if a.get("model"):
            out["gen_ai.request.model"] = a["model"]
            out["langfuse.observation.model.name"] = a["model"]
        if a.get("provider"):
            out["gen_ai.system"] = a["provider"]
        out["gen_ai.usage.input_tokens"] = int(a.get("input_tokens") or 0)
        out["gen_ai.usage.output_tokens"] = int(a.get("output_tokens") or 0)
    inp = a.get("input", a.get("query", a.get("messages")))
    outp = a.get("output", a.get("reply"))
    if inp is not None:
        out["langfuse.observation.input"] = inp if isinstance(inp, str) else json.dumps(inp, default=str)
    if outp is not None:
        out["langfuse.observation.output"] = outp if isinstance(outp, str) else json.dumps(outp, default=str)
    if session:
        out["session.id"] = session
        out["langfuse.session.id"] = session
    return out


def export(trace: dict[str, Any], target: str) -> int:
    """Send a saved trace to OpenTelemetry (``otel``) or Langfuse. Returns spans sent."""
    if target in (None, "none"):
        return 0
    from opentelemetry import trace as ot

    provider = _provider(target)
    tracer = provider.get_tracer("medley_waters.rag")
    session = trace.get("attrs", {}).get("session")
    sent = 0

    def emit(node: dict, parent_ctx) -> None:
        nonlocal sent
        start = int(node["start"] * 1e9)
        end = int((node["start"] + node["seconds"]) * 1e9)
        sp = tracer.start_span(node["name"], context=parent_ctx, start_time=start,
                               attributes=_otel_attrs(node, session))
        ctx = ot.set_span_in_context(sp)
        for c in node.get("children", []):
            emit(c, ctx)
        sp.end(end_time=end)
        sent += 1

    emit(trace, None)
    provider.force_flush()
    return sent
