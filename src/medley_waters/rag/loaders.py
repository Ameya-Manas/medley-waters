"""Finding and parsing documents (SPEC Q-4).

A document becomes a list of *sections*: pieces of text with metadata (the page of a
PDF, the row of a CSV). Chunks never cross a section, so a citation can point at the
page or row it came from.

Formats: PDF (pypdf), DOCX (python-docx), HTML, Markdown, plain text, CSV/TSV, JSON and
JSON Lines. PDF and DOCX need the ``rag`` extra; the others use the standard library and
pandas. Unknown extensions are skipped, never guessed at.
"""
from __future__ import annotations

import fnmatch
import glob
import json
import logging
import os
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Optional

log = logging.getLogger("medley_waters")


@dataclass
class Section:
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    doc_id: str          # absolute path, "/" separators on every OS
    path: str
    sections: list[Section]
    title: str = ""


def doc_key(path: Path) -> str:
    return Path(path).resolve().as_posix()


# ---- discovery -----------------------------------------------------------------
def _excluded(path: Path, exclude: Iterable[str]) -> bool:
    parts = path.parts
    for pattern in exclude:
        if any(fnmatch.fnmatch(p, pattern) for p in parts):
            return True
    return False


def discover(paths: Iterable[str], extensions: Iterable[str], exclude: Iterable[str] = (),
             recursive: bool = True) -> list[Path]:
    """Files under ``paths`` (files, folders or globs) with a known extension, sorted."""
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    found: dict[str, Path] = {}
    for raw in paths:
        raw = os.path.expanduser(str(raw))
        candidates: list[Path]
        if any(ch in raw for ch in "*?["):
            candidates = [Path(p) for p in glob.glob(raw, recursive=True)]
        else:
            candidates = [Path(raw)]
            if not candidates[0].exists():
                raise FileNotFoundError(f"No such file or folder: {raw}")
        for cand in candidates:
            if cand.is_dir():
                walker = cand.rglob("*") if recursive else cand.glob("*")
                for f in walker:
                    rel = f.relative_to(cand)
                    if f.is_file() and f.suffix.lower() in exts and not _excluded(rel, exclude):
                        found[doc_key(f)] = f
            elif cand.is_file():
                if cand.suffix.lower() in exts:
                    found[doc_key(cand)] = cand
                else:
                    log.warning("Skipping %s: unsupported file type", cand)
    return [found[k] for k in sorted(found)]


# ---- parsers ------------------------------------------------------------------------
class _HTMLText(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section",
             "article", "header", "footer", "pre", "blockquote", "table", "ul", "ol", "dd", "dt"}
    SKIP = {"script", "style", "noscript", "template", "svg", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self._skip += 1
        if tag in self.BLOCK:
            self.parts.append("\n\n" if tag in ("p", "div", "section", "article", "table") else "\n")
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append("#" * int(tag[1]) + " ")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if not self._skip:
            self.parts.append(data)


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig",):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def _parse_html(path: Path) -> tuple[list[Section], str]:
    p = _HTMLText()
    p.feed(_read_text(path))
    return [Section(_clean("".join(p.parts)))], _clean(p.title)


def _parse_pdf(path: Path) -> list[Section]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # SPEC I-4
        raise ImportError('Reading PDF files needs the "rag" extra: pip install "medley-waters[rag]"') from exc
    reader = PdfReader(str(path))
    out = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # a broken page must not lose the rest of the file
            log.warning("%s page %d: %s", path, i, exc)
            text = ""
        text = _clean(text)
        if text:
            out.append(Section(text, {"page": i}))
    return out


def _parse_docx(path: Path) -> list[Section]:
    try:
        import docx
    except ImportError as exc:
        raise ImportError('Reading DOCX files needs the "rag" extra: pip install "medley-waters[rag]"') from exc
    d = docx.Document(str(path))
    parts = []
    for para in d.paragraphs:
        style = (para.style.name or "").lower() if para.style is not None else ""
        text = para.text.strip()
        if not text:
            parts.append("")
            continue
        if style.startswith("heading"):
            level = re.sub(r"\D", "", style) or "1"
            text = "#" * min(int(level), 6) + " " + text
        parts.append(text)
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
        parts.append("")
    return [Section(_clean("\n".join(parts)))]


def _render_record(rec: dict[str, Any]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in rec.items() if v is not None and str(v).strip() != ""
                     and str(v) != "nan")


def _parse_table(path: Path, rows_per_doc: int) -> list[Section]:
    import pandas as pd

    sep = "\t" if path.suffix.lower() == ".tsv" else None
    df = pd.read_csv(path, sep=sep, engine="python", dtype=str, keep_default_na=False)
    out = []
    rows_per_doc = max(1, int(rows_per_doc))
    records = df.to_dict(orient="records")
    for start in range(0, len(records), rows_per_doc):
        group = records[start:start + rows_per_doc]
        text = "\n\n".join(_render_record(r) for r in group)
        if text.strip():
            meta = {"row": start + 1} if rows_per_doc == 1 else {"rows": f"{start + 1}-{start + len(group)}"}
            out.append(Section(text, meta))
    return out


def _parse_json(path: Path) -> list[Section]:
    text = _read_text(path)
    if path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        items = data if isinstance(data, list) else [data]
    out = []
    for i, item in enumerate(items, start=1):
        body = _render_record(item) if isinstance(item, dict) else str(item)
        if body.strip():
            out.append(Section(body, {"item": i}))
    return out


def parse_file(path: Path, csv_rows_per_doc: int = 1) -> Document:
    path = Path(path)
    ext = path.suffix.lower()
    title = ""
    if ext == ".pdf":
        sections = _parse_pdf(path)
    elif ext == ".docx":
        sections = _parse_docx(path)
    elif ext in (".html", ".htm"):
        sections, title = _parse_html(path)
    elif ext in (".csv", ".tsv"):
        sections = _parse_table(path, csv_rows_per_doc)
    elif ext in (".json", ".jsonl"):
        sections = _parse_json(path)
    else:  # .md, .markdown, .txt, .rst and other plain text
        sections = [Section(_clean(_read_text(path)))]
    sections = [s for s in sections if s.text.strip()]
    if not title:
        for s in sections[:1]:
            m = re.match(r"#+\s*(.+)", s.text)
            title = m.group(1).strip() if m else ""
    return Document(doc_id=doc_key(path), path=str(path), sections=sections, title=title or path.name)


def parse_many(paths: list[str], csv_rows_per_doc: int = 1) -> list[tuple[str, Optional[Document], Optional[str]]]:
    """Parse files; a file that fails is reported, not fatal: (path, document, error)."""
    out = []
    for p in paths:
        try:
            out.append((p, parse_file(Path(p), csv_rows_per_doc), None))
        except ImportError:
            raise
        except Exception as exc:
            out.append((p, None, f"{type(exc).__name__}: {exc}"))
    return out
