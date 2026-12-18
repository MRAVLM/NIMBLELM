"""File ingestion: detect by content, extract text, and quarantine archives.

The file extension is never trusted. Every path must stay inside the workspace.
Only the standard library is required. PDF and XLSX readers are optional.
"""

from __future__ import annotations

import io
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Any

MAX_BYTES = 8 * 1024 * 1024
MAX_TEXT = 200_000
MAX_ENTRIES = 200
MAX_ENTRY_BYTES = 2 * 1024 * 1024

_TEXT_EXT = {
    ".txt": "text",
    ".md": "markdown",
    ".json": "json",
    ".jsonl": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".csv": "csv",
    ".tsv": "csv",
    ".xml": "xml",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".js": "code",
    ".jsx": "code",
    ".ts": "code",
    ".tsx": "code",
    ".py": "code",
    ".rs": "code",
    ".go": "code",
    ".java": "code",
    ".c": "code",
    ".h": "code",
    ".cpp": "code",
    ".cs": "code",
    ".sh": "code",
    ".ps1": "code",
    ".sql": "code",
    ".toml": "config",
    ".ini": "config",
    ".cfg": "config",
    ".env": "config",
    ".log": "text",
}

_SECRET = re.compile(
    r"(sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{10,}|hf_[A-Za-z0-9]{10,}"
    r"|AKIA[0-9A-Z]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}"
    r"|\b\d{8,10}:AA[A-Za-z0-9_-]{20,}\b)",
    re.I,
)
_TAG = re.compile(r"<[^>]+>")
_SCRIPT_STYLE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.I | re.S)
_XML_TEXT = re.compile(r"<[^>]+>")


def _decode(data: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "cp1256", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def looks_textual(data: bytes) -> bool:
    head = data[:4096]
    if b"\x00" in head:
        return False
    try:
        head.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def detect_kind(name: str, data: bytes) -> str:
    """Return a kind from file bytes first, then from the name as a weak hint."""
    head = data[:512]
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = archive.namelist()
        except zipfile.BadZipFile:
            return "zip"
        if any(n.startswith("word/") for n in names):
            return "docx"
        if any(n.startswith("xl/") for n in names):
            return "xlsx"
        if any(n.startswith("ppt/") for n in names):
            return "pptx"
        return "zip"
    if head.startswith(b"\x1f\x8b"):
        return "archive"
    if head[257:262] == b"ustar":
        return "archive"
    if head.startswith(b"\x89PNG") or head.startswith(b"\xff\xd8\xff") or head.startswith(b"GIF8"):
        return "image"
    if head.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image"
    if head.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "audio"
    if head.startswith(b"OggS") or head.startswith(b"ID3") or head.startswith(b"fLaC"):
        return "audio"
    if data[4:8] == b"ftyp":
        return "video"
    suffix = Path(name).suffix.lower()
    if looks_textual(data):
        if data.lstrip()[:1] in (b"{", b"["):
            return "json"
        if suffix in {".pdf", ".png", ".jpg", ".zip", ".docx", ".xlsx"}:
            return "text"  # the extension lies; the bytes are plain text
        return _TEXT_EXT.get(suffix, "text")
    return "binary"


def scan_secrets(text: str) -> dict[str, Any]:
    found = bool(_SECRET.search(text or ""))
    return {"suspicious": found, "blocked": found}


def _pdf_text(data: bytes) -> tuple[str, list[str]]:
    notes: list[str] = []
    try:
        import fitz  # type: ignore[import-not-found]

        with fitz.open(stream=data, filetype="pdf") as doc:
            pages = [page.get_text() for page in doc]
        return "\n\n".join(pages), notes
    except Exception as exc:  # pragma: no cover - depends on install
        notes.append(f"fitz unavailable: {type(exc).__name__}")
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages), notes
    except Exception as exc:  # pragma: no cover - depends on install
        notes.append(f"pypdf unavailable: {type(exc).__name__}")
    return "", [*notes, "PDF text needs PyMuPDF or pypdf"]


def _ooxml_text(data: bytes, prefix: str) -> str:
    chunks: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            if not info.filename.startswith(prefix) or not info.filename.endswith(".xml"):
                continue
            xml = archive.read(info).decode("utf-8", errors="replace")
            xml = re.sub(r"</w:p>|</a:p>|</row>", "\n", xml)
            text = _XML_TEXT.sub(" ", xml)
            chunks.append(text)
    return "\n".join(_decode(chunk.encode()) for chunk in chunks)


def _xlsx_text(data: bytes) -> tuple[str, list[str]]:
    try:
        import openpyxl  # type: ignore[import-not-found]
    except ImportError:
        return _ooxml_text(data, "xl/"), ["openpyxl unavailable; used raw XML"]
    rows: list[str] = []
    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        for sheet in book.worksheets:
            rows.append(f"# {sheet.title}")
            for row in sheet.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None]
                if cells:
                    rows.append(" | ".join(cells))
    finally:
        book.close()
    return "\n".join(rows), []


def _html_text(data: bytes) -> str:
    raw = _decode(data)
    raw = _SCRIPT_STYLE.sub(" ", raw)
    return _TAG.sub(" ", raw)


def extract_bytes(name: str, data: bytes) -> dict[str, Any]:
    """Extract readable text and safety notes from one file's bytes."""
    kind = detect_kind(name, data)
    notes: list[str] = []
    if len(data) > MAX_BYTES:
        data = data[:MAX_BYTES]
        notes.append("size limit reached; tail was cut")

    text = ""
    if kind == "pdf":
        text, pdf_notes = _pdf_text(data)
        notes.extend(pdf_notes)
    elif kind == "docx":
        text = _ooxml_text(data, "word/")
    elif kind == "pptx":
        text = _ooxml_text(data, "ppt/slides/")
    elif kind == "xlsx":
        text, xlsx_notes = _xlsx_text(data)
        notes.extend(xlsx_notes)
    elif kind == "html":
        text = _html_text(data)
    elif kind in {"text", "markdown", "json", "yaml", "csv", "xml", "code", "config"}:
        text = _decode(data)
    elif kind == "image":
        notes.append("image file; use a vision model or OCR to read it")
    elif kind == "audio":
        notes.append("audio file; send it to /v1/audio/transcribe for text")
    elif kind == "video":
        notes.append("video file; extract audio before transcription")
    elif kind in {"zip", "archive"}:
        notes.append("archive; call quarantine_archive to inspect entries safely")
    elif kind == "binary":
        notes.append("binary file; no parser for this type")

    text = text.replace("\x00", " ").strip()
    truncated = len(text) > MAX_TEXT
    if truncated:
        text = text[:MAX_TEXT]
    security = scan_secrets(text or _decode(data[:4096]))
    if security["suspicious"]:
        notes.append("possible secret found; file text is not sent to the model")
    return {
        "name": Path(name).name,
        "kind": kind,
        "size": len(data),
        "text": "" if security["suspicious"] else text,
        "truncated": truncated,
        "notes": notes,
        "security": security,
    }


def safe_resolve(root: Path, relative: str) -> Path:
    """Resolve a path and refuse anything outside the workspace root."""
    base = root.resolve()
    target = (
        (base / relative).resolve()
        if not Path(relative).is_absolute()
        else Path(relative).resolve()
    )
    if target != base and base not in target.parents:
        raise ValueError("path escapes the workspace")
    return target


def extract_path(root: Path, relative: str) -> dict[str, Any]:
    target = safe_resolve(root, relative)
    if not target.is_file():
        raise ValueError("file not found")
    with target.open("rb") as fh:
        data = fh.read(MAX_BYTES + 1)
    return extract_bytes(target.name, data)


def quarantine_archive(root: Path, relative: str, origin: Path) -> dict[str, Any]:
    """List archive entries and copy them into a quarantine folder safely."""
    target = safe_resolve(root, relative)
    origin.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    extracted: list[str] = []
    data = target.read_bytes()

    if target.suffix.lower() in {".tar", ".gz", ".tgz"} or data[257:262] == b"ustar":
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            members = archive.getmembers()
            for member in members[:MAX_ENTRIES]:
                entries.append({"name": member.name, "size": member.size, "file": member.isfile()})
                if not member.isfile() or member.size > MAX_ENTRY_BYTES:
                    continue
                if member.name.startswith("/") or ".." in Path(member.name).parts:
                    entries[-1]["status"] = "blocked"
                    continue
                dest = (origin / member.name).resolve()
                if origin.resolve() not in dest.parents:
                    entries[-1]["status"] = "blocked"
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                dest.write_bytes(handle.read())
                extracted.append(str(dest))
    else:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for info in archive.infolist()[:MAX_ENTRIES]:
                entries.append(
                    {"name": info.filename, "size": info.file_size, "file": not info.is_dir()}
                )
                if info.is_dir() or info.file_size > MAX_ENTRY_BYTES:
                    continue
                if info.filename.startswith("/") or ".." in Path(info.filename).parts:
                    entries[-1]["status"] = "blocked"
                    continue
                dest = (origin / info.filename).resolve()
                if origin.resolve() not in dest.parents:
                    entries[-1]["status"] = "blocked"
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(info))
                extracted.append(str(dest))

    return {
        "name": target.name,
        "entries": entries,
        "extracted": extracted,
        "quarantine": str(origin),
    }
