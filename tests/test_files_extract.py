from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from llm_agent.files.extract import (
    detect_kind,
    extract_bytes,
    extract_path,
    quarantine_archive,
    safe_resolve,
    scan_secrets,
)


def _docx_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(
            "word/document.xml",
            f"<w:document><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>",
        )
    return buf.getvalue()


def test_detect_kind_uses_bytes_not_extension() -> None:
    assert detect_kind("note.txt", b"%PDF-1.7 body") == "pdf"
    assert detect_kind("fake.pdf", b'{"a": 1}') == "json"
    assert detect_kind("x.bin", _docx_bytes("hi")) == "docx"
    assert detect_kind("photo.txt", b"\x89PNG\r\n\x1a\nrest") == "image"


def test_extract_text_and_json() -> None:
    data = extract_bytes("a.md", b"# Title\n\nBody")
    assert data["kind"] == "markdown"
    assert "Body" in data["text"]

    js = extract_bytes("d.json", b'{"k": "v"}')
    assert js["kind"] == "json"
    assert '"k"' in js["text"]


def test_extract_docx() -> None:
    data = extract_bytes("a.docx", _docx_bytes("Hello from Word"))
    assert data["kind"] == "docx"
    assert "Hello from Word" in data["text"]


def test_secret_blocks_text() -> None:
    data = extract_bytes("env.txt", b"api key sk-abcdefghijklmn")
    assert data["security"]["blocked"] is True
    assert data["text"] == ""
    assert scan_secrets("nothing here")["blocked"] is False


def test_safe_resolve_blocks_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes the workspace"):
        safe_resolve(tmp_path, "../outside.txt")


def test_extract_path_roundtrip(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    data = extract_path(tmp_path, "note.txt")
    assert data["kind"] == "text"
    assert data["text"] == "hello"


def test_zip_slip_is_blocked(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("../../escape.txt", "bad")
        archive.writestr("safe.txt", "good")
    archive_path = tmp_path / "a.zip"
    archive_path.write_bytes(buf.getvalue())

    result = quarantine_archive(tmp_path, "a.zip", tmp_path / ".nimblelm" / "quarantine" / "x")
    statuses = {entry["name"]: entry.get("status") for entry in result["entries"]}
    assert statuses["../../escape.txt"] == "blocked"
    assert (tmp_path / "escape.txt").exists() is False
    assert any(path.endswith("safe.txt") for path in result["extracted"])
