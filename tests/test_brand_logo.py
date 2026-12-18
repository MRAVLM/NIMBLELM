"""The original logo must stay in place. This test fails if it is swapped."""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "ui" / "dist"
BRAND = ROOT / "assets" / "brand"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_original_logo_files_exist() -> None:
    assert (BRAND / "logo-mark.png").is_file()
    assert (UI / "logo-mark.png").is_file()


def test_ui_logo_matches_brand_source() -> None:
    assert _digest(UI / "logo-mark.png") == _digest(BRAND / "logo-mark.png")


def test_index_uses_original_png_logo() -> None:
    html = (UI / "index.html").read_text(encoding="utf-8")
    assert 'src="logo-mark.png"' in html
    assert 'href="logo-mark.png"' in html
    assert 'src="logo-mark.svg"' not in html
    assert 'href="logo-square.svg"' not in html
