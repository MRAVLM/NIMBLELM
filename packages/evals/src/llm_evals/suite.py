"""Suite loading."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_suite(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return data.get("items", []) if isinstance(data, dict) else []
