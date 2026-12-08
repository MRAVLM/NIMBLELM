"""Reply extraction helpers."""

from __future__ import annotations


def extract_text(resp: dict) -> str:
    try:
        return resp["choices"][0]["message"]["content"]
    except Exception:
        return ""
