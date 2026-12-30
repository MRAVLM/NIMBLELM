"""Persian text normalization and RTL helpers (Rust core -> pure Python)."""

from __future__ import annotations

import re
import unicodedata

try:
    import nimblelm_core as _core
except Exception:  # pragma: no cover
    _core = None

_PERSIAN_RE = re.compile(r"[\u0600-\u06ff]")
_ARABIC_TO_PERSIAN = str.maketrans(
    {
        "ك": "ک",
        "ي": "ی",
        "٤": "۴",
        "٥": "۵",
        "٦": "۶",
        "٠": "۰",
        "١": "۱",
        "٢": "۲",
        "٣": "۳",
        "٧": "۷",
        "٨": "۸",
        "٩": "۹",
    }
)


def normalize(text: str) -> str:
    if _core is not None:
        return str(_core.persian_normalize(text))
    if not text:
        return text
    # Translate Arabic forms/digits, apply NFC, then collapse whitespace.
    out = unicodedata.normalize("NFC", text.translate(_ARABIC_TO_PERSIAN))
    return " ".join(out.split())


def has_persian(text: str) -> bool:
    if _core is not None:
        return bool(_core.persian_has_persian(text))
    return bool(_PERSIAN_RE.search(text))


def char_stats(text: str) -> dict:
    if _core is not None:
        chars, words, persian_chars, latin_chars, rtl = _core.persian_char_stats(text)
        return {
            "chars": chars,
            "words": words,
            "persian_chars": persian_chars,
            "latin_chars": latin_chars,
            "has_rtl": rtl,
        }
    chars = 0
    persian_chars = 0
    latin_chars = 0
    for c in text:
        chars += 1
        if "\u0600" <= c <= "\u06ff":
            persian_chars += 1
        elif c.isascii() and c.isalpha():
            latin_chars += 1
    return {
        "chars": chars,
        "words": len(text.split()),
        "persian_chars": persian_chars,
        "latin_chars": latin_chars,
        "has_rtl": persian_chars > 0,
    }


