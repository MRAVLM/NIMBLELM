"""Persian text normalization and RTL helpers."""

from __future__ import annotations

import re
import unicodedata

_SPACE_RE = re.compile(r"\s+")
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

_ZWNJ = "\u200c"


def normalize(text: str) -> str:
    if not text:
        return text
    out = text.translate(_ARABIC_TO_PERSIAN)
    out = unicodedata.normalize("NFC", out)
    # collapse multiple spaces
    out = _SPACE_RE.sub(" ", out).strip()
    return out


def has_persian(text: str) -> bool:
    return any("\u0600" <= c <= "\u06ff" for c in text)


def char_stats(text: str) -> dict:
    persian_chars = 0
    latin_chars = 0
    has_rtl = False
    for c in text:
        if "\u0600" <= c <= "\u06ff":
            persian_chars += 1
            has_rtl = True
        elif "a" <= c.lower() <= "z":
            latin_chars += 1
    return {
        "chars": len(text),
        "words": len(text.split()),
        "persian_chars": persian_chars,
        "latin_chars": latin_chars,
        "has_rtl": has_rtl,
    }


def rtl_wrap(text: str) -> str:
    # Wrap with RLE/PDF markers for RTL rendering.
    return "\u202b" + text + "\u202c"
