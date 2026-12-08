"""Persian text normalization and RTL helpers."""

from __future__ import annotations

import re
import unicodedata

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
    out = re.sub(r"\s+", " ", out).strip()
    return out


def char_stats(text: str) -> dict:
    return {
        "chars": len(text),
        "words": len(text.split()),
        "has_rtl": any("\u0600" <= c <= "\u06ff" for c in text),
    }


def rtl_wrap(text: str) -> str:
    # Wrap with RLE/PDF markers for RTL rendering.
    return "\u202b" + text + "\u202c"
