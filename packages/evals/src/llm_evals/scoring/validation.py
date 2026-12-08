"""Validation helpers."""

from __future__ import annotations


def validate_range(val, lo, hi) -> bool:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return False
    return lo <= v <= hi
