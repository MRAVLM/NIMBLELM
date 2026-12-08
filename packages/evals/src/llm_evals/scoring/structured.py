"""Structured output scoring."""

from __future__ import annotations

import json


def score_structured(pred: str, schema: dict) -> bool:
    try:
        obj = json.loads(pred)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    for k in schema.get("required", []):
        if k not in obj:
            return False
    return True
