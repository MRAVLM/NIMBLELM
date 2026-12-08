"""Numeric scoring."""

from __future__ import annotations


def score_numeric(pred: str, ref: float, tol: float = 1e-3) -> bool:
    try:
        val = float(pred.strip())
    except ValueError:
        return False
    return abs(val - ref) <= tol
