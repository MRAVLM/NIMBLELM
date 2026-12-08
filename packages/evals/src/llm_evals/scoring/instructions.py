"""Instruction-following scoring."""

from __future__ import annotations


def score_instruction(pred: str, required: list[str]) -> bool:
    low = pred.lower()
    return all(r.lower() in low for r in required)
