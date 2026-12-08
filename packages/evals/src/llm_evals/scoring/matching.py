"""Matching scoring."""

from __future__ import annotations


def score_match(pred: str, ref: str) -> bool:
    return pred.strip().lower() == ref.strip().lower()
