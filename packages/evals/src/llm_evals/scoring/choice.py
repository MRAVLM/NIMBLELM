"""Choice scoring."""

from __future__ import annotations


def score_choice(pred: str, choices: list[str]) -> int | None:
    p = pred.strip().lower()
    for i, c in enumerate(choices):
        if c.lower() in p:
            return i
    return None
