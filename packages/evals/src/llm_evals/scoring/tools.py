"""Tool-call scoring."""

from __future__ import annotations


def score_tools(pred_calls: list, expected: list) -> float:
    if not expected:
        return 1.0 if not pred_calls else 0.0
    matched = 0
    for e in expected:
        if e in pred_calls:
            matched += 1
    return matched / len(expected)
