"""Reporting helpers."""

from __future__ import annotations


def summarize(results: list[dict]) -> dict:
    n = len(results)
    ok = sum(1 for r in results if r.get("ok"))
    return {"n": n, "correct": ok, "accuracy": (ok / n) if n else 0.0}
