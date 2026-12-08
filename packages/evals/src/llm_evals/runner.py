"""Eval runner."""

from __future__ import annotations


def run_suite(predict_fn, items):
    out = []
    for it in items:
        pred = predict_fn(it["prompt"] if isinstance(it, dict) else it.prompt)
        out.append({"pred": pred})
    return out
