"""Optimization primitives for NimbleLM (PyO3 -> numpy -> pure Python)."""

from __future__ import annotations

import math
from typing import Sequence

try:
    import nimblelm_core as _core

    _HAS_CORE = True
except Exception:  # pragma: no cover
    _core = None
    _HAS_CORE = False

try:
    import numpy as np

    _HAS_NUMPY = True
except Exception:  # pragma: no cover
    np = None
    _HAS_NUMPY = False


def has_core() -> bool:
    return _HAS_CORE


def has_rust() -> bool:
    return _HAS_CORE


def has_pyo3() -> bool:
    return _HAS_CORE


def has_numpy() -> bool:
    return _HAS_NUMPY


def softmax(xs: Sequence[float]) -> list[float]:
    if _HAS_CORE:
        return list(_core.softmax(list(xs)))
    if _HAS_NUMPY:
        a = np.asarray(xs, dtype=float)
        a = a - a.max()
        e = np.exp(a)
        s = e / e.sum()
        return s.tolist()
    # pure python
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    if _HAS_CORE:
        return float(_core.dot(list(a), list(b)))
    if _HAS_NUMPY:
        return float(np.dot(a, b))
    return float(sum(x * y for x, y in zip(a, b)))


def norm(v: Sequence[float]) -> float:
    if _HAS_CORE:
        return float(_core.norm(list(v)))
    if _HAS_NUMPY:
        return float(np.linalg.norm(v))
    return math.sqrt(sum(x * x for x in v))


def scale(v: Sequence[float], s: float) -> list[float]:
    if _HAS_CORE:
        return list(_core.scale(list(v), float(s)))
    if _HAS_NUMPY:
        return (np.asarray(v, dtype=float) * s).tolist()
    return [x * s for x in v]


def argmax(xs: Sequence[float]) -> int:
    if _HAS_CORE:
        return int(_core.argmax(list(xs)))
    if _HAS_NUMPY:
        return int(np.argmax(xs))
    best_i, best_v = 0, xs[0]
    for i, v in enumerate(xs):
        if v > best_v:
            best_v, best_i = v, i
    return best_i


def cached_normalize(text: str) -> str:
    # simple cache via dict on function
    cache = cached_normalize._cache  # type: ignore[attr-defined]
    if text in cache:
        return cache[text]
    from .persian import normalize

    out = normalize(text)
    cache[text] = out
    return out

cached_normalize._cache = {}  # type: ignore[attr-defined]


def batch_normalize(texts: list[str]) -> list[str]:
    return [cached_normalize(t) for t in texts]
