"""Lightweight benchmarking helpers for NimbleLM (CPU/GPU).

Measures TTFT, tokens/sec and peak memory for a callable generation function.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass


@dataclass(slots=True)
class BenchResult:
    ttft_ms: float
    tokens: int
    total_ms: float
    tokens_per_sec: float
    peak_ram_mb: float
    peak_vram_mb: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _peak_ram_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024**2)
    except Exception:
        return 0.0


def _peak_vram_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024**2)
    except Exception:
        return None
    return None


@contextmanager
def measure():
    """Context manager capturing timing + peak memory around a block."""
    start = time.perf_counter()
    holder = {"start": start}
    try:
        yield holder
    finally:
        holder["elapsed_ms"] = (time.perf_counter() - start) * 1000.0
        holder["peak_ram_mb"] = _peak_ram_mb()
        holder["peak_vram_mb"] = _peak_vram_mb()


def run_generation_bench(gen_fn, prompt: str, max_tokens: int = 32) -> BenchResult:
    """gen_fn must return (first_token_time, list_of_tokens, total_time)."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    first_token_time = None
    tokens = []
    # gen_fn yields tokens
    for tok in gen_fn(prompt, max_tokens):
        if first_token_time is None:
            first_token_time = time.perf_counter()
        tokens.append(tok)
    total = time.perf_counter() - t0
    ttft = ((first_token_time or t0) - t0) * 1000.0
    tps = len(tokens) / total if total > 0 else 0.0
    peak_ram = _peak_ram_mb()
    peak_vram = _peak_vram_mb()
    return BenchResult(
        ttft_ms=round(ttft, 2),
        tokens=len(tokens),
        total_ms=round(total * 1000, 2),
        tokens_per_sec=round(tps, 2),
        peak_ram_mb=round(peak_ram, 1),
        peak_vram_mb=None if peak_vram is None else round(peak_vram, 1),
    )
