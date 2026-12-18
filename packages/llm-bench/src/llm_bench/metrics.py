"""Aggregate per-request results into the latency/throughput numbers that matter for serving."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from llm_bench.results import RequestResult, RunSummary
from llm_bench.sysinfo import GpuTelemetry


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (same definition as numpy's default)."""
    if not values:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be within [0, 100]")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def _scaled(value: float | None, factor: float) -> float | None:
    return None if value is None else value * factor


def _present(values: Iterable[float | None]) -> list[float]:
    return [v for v in values if v is not None]


def _prefill_tps(result: RequestResult) -> float | None:
    if result.prompt_tokens and result.ttft_s:
        return result.prompt_tokens / result.ttft_s
    return None


def _tpot(result: RequestResult) -> float | None:
    if result.tpot_s is not None:
        return result.tpot_s
    if result.decode_s and result.output_tokens and result.output_tokens > 1:
        return result.decode_s / (result.output_tokens - 1)
    return None


def _decode_tps(result: RequestResult) -> float | None:
    if result.decode_tps is not None:
        return result.decode_tps
    tpot = _tpot(result)
    return 1 / tpot if tpot else None


def summarize(
    results: Sequence[RequestResult], wall_s: float, gpu: GpuTelemetry | None = None
) -> RunSummary:
    """Turn a level's request results into one summary row."""
    ok = [r for r in results if r.ok]
    ttft = _present(r.ttft_s for r in ok)
    tpot = _present(_tpot(r) for r in ok)
    gaps = [gap for r in ok for gap in r.chunk_gaps_s]
    e2e = [r.e2e_s for r in ok]
    total_tokens = sum(r.output_tokens or 0 for r in ok)
    safe_wall = wall_s if wall_s > 0 else math.inf

    return RunSummary(
        requests=len(results),
        errors=len(results) - len(ok),
        wall_s=wall_s,
        ttft_ms_p50=_scaled(percentile(ttft, 50), 1000),
        ttft_ms_p95=_scaled(percentile(ttft, 95), 1000),
        tpot_ms_p50=_scaled(percentile(tpot, 50), 1000),
        tpot_ms_p95=_scaled(percentile(tpot, 95), 1000),
        itl_ms_p99=_scaled(percentile(gaps, 99), 1000),
        decode_tps_p50=percentile(_present(_decode_tps(r) for r in ok), 50),
        prefill_tps_p50=percentile(_present(_prefill_tps(r) for r in ok), 50),
        e2e_s_p50=percentile(e2e, 50),
        e2e_s_p95=percentile(e2e, 95),
        output_tokens_mean=total_tokens / len(ok) if ok else None,
        output_tps=total_tokens / safe_wall,
        request_rate=len(ok) / safe_wall,
        gpu_vram_peak_mib=gpu.vram_peak_mib if gpu else None,
        gpu_power_mean_w=gpu.power_mean_w if gpu else None,
        gpu_power_peak_w=gpu.power_peak_w if gpu else None,
        gpu_util_mean_pct=gpu.util_mean_pct if gpu else None,
    )
