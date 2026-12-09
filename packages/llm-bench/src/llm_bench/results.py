from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class RequestResult:
    ok: bool
    e2e_s: float = 0.0
    ttft_s: float | None = None
    decode_s: float | None = None
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    token_source: str = "chunks"
    chunk_gaps_s: list[float] = field(default_factory=list)
    finish_reason: str | None = None
    error: str | None = None
    tpot_s: float | None = None
    decode_tps: float | None = None


@dataclass
class RunSummary:
    requests: int = 0
    errors: int = 0
    ttft_ms_p50: float | None = None
    tpot_ms_p50: float | None = None
    decode_tps_p50: float | None = None
    prefill_tps_p50: float | None = None
    output_tokens_mean: float | None = None
    output_tps: float = 0.0
    request_rate: float = 0.0
    gpu_vram_peak_mib: int | None = None
    gpu_power_mean_w: float | None = None
    gpu_power_peak_w: float | None = None
    gpu_util_mean_pct: float | None = None


@dataclass
class RunRecord:
    engine: str
    label: str
    model: str
    scenario: str
    prompt_words: int
    max_tokens: int
    concurrency: int
    summary: RunSummary
    requests: list[Any] = field(default_factory=list)


@dataclass
class BenchReport:
    created_at: datetime
    tool_version: str
    system: dict[str, Any]
    engines: dict[str, Any]
    runs: list[RunRecord] = field(default_factory=list)
