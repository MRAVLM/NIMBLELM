"""Benchmark result models: one request, one concurrency level and one report."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RequestResult(BaseModel):
    """Outcome of one streamed request."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    e2e_s: float = 0.0
    ttft_s: float | None = None
    decode_s: float | None = None
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    token_source: str = "chunks"
    chunk_gaps_s: list[float] = Field(default_factory=list, exclude=True)
    finish_reason: str | None = None
    error: str | None = None
    tpot_s: float | None = None
    decode_tps: float | None = None
    server_timings: dict[str, Any] | None = None


class RunSummary(BaseModel):
    """Metrics for one (engine, scenario, concurrency) cell.

    Latencies are per request; ``output_tps`` and ``request_rate`` are aggregate over the
    wall-clock time of the whole level.
    """

    requests: int = 0
    errors: int = 0
    wall_s: float = 0.0
    ttft_ms_p50: float | None = None
    ttft_ms_p95: float | None = None
    tpot_ms_p50: float | None = None
    tpot_ms_p95: float | None = None
    itl_ms_p99: float | None = None
    decode_tps_p50: float | None = None
    prefill_tps_p50: float | None = None
    e2e_s_p50: float | None = None
    e2e_s_p95: float | None = None
    output_tokens_mean: float | None = None
    output_tps: float = 0.0
    request_rate: float = 0.0
    gpu_vram_peak_mib: int | None = None
    gpu_power_mean_w: float | None = None
    gpu_power_peak_w: float | None = None
    gpu_util_mean_pct: float | None = None


class RunRecord(BaseModel):
    """One (engine, scenario, concurrency) run and its requests."""

    engine: str
    label: str
    model: str
    scenario: str
    prompt_words: int
    max_tokens: int
    concurrency: int
    summary: RunSummary
    requests: list[RequestResult] = Field(default_factory=list)


class BenchReport(BaseModel):
    """A full benchmark report, saved as JSON and rendered as Markdown."""

    created_at: datetime
    tool_version: str
    system: dict[str, Any] = Field(default_factory=dict)
    engines: dict[str, Any] = Field(default_factory=dict)
    runs: list[RunRecord] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BenchReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def merged_with(self, others: list[BenchReport]) -> BenchReport:
        """Return one report with the runs of ``self`` and ``others``, in order."""
        merged = self.model_copy(deep=True)
        known = set(self.engines)
        for other in others:
            for name, info in other.engines.items():
                if name not in known:
                    merged.engines[name] = info
                    known.add(name)
            merged.runs.extend(other.runs)
        return merged
