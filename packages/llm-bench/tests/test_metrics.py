from __future__ import annotations

from datetime import UTC, datetime

import pytest
from llm_bench.client import RequestResult
from llm_bench.metrics import percentile, summarize
from llm_bench.report import to_markdown
from llm_bench.results import BenchReport, RunRecord
from llm_bench.sysinfo import GpuTelemetry, _parse_smi_sample


@pytest.mark.parametrize(
    ("q", "expected"),
    [(0, 1.0), (50, 2.5), (100, 4.0), (25, 1.75)],
)
def test_percentile_interpolates_linearly(q: float, expected: float) -> None:
    assert percentile([4.0, 1.0, 3.0, 2.0], q) == pytest.approx(expected)


def test_percentile_edge_cases() -> None:
    assert percentile([], 50) is None
    assert percentile([7.0], 99) == 7.0
    with pytest.raises(ValueError, match="q must be"):
        percentile([1.0], 101)


def _ok(ttft: float, decode: float, tokens: int, prompt: int = 100) -> RequestResult:
    return RequestResult(
        ok=True,
        e2e_s=ttft + decode,
        ttft_s=ttft,
        decode_s=decode,
        output_tokens=tokens,
        prompt_tokens=prompt,
        token_source="usage",
        chunk_gaps_s=[decode / (tokens - 1)] * (tokens - 1),
    )


def test_summarize_computes_latency_and_throughput() -> None:
    results = [
        _ok(ttft=0.1, decode=1.0, tokens=11),  # 100 ms/token
        _ok(ttft=0.3, decode=2.0, tokens=11),  # 200 ms/token
        RequestResult(ok=False, e2e_s=0.01, error="boom"),
    ]
    summary = summarize(results, wall_s=2.0)

    assert summary.requests == 3
    assert summary.errors == 1
    assert summary.ttft_ms_p50 == pytest.approx(200)
    assert summary.tpot_ms_p50 == pytest.approx(150)
    assert summary.decode_tps_p50 == pytest.approx(7.5)
    assert summary.prefill_tps_p50 == pytest.approx((1000 + 100 / 0.3) / 2)
    assert summary.output_tokens_mean == pytest.approx(11)
    assert summary.output_tps == pytest.approx(22 / 2.0)
    assert summary.request_rate == pytest.approx(1.0)


def test_summarize_all_failed() -> None:
    summary = summarize([RequestResult(ok=False, e2e_s=0.1, error="x")], wall_s=0.1)

    assert summary.errors == 1
    assert summary.ttft_ms_p50 is None
    assert summary.output_tokens_mean is None
    assert summary.output_tps == 0


def test_gpu_telemetry_parsing_and_markdown() -> None:
    assert _parse_smi_sample("5412, 312.45, 94") == (5412, 312.45, 94.0)
    assert _parse_smi_sample("5412, [N/A], 50") == (5412, None, 50.0)
    assert _parse_smi_sample("bad") is None

    gpu = GpuTelemetry(vram_peak_mib=5412, power_mean_w=310.5, power_peak_w=348.0, util_mean_pct=88)
    summary = summarize([_ok(ttft=0.05, decode=0.5, tokens=11)], wall_s=0.55, gpu=gpu)
    assert summary.gpu_vram_peak_mib == 5412
    assert summary.gpu_power_mean_w == 310.5

    report = BenchReport(
        created_at=datetime(2026, 12, 5, tzinfo=UTC),
        tool_version="0.1.0",
        system={
            "cpu": "Core i5-12400F",
            "memory_gb": 47.8,
            "gpu": "NVIDIA GeForce RTX 3080 (10.0 GB)",
            "os": "Windows-11",
        },
        engines={"cuda": {"label": "llama.cpp CUDA", "model": "qwen3.5-4b", "server": "b13007"}},
        runs=[
            RunRecord(
                engine="cuda",
                label="llama.cpp CUDA",
                model="qwen3.5-4b",
                scenario="chat",
                prompt_words=40,
                max_tokens=256,
                concurrency=1,
                summary=summary,
                requests=[],
            )
        ],
    )
    md = to_markdown(report)
    assert "NVIDIA GeForce RTX 3080 (10.0 GB)" in md
    assert "| VRAM MiB | GPU W | Errors |" in md
    assert "| 5,412 | 310 | 0/1 |" in md
