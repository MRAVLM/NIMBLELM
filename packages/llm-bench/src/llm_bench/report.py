from __future__ import annotations

from datetime import datetime

from llm_bench.results import BenchReport


def to_markdown(report: BenchReport) -> str:
    lines = []
    lines.append(f"# Benchmark Report")
    lines.append(f"")
    lines.append(f"Created: {report.created_at.isoformat()}")
    lines.append(f"Tool version: {report.tool_version}")
    lines.append(f"")
    lines.append(f"## System")
    lines.append(f"")
    for k, v in report.system.items():
        lines.append(f"- {k}: {v}")
    lines.append(f"")
    lines.append(f"## Engines")
    lines.append(f"")
    for name, info in report.engines.items():
        lines.append(f"### {name}")
        for k, v in info.items():
            lines.append(f"- {k}: {v}")
    lines.append(f"")
    lines.append(f"## Results")
    lines.append(f"")
    lines.append(f"| Engine | Scenario | Prompt Words | Max Tokens | Conc | TTFT p50 (ms) | TPOT p50 (ms) | Decode TPS p50 | VRAM MiB | GPU W | Errors |")
    lines.append(f"|---|---|---|---|---|---|---|---|---|---|---|")
    for run in report.runs:
        s = run.summary
        ttft = f"{s.ttft_ms_p50:.0f}" if s.ttft_ms_p50 is not None else "-"
        tpot = f"{s.tpot_ms_p50:.0f}" if s.tpot_ms_p50 is not None else "-"
        decode = f"{s.decode_tps_p50:.1f}" if s.decode_tps_p50 is not None else "-"
        vram = f"{s.gpu_vram_peak_mib:,}" if s.gpu_vram_peak_mib is not None else "-"
        power = f"{s.gpu_power_mean_w:.0f}" if s.gpu_power_mean_w is not None else "-"
        lines.append(
            f"| {run.label} | {run.scenario} | {run.prompt_words} | {run.max_tokens} | {run.concurrency} | {ttft} | {tpot} | {decode} | {vram} | {power} | {s.errors}/{s.requests} |"
        )
    return "\n".join(lines) + "\n"
