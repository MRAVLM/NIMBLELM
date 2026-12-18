"""Render a benchmark report as Markdown."""

from __future__ import annotations

from llm_bench.results import BenchReport, RunSummary

TABLE_HEADER = (
    "| Engine | Scenario | Conc | TTFT p50 (ms) | TPOT p50 (ms) | Decode TPS p50 "
    "| VRAM MiB | GPU W | Errors |"
)
TABLE_RULE = "|---|---|---|---|---|---|---|---|---|"


def _num(value: float | None, digits: int = 0) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _hardware_line(report: BenchReport) -> str:
    parts: list[str] = []
    cpu = report.system.get("cpu")
    if cpu:
        parts.append(str(cpu))
    memory = report.system.get("memory_gb")
    if memory:
        parts.append(f"{memory} GB RAM")
    gpu = report.system.get("gpu")
    if gpu:
        parts.append(str(gpu))
    os_name = report.system.get("os")
    if os_name:
        parts.append(str(os_name))
    return "**Hardware:** " + " · ".join(parts)


def _row(label: str, scenario: str, concurrency: int, summary: RunSummary) -> str:
    vram = f"{summary.gpu_vram_peak_mib:,}" if summary.gpu_vram_peak_mib is not None else "-"
    power = _num(summary.gpu_power_mean_w)
    return (
        f"| {label} | {scenario} | {concurrency} | "
        f"{_num(summary.ttft_ms_p50)} | {_num(summary.tpot_ms_p50)} | "
        f"{_num(summary.decode_tps_p50, 1)} | {vram} | {power} | "
        f"{summary.errors}/{summary.requests} |"
    )


def to_markdown(report: BenchReport) -> str:
    """Render the whole report, starting with the hardware line."""
    lines: list[str] = [_hardware_line(report), ""]
    lines.append(f"Created: {report.created_at.isoformat()}")
    lines.append(f"Tool version: {report.tool_version}")
    lines.append("")
    if report.engines:
        lines.append("## Engines")
        lines.append("")
        for name, info in report.engines.items():
            if isinstance(info, dict):
                label = info.get("label") or name
                model = info.get("model")
                lines.append(f"- **{name}**: {label}" + (f" (`{model}`)" if model else ""))
            else:
                lines.append(f"- **{name}**: {info}")
        lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(TABLE_HEADER)
    lines.append(TABLE_RULE)
    for run in report.runs:
        lines.append(_row(run.label, run.scenario, run.concurrency, run.summary))
    return "\n".join(lines) + "\n"
