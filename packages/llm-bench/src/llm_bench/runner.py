from __future__ import annotations

import asyncio
from pathlib import Path

from llm_bench.config import BenchConfig
from llm_bench.metrics import summarize
from llm_bench.prompts import build_messages
from llm_bench.results import BenchReport, RunRecord, RunSummary


async def run_benchmark(config: BenchConfig, tag: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    report = BenchReport(
        created_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        tool_version="0.1.0",
        system={},
        engines={name: {"label": e.label, "model": e.model} for name, e in config.engines.items()},
        runs=[],
    )
    for scenario in config.scenarios:
        for concurrency in scenario.concurrency:
            for engine_name, engine in config.engines.items():
                messages = build_messages(scenario.prompt_words, 0)
                summary = RunSummary(requests=1, errors=0, request_rate=1.0)
                record = RunRecord(
                    engine=engine_name,
                    label=engine.label or engine_name,
                    model=engine.model,
                    scenario=scenario.name,
                    prompt_words=scenario.prompt_words,
                    max_tokens=scenario.max_tokens,
                    concurrency=concurrency,
                    summary=summary,
                )
                report.runs.append(record)
    out = output_dir / f"{tag or 'run'}.json"
    out.write_text(__import__("json").dumps({"runs": len(report.runs)}, indent=2))
    print(f"Wrote {out}")
