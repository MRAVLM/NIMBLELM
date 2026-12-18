"""Run a benchmark matrix: warm up each engine, then time every concurrency level."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from llm_bench.client import stream_chat
from llm_bench.config import BenchConfig, Engine, Scenario
from llm_bench.metrics import summarize
from llm_bench.prompts import build_messages
from llm_bench.results import BenchReport, RunRecord
from llm_bench.sysinfo import GpuMonitor, collect_system_info


def system_dict() -> dict[str, Any]:
    info = collect_system_info()
    return {
        "cpu": info.cpu,
        "memory_gb": info.memory_gb,
        "gpu": info.gpu,
        "os": info.os,
    }


async def _run_level(
    client: httpx.AsyncClient,
    name: str,
    engine: Engine,
    scenario_name: str,
    scenario: Scenario,
    concurrency: int,
    monitor: GpuMonitor,
) -> RunRecord:
    total = scenario.requests_for(concurrency)
    semaphore = asyncio.Semaphore(concurrency)

    async def one(index: int):
        async with semaphore:
            messages = build_messages(scenario.prompt_words, index, scenario.prompts)
            return await stream_chat(client, engine, messages, scenario.max_tokens)

    with monitor:
        started = time.perf_counter()
        results = await asyncio.gather(*(one(index) for index in range(total)))
        wall_s = time.perf_counter() - started

    summary = summarize(results, wall_s=wall_s, gpu=monitor.telemetry)
    return RunRecord(
        engine=name,
        label=engine.label or name,
        model=engine.model,
        scenario=scenario_name,
        prompt_words=scenario.prompt_words,
        max_tokens=scenario.max_tokens,
        concurrency=concurrency,
        summary=summary,
        requests=results,
    )


async def run_benchmark(
    config: BenchConfig,
    engine_names: list[str],
    *,
    client_factory: Callable[[], httpx.AsyncClient],
    monitor_factory: Callable[[], GpuMonitor],
    on_skip: Callable[[str, str | None], None] | None = None,
) -> tuple[BenchReport, int]:
    """Run every scenario for the chosen engines and return the report and skip count."""
    report = BenchReport(
        created_at=datetime.now(UTC),
        tool_version=_tool_version(),
        system=system_dict(),
        engines={
            name: {
                "label": config.engines[name].label or name,
                "model": config.engines[name].model,
            }
            for name in engine_names
        },
    )
    skipped = 0
    monitor = monitor_factory()
    async with client_factory() as client:
        alive: dict[str, Engine] = {}
        for name in engine_names:
            engine = config.engines[name]
            warm = await stream_chat(client, engine, build_messages(20, 0), 8)
            if not warm.ok:
                skipped += 1
                if on_skip is not None:
                    on_skip(name, warm.error)
                continue
            alive[name] = engine

        for scenario_name, scenario in config.scenarios.items():
            for concurrency in sorted(scenario.concurrency):
                for name, engine in alive.items():
                    report.runs.append(
                        await _run_level(
                            client,
                            name,
                            engine,
                            scenario_name,
                            scenario,
                            concurrency,
                            monitor,
                        )
                    )
    return report, skipped


def _tool_version() -> str:
    from llm_bench import __version__

    return __version__
