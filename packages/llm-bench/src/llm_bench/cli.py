"""Command line interface for llm-bench."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import httpx
import typer

from llm_bench import __version__
from llm_bench.config import BenchConfig
from llm_bench.report import to_markdown
from llm_bench.results import BenchReport
from llm_bench.runner import run_benchmark
from llm_bench.sysinfo import GpuMonitor

app = typer.Typer(add_completion=False, help="Benchmark OpenAI-compatible inference servers.")


def _http_client() -> httpx.AsyncClient:
    """Create the HTTP client used for every request. Tests replace this hook."""
    return httpx.AsyncClient()


def _gpu_monitor() -> GpuMonitor:
    """Create the GPU sampler. Tests replace this hook."""
    return GpuMonitor()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"llm-bench {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        is_eager=True,
        callback=_version_callback,
        help="Show the version and exit.",
    ),
) -> None:
    """Benchmark OpenAI-compatible inference servers."""


@app.command()
def run(
    config: Path = typer.Option(..., "-c", "--config", exists=True, dir_okay=False),  # noqa: B008
    engine: str | None = typer.Option(None, "-e", "--engine"),
    tag: str = typer.Option("", "--tag"),
    output_dir: Path = typer.Option(Path("benchmarks/results"), "--output-dir"),  # noqa: B008
    fail_on_error: bool = typer.Option(False, "--fail-on-error"),
) -> None:
    """Run the configured scenarios and write JSON and Markdown results."""
    bench = BenchConfig.load(config)
    if engine is not None and engine not in bench.engines:
        typer.echo(f"unknown engine: {engine}", err=True)
        raise typer.Exit(2)
    names = [engine] if engine else list(bench.engines)

    def on_skip(name: str, error: str | None) -> None:
        typer.echo(f"Skipping {name}: {error}")

    report, skipped = asyncio.run(
        run_benchmark(
            bench,
            names,
            client_factory=_http_client,
            monitor_factory=_gpu_monitor,
            on_skip=on_skip,
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    json_path = output_dir / f"{stamp}{'-' + tag if tag else ''}.json"
    report.save(json_path)
    json_path.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")
    typer.echo(f"Wrote {json_path}")

    if fail_on_error and skipped:
        raise typer.Exit(1)


@app.command()
def probe(
    config: Path = typer.Option(..., "-c", "--config", exists=True, dir_okay=False),  # noqa: B008
) -> None:
    """Print the configured engines and their model ids."""
    bench = BenchConfig.load(config)
    for name, item in bench.engines.items():
        typer.echo(f"{name}: {item.model} ({item.base_url})")


@app.command()
def report(
    files: list[Path] = typer.Argument(..., exists=True, dir_okay=False),  # noqa: B008
    format: str = typer.Option("markdown", "--format"),
    output: Path | None = typer.Option(None, "--output"),  # noqa: B008
) -> None:
    """Render one or more result files as Markdown."""
    if format != "markdown":
        typer.echo(f"unknown format: {format}", err=True)
        raise typer.Exit(2)
    loaded = [BenchReport.load(path) for path in files]
    merged = loaded[0].merged_with(loaded[1:])
    text = to_markdown(merged)
    if output is not None:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"Wrote {output}")
    else:
        typer.echo(text)
