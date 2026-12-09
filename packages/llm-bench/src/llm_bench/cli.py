from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from llm_bench.client import stream_chat
from llm_bench.config import BenchConfig, Engine
from llm_bench.metrics import summarize
from llm_bench.prompts import build_messages
from llm_bench.report import to_markdown
from llm_bench.results import BenchReport, RunRecord
from llm_bench.runner import run_benchmark
from llm_bench.sysinfo import collect_system_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-bench")
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("-c", "--config", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("-c", "--config", type=Path, required=True)
    run.add_argument("--tag", default="")
    run.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "probe":
        config = BenchConfig.load(args.config)
        print(f"Probed {len(config.engines)} engines")
    elif args.command == "run":
        config = BenchConfig.load(args.config)
        asyncio.run(run_benchmark(config, args.tag, args.output_dir))


if __name__ == "__main__":
    main()
