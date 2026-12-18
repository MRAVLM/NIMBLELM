"""System-level benchmark for the local NimbleLM stack.

It does not change GPU or system settings. It only sends HTTP requests to the
gateway (port 8000) and reads NVIDIA counters through NVML while they run.

Measures
  1. warm streaming latency per backend (fast / optimized)
  2. GPU use, VRAM and power while the optimized model decodes
  3. concurrency 1 / 2 / 4 on the gateway, plus fast+optimized at the same time
  4. deterministic response cache (MISS then HIT)

Usage
  python scripts/bench-systems.py
  python scripts/bench-systems.py --rounds 2
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from bench import CHAT_CAP, FOREIGN, ui_prompt

GATEWAY = "http://127.0.0.1:8000/v1/chat/completions"

# (label, question, words the answer must keep)
TASKS = [
    ("capital", "What is the capital of Japan?", ["tokyo"]),
    ("ram", "What does RAM do in a computer?", ["ram"]),
    ("http", "What does HTTP stand for?", ["hypertext"]),
    ("night", "Why is the night sky dark?", ["dark"]),
]


def quality(text: str, keys: list[str]) -> bool:
    low = text.lower()
    return all(k in low for k in keys) and not FOREIGN.search(text)


def stream_call(model: str, task: tuple[str, str, list[str]]) -> dict[str, object]:
    """One streaming chat request shaped like the UI."""
    _, prompt, keys = task
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": ui_prompt(prompt)},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.35,
        "top_p": 0.85,
        "top_k": 20,
        "max_tokens": CHAT_CAP,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    import json

    request = urllib.request.Request(
        GATEWAY,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    ttft = None
    text = ""
    tokens = 0
    backend = ""
    error = ""
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            backend = response.headers.get("X-Backend", "")
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                usage = chunk.get("usage") or {}
                if usage.get("completion_tokens"):
                    tokens = usage["completion_tokens"]
                choices = chunk.get("choices") or []
                piece = (choices[0].get("delta") or {}).get("content") if choices else ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - started
                    text += piece
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}"
    except Exception as exc:  # network failure must show up in the report
        error = f"{type(exc).__name__}: {exc}"
    total = time.perf_counter() - started
    return {
        "backend": backend,
        "ttft_ms": (ttft or 0) * 1000,
        "total_ms": total * 1000,
        "tokens": tokens,
        "ok": quality(text, keys) and not error,
        "error": error,
    }


class GpuSampler(threading.Thread):
    """Read NVIDIA counters in the background while requests run."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stop_event = threading.Event()
        self.samples: list[dict[str, float]] = []
        self.unavailable = ""

    def run(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            while not self.stop_event.is_set():
                sample: dict[str, float] = {
                    "util": float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu),
                    "mem_mb": pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024 * 1024),
                }
                try:
                    sample["power_w"] = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
                except Exception:
                    sample["power_w"] = 0.0
                self.samples.append(sample)
                self.stop_event.wait(0.1)
        except Exception as exc:  # no NVML: still run the HTTP part
            self.unavailable = f"{type(exc).__name__}: {exc}"


def gpu_snapshot(label: str) -> None:
    sampler = GpuSampler()
    sampler.start()
    time.sleep(0.3)
    sampler.stop_event.set()
    sampler.join(timeout=2)
    if sampler.unavailable or not sampler.samples:
        print(f"gpu {label}: unavailable ({sampler.unavailable or 'no samples'})")
        return
    s = sampler.samples[-1]
    print(f"gpu {label}: util={s['util']:.0f}% vram={s['mem_mb']:.0f}MiB power={s['power_w']:.0f}W")


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))]


def latency_suite(rounds: int) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for model in ("fast", "optimized"):
        rows = []
        for rd in range(rounds):
            for task in TASKS:
                result = stream_call(model, task)
                rows.append(result)
                print(
                    f"lat r{rd} {model:9s} {task[0]:8s} "
                    f"ttft={result['ttft_ms']:5.0f}ms total={result['total_ms']:5.0f}ms "
                    f"tok={result['tokens']:3d} ok={result['ok']} {result['error']}",
                    flush=True,
                )
        ok = sum(1 for r in rows if r["ok"])
        med_total = statistics.median(r["total_ms"] for r in rows)
        tok_per_s = sum(r["tokens"] for r in rows) / (sum(r["total_ms"] for r in rows) / 1000)
        summary[model] = {
            "ttft_ms": statistics.median(r["ttft_ms"] for r in rows),
            "total_ms": med_total,
            "p95_ms": percentile([r["total_ms"] for r in rows], 0.95),
            "tok_s": tok_per_s,
            "ok": ok,
            "n": len(rows),
        }
        s = summary[model]
        print(
            f"summary {model:9s} ttft={s['ttft_ms']:.0f}ms total={s['total_ms']:.0f}ms "
            f"p95={s['p95_ms']:.0f}ms tok/s={s['tok_s']:.1f} quality={ok}/{len(rows)}"
        )
    return summary


def gpu_load_suite() -> None:
    sampler = GpuSampler()
    sampler.start()
    rows = []
    for i in range(12):
        result = stream_call("optimized", TASKS[i % len(TASKS)])
        rows.append(result)
    sampler.stop_event.set()
    sampler.join(timeout=2)
    ok = sum(1 for r in rows if r["ok"])
    if sampler.unavailable or not sampler.samples:
        print(f"gpu load: unavailable ({sampler.unavailable or 'no samples'})")
        return
    utils = [s["util"] for s in sampler.samples]
    mems = [s["mem_mb"] for s in sampler.samples]
    powers = [s["power_w"] for s in sampler.samples]
    print(
        f"gpu load: samples={len(utils)} util_avg={statistics.mean(utils):.0f}% "
        f"util_max={max(utils):.0f}% vram_max={max(mems):.0f}MiB "
        f"power_avg={statistics.mean(powers):.0f}W requests_ok={ok}/{len(rows)}"
    )


def concurrency_suite(rounds: int) -> None:
    for workers in (1, 2, 4):
        batch_rows: list[dict[str, object]] = []
        batch_walls: list[float] = []
        for rd in range(rounds):
            tasks = [TASKS[(rd * workers + i) % len(TASKS)] for i in range(workers)]
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(stream_call, ["optimized"] * workers, tasks))
            wall = time.perf_counter() - started
            batch_walls.append(wall * 1000)
            batch_rows.extend(rows)
            errs = [r["error"] for r in rows if r["error"]]
            print(
                f"conc n={workers} r{rd}: wall={wall * 1000:5.0f}ms "
                f"req_ms={[round(float(r['total_ms'])) for r in rows]} "
                f"tok={[r['tokens'] for r in rows]} errors={errs}",
                flush=True,
            )
        ok = sum(1 for r in batch_rows if r["ok"])
        total_tokens = sum(int(r["tokens"]) for r in batch_rows)
        throughput = total_tokens / (sum(batch_walls) / 1000)
        print(
            f"summary conc n={workers}: median_req={statistics.median(float(r['total_ms']) for r in batch_rows):.0f}ms "
            f"median_batch={statistics.median(batch_walls):.0f}ms "
            f"throughput={throughput:.1f} tok/s quality={ok}/{len(batch_rows)}"
        )

    # One fast and one optimized request at the same time.
    results: list[dict[str, object]] = []
    for rd in range(rounds):
        with ThreadPoolExecutor(max_workers=2) as pool:
            fast_f = pool.submit(stream_call, "fast", TASKS[rd % len(TASKS)])
            opt_f = pool.submit(stream_call, "optimized", TASKS[(rd + 1) % len(TASKS)])
            results.append({"fast": fast_f.result(), "optimized": opt_f.result()})
    for model in ("fast", "optimized"):
        rows_m = [entry[model] for entry in results]
        print(
            f"summary mixed {model:9s}: median_total={statistics.median(float(r['total_ms']) for r in rows_m):.0f}ms "
            f"quality={sum(1 for r in rows_m if r['ok'])}/{len(rows_m)}"
        )


def cache_suite() -> None:
    import json

    body = json.dumps(
        {
            "model": "fast",
            "messages": [{"role": "user", "content": "Reply with only the word ready."}],
            "temperature": 0,
            "max_tokens": 4,
            "stream": False,
        }
    ).encode()
    headers = {"Content-Type": "application/json"}
    for attempt in ("first", "second"):
        request = urllib.request.Request(GATEWAY, data=body, headers=headers)
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=60) as response:
            response.read()
            ms = (time.perf_counter() - started) * 1000
            print(f"cache {attempt}: status={response.status} x-cache={response.headers.get('X-Cache')} {ms:.0f}ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="System-level benchmark for NimbleLM.")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    gpu_snapshot("idle")
    latency_suite(args.rounds)
    gpu_load_suite()
    concurrency_suite(args.rounds)
    cache_suite()
    gpu_snapshot("after")


if __name__ == "__main__":
    main()
