"""Measure a running NimbleLM gateway with real streaming requests.

This is a small, dependency-light benchmark. It reports time to first token
(TTFT), total latency and decode speed, then checks the deterministic cache.
It never uses a cached prompt for the streaming runs.

Example:
    python scripts/bench_gateway.py --model persian --runs 3 --max-tokens 64
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return round(ordered[index], 4)


def _summary(values: list[float]) -> dict[str, float | None]:
    return {
        "p50": pct(values, 0.50),
        "p95": pct(values, 0.95),
        "mean": round(statistics.fmean(values), 4) if values else None,
        "min": round(min(values), 4) if values else None,
        "max": round(max(values), 4) if values else None,
    }


async def _stream_once(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first_at: float | None = None
    last_at: float | None = None
    chunks = 0
    usage: dict[str, Any] = {}
    text_parts: list[str] = []
    async with client.stream(
        "POST", f"{base_url}/v1/chat/completions", json=body, timeout=None
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                break
            if not data:
                continue
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                content = (choice.get("delta") or {}).get("content")
                if not content:
                    continue
                now = time.perf_counter()
                if first_at is None:
                    first_at = now
                last_at = now
                chunks += 1
                text_parts.append(content)
    end = time.perf_counter()
    completion_tokens = usage.get("completion_tokens") or chunks
    decode_s = (last_at - first_at) if (first_at and last_at) else None
    tps = (
        (completion_tokens - 1) / decode_s
        if decode_s and completion_tokens and completion_tokens > 1
        else None
    )
    return {
        "ttft_s": round((first_at - start), 4) if first_at else None,
        "total_s": round(end - start, 4),
        "decode_s": round(decode_s, 4) if decode_s else None,
        "completion_tokens": completion_tokens,
        "chunks": chunks,
        "tokens_per_s": round(tps, 2) if tps else None,
        "preview": "".join(text_parts)[:160],
    }


async def _cache_check(
    client: httpx.AsyncClient, base_url: str, model: str, max_tokens: int
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": f"Reply with the single word ready. Cache probe {time.time_ns()}",
            }
        ],
        "stream": False,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    timings: list[float] = []
    statuses: list[str] = []
    for _ in range(2):
        start = time.perf_counter()
        response = await client.post(f"{base_url}/v1/chat/completions", json=body, timeout=None)
        timings.append(round(time.perf_counter() - start, 4))
        statuses.append(response.headers.get("x-cache", "?"))
        response.raise_for_status()
    return {
        "miss_s": timings[0],
        "hit_s": timings[1],
        "statuses": statuses,
        "speedup": round(timings[0] / timings[1], 2) if timings[1] else None,
    }


async def _ollama_ps(ollama_url: str) -> list[dict[str, Any]]:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{ollama_url}/api/ps")
            response.raise_for_status()
            models = response.json().get("models") or []
            return [
                {
                    "name": model.get("name") or model.get("model"),
                    "size_gb": round((model.get("size") or 0) / (1024**3), 2),
                    "vram_gb": round((model.get("size_vram") or 0) / (1024**3), 2),
                    "expires_at": model.get("expires_at"),
                }
                for model in models
            ]
    except Exception as exc:
        return [{"error": f"{type(exc).__name__}: {exc}"}]


async def run(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    async with httpx.AsyncClient() as client:
        health: dict[str, Any] = {}
        models: list[dict[str, Any]] = []
        try:
            response = await client.get(f"{base_url}/healthz", timeout=5.0)
            response.raise_for_status()
            health = response.json()
        except Exception as exc:
            health = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            response = await client.get(f"{base_url}/v1/models", timeout=10.0)
            response.raise_for_status()
            models = response.json().get("data") or []
        except Exception as exc:
            models = [{"error": f"{type(exc).__name__}: {exc}"}]

        # Warm up outside the measured runs: model load and first kernels are not decode.
        warm = await _stream_once(
            client, base_url, args.model, f"Warm up {time.time_ns()}. Say ready.", 8, 0.0
        )
        runs: list[dict[str, Any]] = []
        for index in range(args.runs):
            nonce = f"{time.time_ns()}-{index}"
            prompt = f"{args.prompt}\n\n[run {nonce}]"
            result = await _stream_once(
                client, base_url, args.model, prompt, args.max_tokens, args.temperature
            )
            result["run"] = index + 1
            runs.append(result)

        cache = (
            await _cache_check(client, base_url, args.model, min(args.max_tokens, 16))
            if args.cache_check
            else {}
        )
        try:
            stats_response = await client.get(f"{base_url}/v1/cache/stats", timeout=5.0)
            cache_stats = stats_response.json()
        except Exception as exc:
            cache_stats = {"error": f"{type(exc).__name__}: {exc}"}

    ttft = [r["ttft_s"] for r in runs if r["ttft_s"] is not None]
    total = [r["total_s"] for r in runs]
    tps = [r["tokens_per_s"] for r in runs if r["tokens_per_s"] is not None]
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "base_url": base_url,
        "model": args.model,
        "settings": {
            "runs": args.runs,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "prompt": args.prompt,
        },
        "health": health,
        "models": models,
        "ollama_loaded": await _ollama_ps(args.ollama_url.rstrip("/")),
        "warmup": warm,
        "stream": {
            "runs": runs,
            "ttft_s": _summary(ttft),
            "total_s": _summary(total),
            "tokens_per_s": _summary(tps),
        },
        "cache": cache,
        "gateway_cache": cache_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="persian")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--prompt", default="Explain in one short sentence why a local model is useful."
    )
    parser.add_argument("--output", type=Path, default=Path("docs/optimization-results.json"))
    parser.add_argument("--no-cache-check", dest="cache_check", action="store_false")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    result = asyncio.run(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    stream = result["stream"]
    print(
        json.dumps(
            {
                "model": result["model"],
                "ttft_s": stream["ttft_s"],
                "total_s": stream["total_s"],
                "tokens_per_s": stream["tokens_per_s"],
                "cache": result["cache"],
                "output": str(args.output),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
