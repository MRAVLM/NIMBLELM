"""Measure gateway overhead and gzip size on a server/VPS profile.

Starts an instant fake OpenAI backend and a real gateway process (uvicorn, the
same server mode a VPS runs), then streams completions at several concurrency
levels straight to the fake backend and through the gateway. Every millisecond
in the result is client, loopback or gateway work; no model is involved.

Example:
    PYTHONPATH="services/gateway/src;packages/llm-bench/src;packages/llm-agent/src" \
      python scripts/bench_vps_gateway.py --output docs/vps-benchmark-results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
TOKENS = 64
FAKE_PORT = 9199
GATEWAY_PORT = 8199


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))], 4)


async def _fake_response(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, body: dict[str, Any]
) -> None:
    if body.get("stream"):
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
        )
        for index in range(TOKENS):
            chunk = {
                "id": "fake",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": body.get("model", "fake"),
                "choices": [{"index": 0, "delta": {"content": f"tok{index} "}, "finish_reason": None}],
            }
            writer.write(f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n".encode())
            await writer.drain()
        usage = {"prompt_tokens": 8, "completion_tokens": TOKENS, "total_tokens": 8 + TOKENS}
        writer.write(
            f"data: {json.dumps({'choices': [], 'usage': usage}, separators=(',', ':'))}\n\n".encode()
        )
        writer.write(b"data: [DONE]\n\n")
    else:
        payload = {
            "id": "fake",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "fake"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok " * 64},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": TOKENS, "total_tokens": 8 + TOKENS},
        }
        raw = json.dumps(payload).encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode()
            + raw
        )
    await writer.drain()
    writer.close()


async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, ConnectionError):
        writer.close()
        return
    lines = head.decode("latin-1").split("\r\n")
    request_line = lines[0].split()
    path = request_line[1] if len(request_line) > 1 else "/"
    headers = {
        key.lower(): value.strip() for key, _, value in (line.partition(":") for line in lines[1:] if line)
    }
    length = int(headers.get("content-length", "0") or 0)
    body = json.loads(await reader.readexactly(length)) if length else {}
    if path == "/v1/models":
        raw = json.dumps({"object": "list", "data": [{"id": "fake"}]}).encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode()
            + raw
        )
        await writer.drain()
        writer.close()
    else:
        await _fake_response(reader, writer, body)


async def _stream_once(
    client: httpx.AsyncClient, base_url: str, model: str, request_id: int
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"Relay probe {request_id}"}],
        "stream": True,
        "max_tokens": TOKENS,
        "temperature": 0.0,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first_at: float | None = None
    tokens = 0
    async with client.stream(
        "POST", f"{base_url}/v1/chat/completions", json=body, timeout=60.0
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            event = json.loads(line.removeprefix("data:").strip())
            for choice in event.get("choices") or []:
                if (choice.get("delta") or {}).get("content"):
                    first_at = first_at or time.perf_counter()
                    tokens += 1
    end = time.perf_counter()
    return {
        "ttft_s": (first_at - start) if first_at else None,
        "total_s": end - start,
        "tokens": tokens,
    }


async def _level(
    url: str, model: str, concurrency: int, requests: int
) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=max(concurrency * 2, 16), max_keepalive_connections=64)
    started = time.perf_counter()
    async with httpx.AsyncClient(limits=limits) as client:
        # One streaming request warms the client connection pool.
        await _stream_once(client, url, model, -1)
        queue: asyncio.Queue[int] = asyncio.Queue()
        for index in range(requests):
            queue.put_nowait(index)

        async def worker() -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            while not queue.empty():
                index = queue.get_nowait()
                out.append(await _stream_once(client, url, model, index))
            return out

        groups = await asyncio.gather(*[worker() for _ in range(concurrency)])
    wall = time.perf_counter() - started
    runs = [run for group in groups for run in group]
    ttft = [r["ttft_s"] for r in runs if r["ttft_s"] is not None]
    tokens = sum(r["tokens"] for r in runs)
    return {
        "concurrency": concurrency,
        "requests": requests,
        "ttft_p50_ms": round(pct(ttft, 0.50) * 1000, 3) if ttft else None,
        "ttft_p95_ms": round(pct(ttft, 0.95) * 1000, 3) if ttft else None,
        "relay_tokens_per_s": round(tokens / wall, 1) if wall else None,
        "wall_s": round(wall, 3),
    }


def _write_config(directory: Path) -> Path:
    path = directory / "gateway-pseudo-vps.yaml"
    path.write_text(
        "\n".join(
            [
                "default_backend: fake",
                "cache_ttl_s: 300",
                "cache_max_entries: 256",
                "warmup: false",
                "backends:",
                "  fake:",
                "    engine: openai",
                f"    base_url: http://127.0.0.1:{FAKE_PORT}/v1",
                "    model: fake",
            ]
        ),
        encoding="utf-8",
    )
    return path


async def _wait_for(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient() as client:
        while time.monotonic() < deadline:
            try:
                if (await client.get(url, timeout=1.0)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.2)
    raise RuntimeError(f"server did not become ready: {url}")


async def run(args: argparse.Namespace) -> dict[str, Any]:
    server = await asyncio.start_server(_handle, "127.0.0.1", FAKE_PORT)
    with tempfile.TemporaryDirectory(prefix="nimblelm-vps-bench-") as tmp:
        config = _write_config(Path(tmp))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            str(ROOT / p) for p in (
                "services/gateway/src", "packages/llm-bench/src", "packages/llm-agent/src"
            )
        )}
        gateway = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "llm_gateway", "-c", str(config),
            "--host", "127.0.0.1", "--port", str(GATEWAY_PORT),
            "--ui-dir", str(ROOT / "ui" / "dist"),
            cwd=str(ROOT), env=env,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await _wait_for(f"http://127.0.0.1:{GATEWAY_PORT}/healthz")
            await _wait_for(f"http://127.0.0.1:{FAKE_PORT}/v1/models")
            results: dict[str, list[dict[str, Any]]] = {"direct": [], "gateway": []}
            for level in args.levels:
                for label, base_url, model in (
                    ("direct", f"http://127.0.0.1:{FAKE_PORT}", "fake"),
                    ("gateway", f"http://127.0.0.1:{GATEWAY_PORT}", "fake"),
                ):
                    result = await _level(base_url, model, level, args.requests)
                    result["mode"] = label
                    results[label].append(result)

            gzip_result: dict[str, Any] = {}
            async with httpx.AsyncClient() as client:
                plain = await client.get(
                    f"http://127.0.0.1:{GATEWAY_PORT}/", headers={"Accept-Encoding": "identity"}
                )
                raw_size = len(plain.content)
                # Stream raw bytes: httpx decodes gzip on .content, so aiter_raw
                # is what actually crosses the wire.
                gz_size = 0
                async with client.stream(
                    "GET", f"http://127.0.0.1:{GATEWAY_PORT}/",
                    headers={"Accept-Encoding": "gzip"},
                ) as packed:
                    async for chunk in packed.aiter_raw():
                        gz_size += len(chunk)
            if raw_size:
                gzip_result = {
                    "ui_identity_bytes": raw_size,
                    "ui_gzip_bytes": gz_size,
                    "saved_percent": round(100 * (1 - gz_size / raw_size), 1),
                }
            return {
                "generated_at": datetime.now(UTC).isoformat(),
                "platform": sys.platform,
                "python": sys.version.split()[0],
                "tokens_per_request": TOKENS,
                "levels": results,
                "gzip": gzip_result,
            }
        finally:
            gateway.terminate()
            try:
                await asyncio.wait_for(gateway.wait(), timeout=10)
            except TimeoutError:
                gateway.kill()
                await gateway.wait()
            server.close()
            await server.wait_closed()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("docs/vps-benchmark-results.json"))
    args = parser.parse_args()
    result = asyncio.run(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for mode in ("direct", "gateway"):
        for row in result["levels"][mode]:
            print(
                f"{mode:8s} c={row['concurrency']:3d} "
                f"ttft_p50={row['ttft_p50_ms']} ms "
                f"ttft_p95={row['ttft_p95_ms']} ms "
                f"relay={row['relay_tokens_per_s']} tok/s"
            )
    print("gzip:", json.dumps(result["gzip"]))
    print("output:", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
