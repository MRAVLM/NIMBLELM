from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from llm_bench.config import Engine


@dataclass
class RequestResult:
    ok: bool
    e2e_s: float = 0.0
    ttft_s: float | None = None
    decode_s: float | None = None
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    token_source: str = "chunks"
    chunk_gaps_s: list[float] = field(default_factory=list)
    finish_reason: str | None = None
    error: str | None = None
    tpot_s: float | None = None
    decode_tps: float | None = None


async def iter_sse_data(stream: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    async for line in stream:
        line = line.strip()
        if not line or line.startswith(":") or line.startswith("event:"):
            continue
        if line.startswith("data:"):
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                break
            if data:
                yield json.loads(data)


async def stream_chat(
    client: httpx.AsyncClient,
    engine: Engine,
    messages: list[dict[str, str]],
    max_tokens: int = 256,
) -> RequestResult:
    body = {
        "model": engine.model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {}
    if engine.api_key:
        headers["Authorization"] = f"Bearer {engine.api_key}"
    result = RequestResult(ok=False)
    start = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    token_count = 0
    try:
        async with client.stream("POST", f"{engine.base_url}/chat/completions", json=body, headers=headers) as response:
            if response.status_code != 200:
                text = await response.aread()
                result.error = f"HTTP {response.status_code}: {text.decode()}"
                return result
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue
                chunk = json.loads(data)
                if "error" in chunk:
                    result.error = chunk["error"].get("message", str(chunk["error"]))
                    return result
                choices = chunk.get("choices", [])
                for choice in choices:
                    delta = choice.get("delta", {})
                    content = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                    if content:
                        now = time.perf_counter()
                        if first_token_at is None:
                            first_token_at = now
                        else:
                            result.chunk_gaps_s.append(now - last_token_at)
                        last_token_at = now
                        token_count += 1
                if chunk.get("usage"):
                    usage = chunk["usage"]
                    result.output_tokens = usage.get("completion_tokens")
                    result.prompt_tokens = usage.get("prompt_tokens")
                    result.token_source = "usage"
                    result.finish_reason = choices[0].get("finish_reason") if choices else None
            if result.output_tokens is None:
                result.output_tokens = token_count
                result.token_source = "chunks"
            result.ok = token_count > 0 or result.output_tokens is not None
            if not result.ok:
                result.error = "stream finished without any generated tokens"
            result.ttft_s = (first_token_at - start) if first_token_at else None
            result.decode_s = (last_token_at - first_token_at) if (first_token_at and last_token_at) else None
            result.e2e_s = time.perf_counter() - start
            if result.decode_s and result.output_tokens and result.output_tokens > 1:
                result.tpot_s = result.decode_s / (result.output_tokens - 1)
                result.decode_tps = (result.output_tokens - 1) / result.decode_s
            return result
    except httpx.HTTPError as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        return result
