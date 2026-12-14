from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest
import uvicorn
from llm_gateway.app import create_app
from llm_gateway.config import Backend, EngineKind, GatewayConfig


@pytest.mark.asyncio
async def test_disconnect_closes_upstream_over_http() -> None:
    upstream_closed = asyncio.Event()

    class _Stream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            await asyncio.sleep(10)

        async def aclose(self) -> None:
            upstream_closed.set()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_Stream())

    config = GatewayConfig(
        default_backend="primary",
        backends={"primary": Backend(engine=EngineKind.LLAMACPP, base_url="http://primary/v1", model="m")},
    )
    app = create_app(config, transport=httpx.MockTransport(handler))

    uvicorn_config = uvicorn.Config(app, host="127.0.0.1", port=8199, log_level="warning")
    server = uvicorn.Server(uvicorn_config)
    task = asyncio.create_task(server.serve())
    await asyncio.sleep(1.0)
    try:
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8199") as client, client.stream(
            "POST", "/v1/chat/completions", json={"model": "primary", "stream": True}
        ) as response:
            async for _ in response.aiter_bytes():
                break
        await asyncio.wait_for(upstream_closed.wait(), 2.0)
    finally:
        server.should_exit = True
        await task
