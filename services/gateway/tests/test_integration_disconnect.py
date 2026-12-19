from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator

import httpx
import pytest
import uvicorn
from llm_gateway.app import create_app
from llm_gateway.config import Backend, EngineKind, GatewayConfig


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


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

    port = _free_port()
    uvicorn_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(uvicorn_config)
    task = asyncio.create_task(server.serve())
    await asyncio.sleep(1.0)
    try:
        # A raw socket closes the TCP connection at once on Windows too. httpx
        # closes its response object but keeps the socket open after an early
        # break on Windows, so the server never sees the disconnect.
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        body = b'{"model":"primary","stream":true}'
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
        )
        await writer.drain()
        seen = b""
        while b'"content":"hi"' not in seen:
            chunk = await asyncio.wait_for(reader.read(1024), 5.0)
            if not chunk:
                break
            seen += chunk
        writer.close()
        await writer.wait_closed()
        await asyncio.wait_for(upstream_closed.wait(), 2.0)
    finally:
        server.should_exit = True
        await task
