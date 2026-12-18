from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

import httpx
import pytest
from llm_bench.testing import FakeServer
from llm_gateway.app import Gateway, create_app
from llm_gateway.config import Backend, EngineKind, GatewayConfig


def make_config(
    *, fallbacks: list[str] | None = None, max_concurrency: int | None = None
) -> GatewayConfig:
    return GatewayConfig(
        default_backend="primary",
        backends={
            "primary": Backend(
                engine=EngineKind.LLAMACPP,
                base_url="http://primary/v1",
                model="m",
                max_concurrency=max_concurrency,
                fallbacks=fallbacks or [],
            ),
            "backup": Backend(engine=EngineKind.LLAMACPP, base_url="http://backup/v1", model="m2"),
        },
    )


def fake_backend(tokens: int = 4) -> FakeServer:
    return FakeServer(tokens=tokens)


@pytest.fixture
async def primary() -> FakeServer:
    return fake_backend()


@pytest.fixture
async def backup() -> FakeServer:
    return fake_backend()


async def test_fallback_on_unreachable_primary() -> None:
    def route(request: httpx.Request) -> httpx.Response:
        if "primary" in str(request.url):
            raise httpx.ConnectError("refused", request=request)
        return FakeServer(tokens=4, host="backup").handler(request)

    app = create_app(make_config(fallbacks=["backup"]), transport=httpx.MockTransport(route))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})

    assert response.status_code == 200
    assert response.headers["x-backend"] == "backup"


async def test_fallback_skips_primary_connect_retry_when_configured() -> None:
    attempts = 0

    def route(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if "primary" in str(request.url):
            attempts += 1
            raise httpx.ConnectError("refused", request=request)
        return FakeServer(tokens=2, host="backup").handler(request)

    app = create_app(make_config(fallbacks=["backup"]), transport=httpx.MockTransport(route))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})

    assert response.status_code == 200
    assert response.headers["x-backend"] == "backup"
    assert attempts == 1


async def test_fallback_header_and_model_reflect_actual_backend() -> None:
    def route(request: httpx.Request) -> httpx.Response:
        if "primary" in str(request.url):
            raise httpx.ConnectError("refused", request=request)
        return FakeServer(tokens=2, host="backup").handler(request)

    app = create_app(make_config(fallbacks=["backup"]), transport=httpx.MockTransport(route))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})

    payloads = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert all(p["model"] == "backup" for p in payloads)


async def test_5xx_primary_falls_back_before_streaming() -> None:
    def route(request: httpx.Request) -> httpx.Response:
        if "primary" in str(request.url) and request.url.path.endswith("/chat/completions"):
            return httpx.Response(503, text="overloaded")
        return FakeServer(tokens=3, host="backup").handler(request)

    app = create_app(make_config(fallbacks=["backup"]), transport=httpx.MockTransport(route))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})

    assert response.status_code == 200
    assert response.headers["x-backend"] == "backup"


async def test_4xx_is_not_retried() -> None:
    def route(request: httpx.Request) -> httpx.Response:
        if "primary" in str(request.url) and request.url.path.endswith("/chat/completions"):
            return httpx.Response(400, text="bad request")
        return FakeServer(tokens=3, host="backup").handler(request)

    app = create_app(make_config(fallbacks=["backup"]), transport=httpx.MockTransport(route))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})

    assert response.status_code == 400


async def test_rejection_when_full_without_fallback() -> None:
    def slow_handler(request: httpx.Request) -> httpx.Response:
        import time

        time.sleep(0.2)
        return FakeServer(tokens=1, host="primary").handler(request)

    app = create_app(make_config(max_concurrency=1), transport=httpx.MockTransport(slow_handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        first = c.post("/v1/chat/completions", json={"model": "primary", "stream": True})
        second = c.post("/v1/chat/completions", json={"model": "primary", "stream": True})
        r1, r2 = await asyncio.gather(first, second)
        assert {r1.status_code, r2.status_code} == {200, 429}
        rejected = r1 if r1.status_code == 429 else r2
        assert rejected.headers.get("retry-after") == "1"


async def test_client_disconnect_closes_upstream() -> None:
    upstream_closed = asyncio.Event()

    class _Stream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            upstream_closed.set()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_Stream())

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    gateway = Gateway(make_config(), client)
    response = await gateway._try_backend(
        "primary", {"model": "primary", "stream": True}, time.perf_counter()
    )
    async for _ in response.body_iterator:
        break
    await response.body_iterator.aclose()
    assert upstream_closed.is_set()
    await client.aclose()


async def test_slot_released_on_stream_error() -> None:
    class _Stream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
            raise httpx.RemoteProtocolError("boom")

        async def aclose(self) -> None:
            pass

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_Stream())

    app = create_app(make_config(max_concurrency=1), transport=httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})
        assert response.status_code == 200
        response2 = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})
        assert response2.status_code == 200
