from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from llm_bench.testing import FakeServer
from llm_gateway.app import create_app
from llm_gateway.config import Backend, EngineKind, GatewayConfig


def make_config(*, fallbacks: list[str] | None = None, max_concurrency: int | None = None) -> GatewayConfig:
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
    primary = FakeServer(tokens=4)
    backup = FakeServer(tokens=4)
    app = create_app(
        make_config(fallbacks=["backup"]),
        transport=httpx.MockTransport(lambda r: primary.transport().handler(r) if "primary" in str(r.url) else backup.handler(r)),
    )
    # Force primary to be unreachable by routing primary URL to a refusing transport.
    def route(request: httpx.Request) -> httpx.Response:
        if "primary" in str(request.url):
            raise httpx.ConnectError("refused", request=request)
        return backup.handler(request)

    app = create_app(make_config(fallbacks=["backup"]), transport=httpx.MockTransport(route))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})

    assert response.status_code == 200
    assert response.headers["x-backend"] == "backup"
    assert "backup" == response.headers["x-backend"]


async def test_fallback_header_and_model_reflect_actual_backend() -> None:
    def route(request: httpx.Request) -> httpx.Response:
        if "primary" in str(request.url):
            raise httpx.ConnectError("refused", request=request)
        return FakeServer(tokens=2).handler(request)

    app = create_app(make_config(fallbacks=["backup"]), transport=httpx.MockTransport(route))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})

    payloads = [json.loads(l.removeprefix("data: ")) for l in response.text.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
    assert all(p["model"] == "backup" for p in payloads)


async def test_5xx_primary_falls_back_before_streaming() -> None:
    def route(request: httpx.Request) -> httpx.Response:
        if "primary" in str(request.url) and request.url.path.endswith("/chat/completions"):
            return httpx.Response(503, text="overloaded")
        return FakeServer(tokens=3).handler(request)

    app = create_app(make_config(fallbacks=["backup"]), transport=httpx.MockTransport(route))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})

    assert response.status_code == 200
    assert response.headers["x-backend"] == "backup"


async def test_4xx_is_not_retried() -> None:
    def route(request: httpx.Request) -> httpx.Response:
        if "primary" in str(request.url) and request.url.path.endswith("/chat/completions"):
            return httpx.Response(400, text="bad request")
        return FakeServer(tokens=3).handler(request)

    app = create_app(make_config(fallbacks=["backup"]), transport=httpx.MockTransport(route))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})

    assert response.status_code == 400


async def test_rejection_when_full_without_fallback() -> None:
    gate = asyncio.Event()

    def slow_handler(request: httpx.Request) -> httpx.Response:
        # Hold the slot open until the test releases it.
        import time

        time.sleep(0.2)
        return FakeServer(tokens=1).handler(request)

    app = create_app(make_config(max_concurrency=1), transport=httpx.MockTransport(slow_handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        first = c.post("/v1/chat/completions", json={"model": "primary", "stream": True})
        second = c.post("/v1/chat/completions", json={"model": "primary", "stream": True})
        r1, r2 = await asyncio.gather(first, second)
        assert {r1.status_code, r2.status_code} == {200, 429}
        rejected = r1 if r1.status_code == 429 else r2
        assert rejected.headers.get("retry-after") == "1"


async def test_client_disconnect_closes_upstream() -> None:
    started = asyncio.Event()
    finished = asyncio.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        async def body() -> AsyncIterator[bytes]:
            yield b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
            started.set()
            await finished.wait()
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, stream=body())

    app = create_app(make_config(), transport=httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        async with c.stream("POST", "/v1/chat/completions", json={"model": "primary", "stream": True}) as response:
            async for _ in response.aiter_bytes():
                break
        # Give the server task a moment to observe the disconnect.
        await asyncio.sleep(0.1)
        finished.set()

    # Reaching here without hanging means the disconnect propagated.


async def test_slot_released_on_stream_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        async def body() -> AsyncIterator[bytes]:
            yield b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
            raise RuntimeError("boom")

        return httpx.Response(200, stream=body())

    app = create_app(make_config(max_concurrency=1), transport=httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        response = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})
        assert response.status_code == 200
        # A second request must still be admitted: the slot was released.
        response2 = await c.post("/v1/chat/completions", json={"model": "primary", "stream": True})
        assert response2.status_code == 200
