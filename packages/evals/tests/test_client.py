from __future__ import annotations

import httpx
import pytest
from llm_evals.client import complete, ChatError
from llm_evals.testing import Scripted, ScriptedServer

REQUEST = {"messages": [{"role": "user", "content": "hi"}], "model": "m"}


@pytest.mark.asyncio
async def test_success(backend: Backend, options: RequestOptions) -> None:
    server = ScriptedServer(lambda _: Scripted(content="hello", reasoning="think"))
    async with server.client() as client:
        reply = await complete(client, backend, REQUEST, options)
    assert (reply.content, reply.reasoning) == ("hello", "think")
    assert reply.finish_reason == "stop"
    assert reply.latency_ms >= 0


@pytest.mark.asyncio
async def test_retries_transient_failures(backend: Backend, options: RequestOptions) -> None:
    state = {"n": 0}

    def script(_: dict) -> Scripted:
        state["n"] += 1
        if state["n"] == 1:
            raise httpx.ConnectError("boom", request=httpx.Request("POST", "http://x"))
        return Scripted(content="ok")

    server = ScriptedServer(script)
    server.connect_failures = 1
    async with server.client() as client:
        reply = await complete(client, backend, REQUEST, options)
    assert reply.content == "ok"
    assert state["n"] == 2


@pytest.mark.asyncio
async def test_retries_rate_limits(backend: Backend, options: RequestOptions) -> None:
    state = {"n": 0}

    def script(_: dict) -> Scripted:
        state["n"] += 1
        if state["n"] == 1:
            return Scripted(status=429)
        return Scripted(content="ok")

    server = ScriptedServer(script)
    async with server.client() as client:
        reply = await complete(client, backend, REQUEST, options)
    assert reply.content == "ok"
