from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from llm_gateway.app import Gateway, create_app
from llm_gateway.config import Backend, EngineKind, GatewayConfig
from llm_gateway.normalize import apply_sampling, normalize_payload
from llm_gateway.ollama import CompletionAdapter, to_native


def config() -> GatewayConfig:
    return GatewayConfig(default_backend="local", max_context_chars=0, backends={
        "local": Backend(engine=EngineKind.OLLAMA, base_url="http://ollama/v1", model="any-model",
                         ollama_native=True, keep_alive="5m", options={"num_ctx": 8192, "num_batch": 256}),
    })


@pytest.mark.parametrize("stream", [True, False])
async def test_native_runtime_sampling_usage_and_thinking(stream: bool) -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        sent.append(body)
        data = {"model": "any-model",
                "message": {"role": "assistant", "content": "سلام 中文 русский", "thinking": "check"},
                "done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 3}
        if stream:
            return httpx.Response(200, content=json.dumps(data).encode() + b"\n",
                                  headers={"content-type": "application/x-ndjson"})
        return httpx.Response(200, json=data)

    app = create_app(config(), transport=httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
        response = await client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "translate"}], "stream": stream,
            "temperature": 0.9, "top_p": 0.97, "max_tokens": 123, "reasoning_effort": "none",
            "options": {"num_batch": 128}, "stream_options": {"include_usage": True},
        })
    assert response.status_code == 200
    assert sent[0]["options"]["num_ctx"] == 8192
    assert sent[0]["options"]["num_batch"] == 128
    assert sent[0]["options"]["temperature"] == 0.9  # no hidden clamp
    assert sent[0]["options"]["top_p"] == 0.97
    assert sent[0]["options"]["num_predict"] == 123
    assert sent[0]["think"] is False
    assert sent[0]["keep_alive"] == "5m"
    payload = json.loads(response.text.split("data: ")[1].split("\n")[0]) if stream else response.json()
    part = payload["choices"][0]["delta" if stream else "message"]
    assert part["content"] == "سلام 中文 русский"
    assert part["reasoning_content"] == "check"
    if stream:
        chunks = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        assert chunks[-1]["usage"]["total_tokens"] == 10
        assert chunks[-1]["choices"] == []
    else:
        assert payload["usage"]["total_tokens"] == 10


def test_sampling_preserves_model_defaults_and_explicit_client_values() -> None:
    for engine in EngineKind:
        assert apply_sampling({"messages": []}, {}, engine) == {"messages": []}
        result = apply_sampling({"temperature": 1.2, "tools": [{}]}, {"temperature": 0.3}, engine)
        assert result["temperature"] == 1.2


def test_normalization_is_not_destructive() -> None:
    content = "Translate: 你好, Москва, فارسی"
    payload = {"choices": [{"message": {"content": content}}]}
    assert normalize_payload(payload, "m")["choices"][0]["message"]["content"] == content


def test_native_images_json_and_tool_round_trip() -> None:
    native = to_native({"model": "m", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "describe"},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Tehran"}'}}]},
        {"role": "tool", "tool_call_id": "call1", "content": "sunny"}],
        "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}})
    assert native["messages"][0]["images"] == ["YWJj"]
    assert native["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"city": "Tehran"}
    assert native["messages"][2]["tool_name"] == "weather"
    assert native["format"] == {"type": "object"}
    adapter = CompletionAdapter("m")
    output = adapter.payload({
        "message": {"tool_calls": [{"function": {"name": "weather", "arguments": {"city": "Tehran"}}}]},
        "done": True, "done_reason": "stop",
    }, streaming=False)
    assert output["choices"][0]["finish_reason"] == "tool_calls"
    assert json.loads(output["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Tehran"}


@pytest.mark.parametrize("field", [{"tool_choice": "required"}, {"n": 2}, {"logit_bias": {"12": 5}}])
def test_unsupported_fields_do_not_silently_degrade_quality(field: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"does not support|supports only"):
        to_native({"model": "m", "messages": [], **field})


async def test_incomplete_native_answers_are_not_cached() -> None:
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json={"message": {"content": "unfinished"}, "done": True, "done_reason": "length"})

    app = create_app(config(), transport=httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
        for _ in range(2):
            await client.post("/v1/chat/completions", json={"temperature": 0, "messages": []})
    assert requests == 2


async def test_native_stream_error_releases_admission_and_does_not_claim_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"error":"context overflow"}\n')

    cfg = config()
    cfg.backends["local"].max_concurrency = 1
    app = create_app(cfg, transport=httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
        for _ in range(2):
            response = await client.post("/v1/chat/completions", json={"messages": [], "stream": True})
            assert "upstream_error" in response.text
            assert "[DONE]" not in response.text


async def test_native_premature_eof_is_not_success() -> None:
    app = create_app(config(), transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=b'{"message":{"content":"partial"}}\n'),
    ))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
        response = await client.post("/v1/chat/completions", json={"messages": [], "stream": True})
    assert "completion marker" in response.text
    assert "[DONE]" not in response.text


async def test_native_agent_uses_the_same_runtime_adapter() -> None:
    from llm_gateway.agent_runner import _chat

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body["options"]["num_ctx"] == 8192
        assert body["options"]["temperature"] == 0.2
        assert body["truncate"] is False
        return httpx.Response(200, json={"message": {"content": "ready"}, "done": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        message = await _chat(client, config().backends["local"], [])
    assert message["content"] == "ready"


def test_local_config_does_not_change_reasoning_or_sampling() -> None:
    from pathlib import Path

    cfg = GatewayConfig.load(Path(__file__).resolve().parents[3] / "configs" / "gateway-local.yaml")
    assert cfg.max_context_chars == 0
    assert cfg.backends["local"].ollama_native
    # Failover must keep the same weights/quality; local only falls back to optimized.
    assert cfg.backends["local"].fallbacks == ["optimized"]
    assert cfg.backends["optimized"].model == cfg.backends["local"].model
    assert "temperature" not in cfg.backends["local"].options


async def test_native_disconnect_closes_upstream_and_releases_slot() -> None:
    closed = asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"message":{"content":"hello"},"done":false}\n'
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            closed.set()

    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Stream()))
    cfg = config()
    cfg.backends["local"].max_concurrency = 1
    async with httpx.AsyncClient(transport=transport) as client:
        gateway = Gateway(cfg, client)
        response = await gateway._try_backend("local", {"stream": True}, time.perf_counter())
        async for _ in response.body_iterator:
            break
        await response.body_iterator.aclose()
        assert closed.is_set()
        slot = await gateway.admissions["local"].acquire()
        assert slot is not None
        slot.release()


async def test_native_warmup_loads_without_expensive_reasoning_generation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body["messages"] == []
        assert body["options"]["num_ctx"] == 8192
        assert body["stream"] is False
        return httpx.Response(200, json={"done": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await Gateway(config(), client).warmup("local")


async def test_native_context_overflow_is_an_explicit_openai_error() -> None:
    app = create_app(config(), transport=httpx.MockTransport(
        lambda request: httpx.Response(400, json={"error": "prompt exceeds context length"}),
    ))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
        response = await client.post("/v1/chat/completions", json={"messages": [], "stream": False})
    assert response.status_code == 400
    # A context overflow gets its own type, so a client can offer "start a new chat"
    # instead of showing the engine's raw JSON.
    assert response.json()["error"]["type"] == "context_overflow"
    assert "context" in response.json()["error"]["message"]
