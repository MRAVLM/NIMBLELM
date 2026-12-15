from __future__ import annotations

import json

import httpx
import pytest
from llm_bench.testing import FakeServer
from llm_gateway.app import create_app
from llm_gateway.config import Backend, EngineKind, GatewayConfig
from llm_gateway.optimize import (
    ResponseCache,
    cache_key,
    context_budget_chars,
    optimize_prompt,
    trim_messages,
    trim_request,
)
from llm_gateway.websearch import parse_results


def make_config() -> GatewayConfig:
    return GatewayConfig(
        default_backend="cpp",
        backends={
            "cpp": Backend(
                engine=EngineKind.LLAMACPP,
                base_url="http://fake/v1",
                model="fake-model",
            )
        },
        cache_ttl_s=60,
    )


def test_trim_keeps_system_and_newest_turn() -> None:
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "new question"},
    ]
    trimmed = trim_messages(messages, max_chars=32)

    assert trimmed[0] == messages[0]
    assert trimmed[-1] == messages[-1]
    assert messages[1] not in trimmed


def test_trim_cuts_a_single_huge_message_and_marks_it() -> None:
    trimmed = trim_messages([{"role": "user", "content": "abcdefghij"}], max_chars=5)

    assert trimmed[0]["content"].startswith("abcde")
    assert "truncated" in trimmed[0]["content"]


def test_trim_request_reports_change() -> None:
    body = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "x" * 50}]}
    changed, flag = trim_request(body, max_chars=20)
    assert flag is True
    assert changed is not body
    same, flag2 = trim_request(body, max_chars=500)
    assert flag2 is False
    assert same is body


def test_cache_key_only_for_deterministic_text() -> None:
    base = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.0}
    assert cache_key(base) is not None
    assert cache_key({**base, "stream": True}) is None
    assert cache_key({**base, "temperature": 0.1}) is None  # seeded low-temp must not reuse
    assert cache_key({**base, "temperature": 0.7}) is None
    image = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}}],
            }
        ],
        "temperature": 0.0,
    }
    assert cache_key(image) is None


def test_response_cache_is_lru_and_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr("llm_gateway.optimize.time.monotonic", lambda: now)
    cache = ResponseCache(ttl_s=10, max_entries=1)
    cache.put("a", {"ok": 1}, "cpp")
    assert cache.get("a") == ({"ok": 1}, "cpp")
    cache.put("b", {"ok": 2}, "cpp")
    assert cache.get("a") is None
    assert cache.get("b") == ({"ok": 2}, "cpp")
    now = 111.0
    assert cache.get("b") is None


def test_prompt_optimizer_adds_language_and_style_rules() -> None:
    result = optimize_prompt("یک جدول از داده‌ها بساز", style="code")

    assert result.language == "fa"
    assert "Persian" in result.prompt
    assert "fenced block" in result.prompt
    assert "Task:" in result.prompt
    assert result.original_chars > 0


def test_prompt_optimizer_rejects_empty() -> None:
    with pytest.raises(ValueError, match="prompt is empty"):
        optimize_prompt("   ")


def test_parse_results_extracts_and_deduplicates() -> None:
    page = """
    <div class="result results_links">
      <a rel="nofollow" class="result__a" href="https://example.com/a">Example A</a>
      <a class="result__snippet">First snippet</a>
    </div>
    <div class="result results_links">
      <a rel="nofollow" class="result__a" href="https://example.com/a">Example A again</a>
      <a class="result__snippet">Duplicate</a>
    </div>
    <div class="result results_links">
      <a class="result__a"
         href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fb">Example B</a>
      <a class="result__snippet">Second snippet</a>
    </div>
    """
    results = parse_results(page, limit=5)

    assert [r["url"] for r in results] == ["https://example.com/a", "https://example.org/b"]
    assert results[0]["title"] == "Example A"
    assert results[0]["snippet"] == "First snippet"


async def test_web_search_endpoint_uses_upstream_html() -> None:
    page = """
    <div class="result results_links">
      <a class="result__a" href="https://example.com/a">Example A</a>
      <a class="result__snippet">A useful snippet.</a>
    </div>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "html.duckduckgo.com":
            return httpx.Response(200, text=page)
        return httpx.Response(404)

    app = create_app(make_config(), transport=httpx.MockTransport(handler))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway"
    ) as client:
        response = await client.get("/v1/web/search", params={"q": "nimblelm", "limit": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "nimblelm"
    assert body["results"][0]["url"] == "https://example.com/a"


async def test_prompt_optimize_endpoint() -> None:
    app = create_app(make_config())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway"
    ) as client:
        response = await client.post(
            "/v1/prompt/optimize", json={"prompt": "Explain caching", "style": "analysis"}
        )
    assert response.status_code == 200
    body = response.json()
    assert "Task:" in body["prompt"]
    assert "conclusion" in body["prompt"].lower()


async def test_keep_alive_options_and_cache_flag_are_forwarded_safely() -> None:
    server = FakeServer(tokens=2)
    config = GatewayConfig(
        default_backend="cpp",
        backends={
            "cpp": Backend(
                engine=EngineKind.OLLAMA,
                base_url="http://fake/v1",
                model="fake-model",
                keep_alive="30m",
                options={"num_ctx": 4096, "num_batch": 256},
            )
        },
    )
    app = create_app(config, transport=server.transport())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "cpp",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "cache": False,
            },
        )

    assert response.status_code == 200
    sent = server.requests[0]
    assert sent["keep_alive"] == "30m"
    # Do not impose one small model's sampling defaults on every model.
    assert sent["options"]["num_ctx"] == 4096
    assert sent["options"]["num_batch"] == 256
    assert "temperature" not in sent["options"]
    assert "temperature" not in sent
    assert "cache" not in sent


async def test_non_streaming_reply_is_cached() -> None:
    server = FakeServer(tokens=3)
    def complete(request: httpx.Request) -> httpx.Response:
        response = server.handler(request)
        if request.url.path.endswith("/chat/completions") and not json.loads(request.content).get("stream"):
            payload = response.json()
            payload["choices"][0]["finish_reason"] = "stop"
            return httpx.Response(200, json=payload)
        return response

    app = create_app(make_config(), transport=httpx.MockTransport(complete))
    body = {
        "model": "cpp",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
        "temperature": 0.0,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway"
    ) as client:
        first = await client.post("/v1/chat/completions", json=body)
        second = await client.post("/v1/chat/completions", json=body)
        stats = await client.get("/v1/cache/stats")
        creative = await client.post(
            "/v1/chat/completions", json={**body, "temperature": 0.8}
        )

    assert first.headers["x-cache"] == "MISS"
    assert second.headers["x-cache"] == "HIT"
    assert second.json()["choices"][0]["message"]["content"] == "tok0 tok1 tok2 "
    assert len(server.requests) == 2  # cached call did not reach the upstream
    assert stats.json()["hits"] == 1
    assert creative.headers["x-cache"] == "BYPASS"


async def test_trimmed_request_sets_header() -> None:
    server = FakeServer(tokens=2)
    config = GatewayConfig(
        default_backend="cpp",
        backends={
            "cpp": Backend(
                engine=EngineKind.LLAMACPP,
                base_url="http://fake/v1",
                model="fake-model",
                context_tokens=300,
            )
        },
    )
    app = create_app(config, transport=server.transport())
    long_body = {
        "model": "cpp",
        "messages": [
            {"role": "user", "content": "A" * 800},
            {"role": "assistant", "content": "B" * 800},
            {"role": "user", "content": "new question"},
        ],
        "stream": True,
        "cache": False,
    }
    short_body = {
        "model": "cpp",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "cache": False,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway"
    ) as client:
        trimmed = await client.post("/v1/chat/completions", json=long_body)
        normal = await client.post("/v1/chat/completions", json=short_body)

    assert trimmed.status_code == 200
    assert trimmed.headers.get("x-context-trimmed") == "1"
    assert normal.status_code == 200
    assert "x-context-trimmed" not in normal.headers


def test_context_budget_uses_the_smaller_limit() -> None:
    # No limit anywhere: trimming stays off.
    assert context_budget_chars(0, 0) == 0
    # Only the config cap applies.
    assert context_budget_chars(9000, 0) == 9000
    # Only the model window applies: (4096 - 128 tokens reserved) * 2 chars.
    assert context_budget_chars(0, 4096, 128) == 7936
    # Both apply: the smaller one wins.
    assert context_budget_chars(9000, 4096, 128) == 7936
    # A missing or nonsense max_tokens falls back to the default reserve.
    assert context_budget_chars(0, 4096) == 7680
    assert context_budget_chars(0, 4096, "many") == 7680


def test_long_history_is_trimmed_to_the_backend_window() -> None:
    body = {
        "messages": [
            {"role": "system", "content": "S" * 100},
            {"role": "user", "content": "A" * 4000},
            {"role": "assistant", "content": "B" * 4000},
            {"role": "user", "content": "C" * 4000},
        ]
    }
    budget = context_budget_chars(0, 4096, 128)
    trimmed, changed = trim_request(body, budget)

    assert changed is True
    assert trimmed["messages"][0]["content"] == "S" * 100  # the system text survives
    assert trimmed["messages"][-1]["content"].startswith("C" * 100)  # newest turn kept
    kept = sum(len(m["content"]) for m in trimmed["messages"][1:])
    assert kept <= budget
