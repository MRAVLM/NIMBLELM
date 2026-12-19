from __future__ import annotations

from pathlib import Path

import httpx
from llm_bench.testing import FakeServer
from llm_gateway.__main__ import build_parser, build_server_config
from llm_gateway.app import create_app
from llm_gateway.config import Backend, EngineKind, GatewayConfig


def make_config() -> GatewayConfig:
    return GatewayConfig(
        default_backend="cpp",
        backends={
            "cpp": Backend(
                engine=EngineKind.LLAMACPP, base_url="http://fake/v1", model="fake-model"
            )
        },
    )


def test_server_defaults_are_tuned_for_a_proxy() -> None:
    config = build_server_config(create_app(make_config()), build_parser().parse_args([]))

    assert config.host == "127.0.0.1"
    assert config.port == 8000
    assert config.server_header is False
    assert config.proxy_headers is True
    assert config.timeout_keep_alive == 30.0
    assert config.backlog == 2048
    assert config.limit_concurrency is None
    assert config.timeout_graceful_shutdown == 30.0


def test_server_flags_are_applied() -> None:
    args = build_parser().parse_args(
        [
            "--port",
            "9100",
            "--keep-alive",
            "65",
            "--backlog",
            "512",
            "--limit-concurrency",
            "64",
            "--shutdown-timeout",
            "10",
            "--forwarded-allow-ips",
            "10.0.0.1",
        ]
    )
    config = build_server_config(create_app(make_config()), args)

    assert config.port == 9100
    assert config.timeout_keep_alive == 65.0
    assert config.backlog == 512
    assert config.limit_concurrency == 64
    assert config.timeout_graceful_shutdown == 10.0
    assert config.forwarded_allow_ips == "10.0.0.1"


async def test_large_ui_response_is_gzipped(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>chat</h1>" + "x" * 5000)
    app = create_app(make_config(), transport=FakeServer(tokens=2).transport(), ui_dir=tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway"
    ) as client:
        response = await client.get("/", headers={"Accept-Encoding": "gzip"})

    assert response.status_code == 200
    assert response.headers.get("content-encoding") == "gzip"
    # The header carries the compressed size; httpx decodes the body for .text.
    assert int(response.headers["content-length"]) < 1000
    assert response.text.startswith("<h1>chat</h1>")


async def test_sse_stream_is_never_gzipped() -> None:
    server = FakeServer(tokens=64)
    app = create_app(make_config(), transport=server.transport())
    body = {"model": "cpp", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway"
    ) as client:
        response = await client.post(
            "/v1/chat/completions", json=body, headers={"Accept-Encoding": "gzip"}
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "content-encoding" not in response.headers
    assert "data: [DONE]" in response.text
