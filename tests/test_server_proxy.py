import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from nimblelm import server


def _mock_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "m"}]})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            if body.get("stream"):
                lines = [
                    'data: {"choices":[{"delta":{"content":"hi "}}]}',
                    'data: {"choices":[{"delta":{"content":"there"}}]}',
                    "data: [DONE]",
                ]
                return httpx.Response(
                    200, text="\n".join(lines) + "\n", headers={"content-type": "text/event-stream"}
                )
            return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@pytest.fixture(autouse=True)
def patch_client():
    server._client = httpx.AsyncClient(transport=_mock_transport(), base_url="http://mock")
    return
    # no explicit close needed for tests


def test_health():
    with TestClient(server.app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["backend_ok"] is True


def test_models():
    with TestClient(server.app) as c:
        r = c.get("/v1/models")
        assert r.status_code == 200
        assert r.json()["data"][0]["id"] == "m"


def test_chat_non_stream():
    with TestClient(server.app) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "hello"


def test_chat_stream():
    with TestClient(server.app) as c:
        with c.stream(
            "POST",
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        ) as r:
            text = "".join(chunk.decode() for chunk in r.iter_raw())
        assert "hi " in text
        assert "there" in text
