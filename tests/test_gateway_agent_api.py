from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "gateway" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages" / "llm-agent" / "src"))

from fastapi.testclient import TestClient
from llm_gateway.app import create_app
from llm_gateway.config import GatewayConfig


def _client(tmp_path: Path) -> TestClient:
    config = GatewayConfig.model_validate(
        {
            "backends": {
                "fake": {
                    "engine": "openai",
                    "base_url": "http://127.0.0.1:11434/v1",
                    "model": "fake",
                }
            },
            "workspace_dir": str(tmp_path),
            "agent_mode": "agent",
        }
    )
    app = create_app(config, ui_dir=tmp_path / "ui")
    return TestClient(app)


def test_prompt_improve_route(tmp_path: Path) -> None:
    client = _client(tmp_path)
    response = client.post(
        "/v1/prompt/improve", json={"prompt": "Explain caching in Python", "mode": "balanced"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["user_visible_prompt"] == "Explain caching in Python"
    assert data["changed"] is True


def test_memory_blocks_secret(tmp_path: Path) -> None:
    client = _client(tmp_path)
    ok = client.post("/v1/memory", json={"text": "User likes glass UI"})
    assert ok.status_code == 201
    blocked = client.post("/v1/memory", json={"text": "api key sk-123456789"})
    assert blocked.status_code == 400


def test_agent_task_and_tool(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    client = _client(tmp_path)
    created = client.post("/v1/agent/tasks", json={"task": "Read note.txt"})
    assert created.status_code == 201
    task_id = created.json()["id"]
    result = client.post(
        f"/v1/agent/tasks/{task_id}/tools",
        json={"name": "fs.read_file", "arguments": {"path": "note.txt"}},
    )
    assert result.status_code == 200
    assert result.json()["ok"] is True
    assert "hello" in result.json()["output"]


def test_tools_and_skills_routes(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert "fs.read_file" in client.get("/v1/tools").json()["tools"]
    skills = client.get("/v1/skills")
    assert skills.status_code == 200
    assert isinstance(skills.json()["skills"], list)


def test_settings_are_saved_to_disk(tmp_path: Path) -> None:
    client = _client(tmp_path)
    patched = client.patch("/v1/settings", json={"prompt_improver_mode": "persian_clarity"})
    assert patched.status_code == 200
    assert patched.json()["settings"]["prompt_improver_mode"] == "persian_clarity"
    saved = tmp_path / ".nimblelm" / "settings.json"
    assert saved.exists()
    # A new app instance reads the same file back.
    again = _client(tmp_path).get("/v1/settings").json()["settings"]
    assert again["prompt_improver_mode"] == "persian_clarity"


def test_extract_route_and_traversal(tmp_path: Path) -> None:
    (tmp_path / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    client = _client(tmp_path)
    ok = client.post("/v1/files/extract", json={"path": "data.csv"})
    assert ok.status_code == 200
    assert ok.json()["kind"] == "csv"
    assert "1,2" in ok.json()["text"]
    bad = client.post("/v1/files/extract", json={"path": "../outside.txt"})
    assert bad.status_code == 400


def test_upload_route_extracts(tmp_path: Path) -> None:
    client = _client(tmp_path)
    response = client.post(
        "/v1/files",
        files={"file": ("note.md", b"# Hello\n\nWorld", "text/markdown")},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["kind"] == "markdown"
    assert "World" in body["text"]
    assert body["stored"].startswith(".nimblelm")


def test_audio_route_is_clear_when_backend_missing(tmp_path: Path) -> None:
    client = _client(tmp_path)
    response = client.post(
        "/v1/audio/transcribe",
        files={"file": ("voice.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
    )
    # Either a local backend answered, or the route explains what to install.
    assert response.status_code in (200, 501)
    if response.status_code == 501:
        assert "whisper" in response.json()["error"]["message"].lower()
