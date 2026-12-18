from __future__ import annotations

from pathlib import Path

from llm_agent.audit import AuditLog
from llm_agent.loop import AgentLoop
from llm_agent.memory.store import MemoryStore, contains_secret
from llm_agent.permissions import PermissionPolicy
from llm_agent.prompting.improver import improve_prompt, should_improve
from llm_agent.tools.filesystem import WorkspaceTools
from llm_agent.types import ToolCall


def test_workspace_blocks_escape(tmp_path: Path) -> None:
    tools = WorkspaceTools(tmp_path)
    (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
    assert tools.read_file("a.txt").ok is True
    try:
        tools.resolve("../outside.txt")
    except ValueError:
        return
    raise AssertionError("escape was not blocked")


def test_permission_blocks_dangerous_command() -> None:
    policy = PermissionPolicy("agent")
    decision = policy.decide("terminal.run", {"command": "rm -rf /tmp/x"})
    assert decision.needs_approval is True
    assert decision.allowed is False


def test_memory_blocks_secrets(tmp_path: Path) -> None:
    assert contains_secret("my api key is sk-123456789") is True
    store = MemoryStore(tmp_path / "memory.jsonl")
    assert store.add("api key sk-123456789") is None
    item = store.add("User likes glassmorphism UI")
    assert item is not None
    assert store.search("glassmorphism")


def test_prompt_improver_keeps_visible_text() -> None:
    prompt = "Explain caching in Python with an example"
    out = improve_prompt(prompt, "balanced")
    assert out["user_visible_prompt"] == prompt
    assert out["internal_optimized_prompt"] != prompt
    assert should_improve("سلام", "balanced") is False


def test_agent_snapshot_and_undo(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("one", encoding="utf-8")
    audit = AuditLog(tmp_path / "audit.jsonl")
    loop = AgentLoop(tmp_path, audit=audit)
    snap = loop.snapshot(["note.txt"])
    result = loop.run_tool(
        ToolCall(name="fs.write_file", arguments={"path": "note.txt", "content": "two"})
    )
    assert result.ok is True
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "two"
    assert loop.undo(snap).ok is True
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "one"
