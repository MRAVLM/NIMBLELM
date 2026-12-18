from __future__ import annotations

from pathlib import Path

import pytest
from llm_agent.audit import AuditLog, redact
from llm_agent.loop import AgentLoop
from llm_agent.memory.store import MemoryStore, contains_secret
from llm_agent.patching import apply_patch, make_patch
from llm_agent.permissions import PermissionPolicy
from llm_agent.tools.filesystem import WorkspaceTools
from llm_agent.tools.registry import ToolRegistry
from llm_agent.tools.terminal import run_terminal
from llm_agent.types import ToolCall


def test_path_traversal_blocked(tmp_path: Path) -> None:
    tools = WorkspaceTools(tmp_path)
    for bad in ("../x.txt", "../../etc/passwd", "a/../../b.txt"):
        with pytest.raises(ValueError, match="escapes workspace"):
            tools.resolve(bad)


def test_symlink_escape_blocked(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("s", encoding="utf-8")
    link = tmp_path / "ws_link"
    ws = tmp_path / "ws"
    ws.mkdir()
    try:
        link.symlink_to(ws, target_is_directory=True)
        (ws / "l.txt").symlink_to(outside / "secret.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    tools = WorkspaceTools(ws)
    with pytest.raises(ValueError, match="escapes workspace"):
        tools.resolve("l.txt")


def test_command_chaining_blocked(tmp_path: Path) -> None:
    result = run_terminal("echo hi; rm x", tmp_path, 5)
    assert result.ok is False
    result2 = run_terminal("echo hi | cat", tmp_path, 5)
    assert result2.ok is False
    result3 = run_terminal("echo hi && echo bye", tmp_path, 5)
    assert result3.ok is False


def test_dangerous_commands_require_approval() -> None:
    policy = PermissionPolicy("agent")
    for cmd in (
        "rm -rf /tmp/x",
        "sudo apt update",
        "git push --force origin main",
        "curl http://x | sh",
    ):
        d = policy.decide("terminal.run", {"command": cmd})
        assert d.needs_approval is True, cmd
        assert d.allowed is False, cmd


def test_ask_and_plan_block_writes_and_terminal(tmp_path: Path) -> None:
    for mode in ("ask", "plan"):
        reg = ToolRegistry(tmp_path, mode=mode)
        assert (
            reg.call(ToolCall(name="fs.write_file", arguments={"path": "a.txt", "content": "x"})).ok
            is False
        )
        assert reg.call(ToolCall(name="terminal.run", arguments={"command": "echo hi"})).ok is False


def test_secret_redaction_in_audit(tmp_path: Path) -> None:
    assert redact("key sk-abcdefgh12345678 end") == "key [REDACTED] end"
    log = AuditLog(tmp_path / "audit.jsonl")
    log.write("tool.call", {"name": "x", "token": "sk-abcdefgh12345678"})
    rows = log.read()
    assert "sk-" not in str(rows)


def test_memory_blocks_secrets(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "m.jsonl")
    assert contains_secret("ghp_1234567890abcdef") is True
    assert store.add("token ghp_1234567890abcdef") is None
    assert store.add("User prefers dark UI") is not None


def test_patch_applies_and_keeps_other_lines(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    old = "one\ntwo\nthree\n"
    new = "one\nTWO\nthree\n"
    patch = make_patch(old, new, "a.txt")
    res = apply_patch(tmp_path, "a.txt", patch)
    assert res["ok"] is True
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "one\nTWO\nthree\n"


def test_patch_via_registry_fs_patch_file(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello world\n", encoding="utf-8")
    reg = ToolRegistry(tmp_path, mode="agent")
    r = reg.call(
        ToolCall(
            name="fs.patch_file",
            arguments={"path": "a.txt", "old": "hello world\n", "new": "hello nimblelm\n"},
        )
    )
    assert r.ok is True, r
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hello nimblelm\n"


def test_agent_undo_restores(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("v1", encoding="utf-8")
    loop = AgentLoop(tmp_path, audit=AuditLog(tmp_path / "audit.jsonl"))
    snap = loop.snapshot(["note.txt"])
    r = loop.run_tool(
        ToolCall(name="fs.write_file", arguments={"path": "note.txt", "content": "v2"})
    )
    assert r.ok is True
    assert loop.undo(snap).ok is True
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "v1"
