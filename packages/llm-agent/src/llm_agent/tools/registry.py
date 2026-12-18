"""Tool registry. Every tool goes through the permission policy."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llm_agent.audit import AuditLog
from llm_agent.patching import apply_patch, preview_patch
from llm_agent.permissions import PermissionPolicy
from llm_agent.tools.filesystem import WorkspaceTools
from llm_agent.tools.terminal import run_terminal
from llm_agent.types import ToolCall, ToolResult


class ToolRegistry:
    def __init__(
        self, workspace: Path, *, mode: str = "agent", audit: AuditLog | None = None
    ) -> None:
        self.workspace = workspace
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.fs = WorkspaceTools(workspace)
        self.policy = PermissionPolicy(mode)
        self.audit = audit
        self._handlers: dict[str, Callable[..., ToolResult]] = {
            "fs.list_dir": lambda a: self.fs.list_dir(a.get("path", ".")),
            "fs.read_file": lambda a: self.fs.read_file(
                a["path"], int(a.get("start", 1)), int(a.get("limit", 400))
            ),
            "fs.read_file_range": lambda a: self.fs.read_file(
                a["path"], int(a.get("start", 1)), int(a.get("limit", 400))
            ),
            "fs.search_text": lambda a: self.fs.search_text(a["query"], a.get("path", ".")),
            "fs.search_files": lambda a: self.fs.search_files(a["pattern"], a.get("path", ".")),
            "fs.write_file": lambda a: self.fs.write_file(a["path"], a.get("content", "")),
            "fs.create_file": lambda a: self.fs.create_file(a["path"], a.get("content", "")),
            "fs.move": lambda a: self.fs.move(a["src"], a["dst"]),
            "fs.copy": lambda a: self.fs.copy(a["src"], a["dst"]),
            "fs.delete_to_trash": lambda a: self.fs.delete_to_trash(a["path"]),
            "fs.patch_file": lambda a: self._patch(a),
            "code.apply_patch": lambda a: self._patch(a),
            "code.syntax_check": lambda a: self._syntax_check(a),
            "code.run_tests": lambda a: run_terminal(
                str(a.get("command") or f"{sys.executable} -m pytest -q"),
                self.workspace,
                int(a.get("timeout_s", 120)),
            ),
            "terminal.run": lambda a: run_terminal(
                a["command"], self.workspace, int(a.get("timeout_s", 60))
            ),
            "git.status": lambda a: run_terminal("git status --porcelain", self.workspace, 30),
            "git.diff": lambda a: run_terminal("git diff", self.workspace, 30),
        }

    def _patch(self, a: dict[str, Any]) -> ToolResult:
        path = a["path"]
        preview = preview_patch(
            self.workspace, path, a.get("patch", ""), a.get("old", ""), a.get("new", "")
        )
        res = apply_patch(self.workspace, path, preview.get("diff", ""))
        if not res.get("ok"):
            return ToolResult(
                ok=False,
                error=str(res.get("error", "patch failed")),
                data={"diff": preview.get("diff", "")},
            )
        return ToolResult(ok=True, output=f"patched {path}", data={"diff": preview.get("diff", "")})

    def _syntax_check(self, a: dict[str, Any]) -> ToolResult:
        path = a["path"]
        target = self.fs.resolve(path)
        if target.suffix.lower() == ".py":
            try:
                compile(target.read_text(encoding="utf-8"), str(target), "exec")
            except SyntaxError as exc:
                return ToolResult(ok=False, error=str(exc))
            return ToolResult(ok=True, output="syntax ok")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "py_compile", str(target)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except OSError as exc:
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(ok=proc.returncode == 0, output=(proc.stdout + proc.stderr)[:4000])

    def list_tools(self) -> list[str]:
        return sorted(self._handlers)

    def call(self, call: ToolCall) -> ToolResult:
        if call.name not in self._handlers:
            return ToolResult(ok=False, name=call.name, error=f"unknown tool {call.name}")
        decision = self.policy.decide(call.name, call.arguments)
        if self.audit:
            self.audit.write(
                "tool.call",
                {"name": call.name, "risk": decision.risk.value, "allowed": decision.allowed},
            )
        if not decision.allowed:
            return ToolResult(
                ok=False,
                name=call.name,
                error=decision.reason or "permission denied",
                data={"needs_approval": decision.needs_approval, "risk": decision.risk.value},
            )
        try:
            result = self._handlers[call.name](call.arguments)
        except Exception as exc:
            return ToolResult(ok=False, name=call.name, error=str(exc))
        result.name = call.name
        result.call_id = call.call_id
        if self.audit:
            self.audit.write("tool.result", {"name": call.name, "ok": result.ok})
        return result
