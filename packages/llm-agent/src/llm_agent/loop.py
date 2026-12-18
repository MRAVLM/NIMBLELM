"""Small agent loop with events and undo snapshots."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from llm_agent.audit import AuditLog
from llm_agent.tools.registry import ToolRegistry
from llm_agent.types import ToolCall, ToolResult


class AgentLoop:
    def __init__(
        self, workspace: Path, *, mode: str = "agent", audit: AuditLog | None = None
    ) -> None:
        self.workspace = workspace.resolve()
        self.mode = mode
        self.audit = audit
        self.registry = ToolRegistry(self.workspace, mode=mode, audit=audit)
        self.events: list[dict] = []

    def _event(self, step: str, status: str, detail: str = "") -> None:
        self.events.append({"step": step, "status": status, "detail": detail})

    def snapshot(self, paths: list[str]) -> str:
        snap_id = uuid.uuid4().hex[:12]
        dest = self.workspace / ".nimblelm-snapshots" / snap_id
        dest.mkdir(parents=True, exist_ok=True)
        for rel in paths:
            src = self.registry.fs.resolve(rel)
            if src.is_file():
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
        return snap_id

    def undo(self, snap_id: str) -> ToolResult:
        src_root = self.workspace / ".nimblelm-snapshots" / snap_id
        if not src_root.exists():
            return ToolResult(ok=False, error="snapshot not found")
        changed: list[str] = []
        for src in src_root.rglob("*"):
            if src.is_file():
                rel = str(src.relative_to(src_root))
                target = self.registry.fs.resolve(rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
                changed.append(rel)
        return ToolResult(ok=True, output="undo complete", data={"changed": changed})

    def run_tool(self, call: ToolCall) -> ToolResult:
        self._event(call.name, "running")
        result = self.registry.call(call)
        self._event(call.name, "completed" if result.ok else "failed", result.error)
        return result
