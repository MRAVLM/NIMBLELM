"""Permission policy and command risk checks."""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel


class RiskLevel(StrEnum):
    SAFE = "safe"
    WRITE = "write"
    COMMAND = "command"
    DANGEROUS = "dangerous"


class PermissionDecision(BaseModel):
    allowed: bool
    risk: RiskLevel
    reason: str = ""
    needs_approval: bool = False


_DANGEROUS = [
    r"\brm\s+-rf\b",
    r"\brm\s+-[a-z]*r",
    r"\bdel\s+/s\b",
    r"\bformat\b",
    r"\bdiskpart\b",
    r"\bsudo\b",
    r"\bchmod\s+-R\b",
    r"\bchown\s+-R\b",
    r"\bpip\s+install\s+--",
    r"\bnpm\s+install\s+-g\b",
    r"\bcurl\b[^|]*\|\s*(sh|bash)",
    r"\bwget\b[^|]*\|\s*(sh|bash)",
    r"\bgit\s+push\s+--force\b",
    r"\bgit\s+reset\s+--hard\b",
    r"\bRemove-Item\s+-Recurse\b",
    r"\bscutil\b",
]
_WRITE_TOOLS = {
    "fs.write_file",
    "fs.patch_file",
    "fs.create_file",
    "fs.move",
    "fs.copy",
    "code.apply_patch",
    "fs.delete_to_trash",
}


class PermissionPolicy:
    def __init__(self, mode: str = "agent") -> None:
        self.mode = mode

    def decide(self, tool_name: str, arguments: dict) -> PermissionDecision:
        if self.mode in ("ask", "plan"):
            if tool_name in _WRITE_TOOLS or tool_name in ("terminal.run", "code.run_tests"):
                return PermissionDecision(
                    allowed=False,
                    risk=RiskLevel.WRITE,
                    reason=f"{self.mode} mode blocks changes.",
                    needs_approval=True,
                )
            return PermissionDecision(allowed=True, risk=RiskLevel.SAFE)
        risk = (
            self.classify_command(str(arguments.get("command", "")))
            if tool_name == "terminal.run"
            else None
        )
        if tool_name == "terminal.run" and risk is not None:
            if risk == RiskLevel.DANGEROUS:
                return PermissionDecision(
                    allowed=False,
                    risk=risk,
                    reason="Dangerous command needs approval.",
                    needs_approval=True,
                )
            if risk == RiskLevel.COMMAND:
                return PermissionDecision(
                    allowed=True, risk=risk, needs_approval=self.mode != "auto"
                )
            return PermissionDecision(allowed=True, risk=RiskLevel.SAFE)
        if tool_name in _WRITE_TOOLS:
            return PermissionDecision(
                allowed=True, risk=RiskLevel.WRITE, needs_approval=self.mode != "auto"
            )
        return PermissionDecision(allowed=True, risk=RiskLevel.SAFE)

    @staticmethod
    def classify_command(command: str) -> RiskLevel:
        text = command or ""
        lowered = text.lower()
        for pattern in _DANGEROUS:
            if re.search(pattern, lowered):
                return RiskLevel.DANGEROUS
        safe_prefixes = (
            "git status",
            "git diff",
            "git log",
            "ls",
            "pwd",
            "python -m pytest",
            "pytest",
        )
        stripped = text.strip()
        if any(stripped.startswith(p) for p in safe_prefixes):
            return RiskLevel.SAFE
        return RiskLevel.COMMAND
