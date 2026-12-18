"""Small safe terminal runner. No shell string is trusted.

On Windows this helps no shell at all: the python interpreter is used for
``python ...`` commands, and an explicit shell is never invoked.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from llm_agent.types import ToolResult

_CHAIN_RE = re.compile(r"[;|&]")


def _split_windows(command: str) -> list[str]:
    # shlex with posix=False keeps quotes; posix=True is safer for python args.
    try:
        return shlex.split(command, posix=False)
    except ValueError:
        return shlex.split(command)


def run_terminal(command: str, cwd: Path, timeout_s: int = 60) -> ToolResult:
    if _CHAIN_RE.search(command or ""):
        return ToolResult(ok=False, error="command chaining is not allowed")
    try:
        parts = shlex.split(command, posix=sys.platform != "win32")
    except ValueError as exc:
        return ToolResult(ok=False, error=f"bad command: {exc}")
    if not parts:
        return ToolResult(ok=False, error="empty command")
    parts = [p.strip('"') if sys.platform == "win32" else p for p in parts]
    if parts[0].lower() in ("python", "python3", "py"):
        parts[0] = sys.executable
    env = {k: v for k, v in os.environ.items() if k.lower() not in {"nimblelm_token"}}
    try:
        proc = subprocess.run(
            parts,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        return ToolResult(ok=False, error="timeout", output=out[:8000])
    except OSError as exc:
        return ToolResult(ok=False, error=str(exc))
    output = (proc.stdout or "")[:8000]
    if proc.stderr:
        output = (output + "\n" + proc.stderr[:2000])[:10000]
    return ToolResult(ok=proc.returncode == 0, output=output, data={"exit_code": proc.returncode})
