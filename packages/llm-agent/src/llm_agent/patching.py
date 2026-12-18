"""Minimal readable patches with preview and apply.

Applies unified diffs by hunk line numbers. Falls back to full content when
the caller passes old/new instead of a patch (via ``preview_patch`` diff).
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def make_patch(old: str, new: str, path: str = "file") -> str:
    diff = difflib.unified_diff(
        old.splitlines(), new.splitlines(), fromfile=path, tofile=path, lineterm="", n=3
    )
    return "\n".join(diff)


def _resolve(workspace: Path, rel_path: str) -> Path:
    root = workspace.resolve()
    target = (root / rel_path).resolve()
    if root != target and root not in target.parents:
        raise ValueError("path escapes workspace")
    return target


def preview_patch(
    workspace: Path, rel_path: str, patch: str = "", old: str = "", new: str = ""
) -> dict:
    target = _resolve(workspace, rel_path)
    current = target.read_text(encoding="utf-8") if target.exists() else ""
    if patch:
        return {"diff": patch, "current": current}
    return {"diff": make_patch(current, new or old, rel_path), "current": current}


def apply_patch(workspace: Path, rel_path: str, patch: str) -> dict:
    """Apply a unified diff. Returns {ok, error?} and never writes on failure."""
    if not patch.strip():
        return {"ok": False, "error": "empty patch"}
    target = _resolve(workspace, rel_path)
    current = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
    hunks: list[tuple[int, list[str]]] = []
    old_start: int | None = None
    body: list[str] = []
    for line in patch.splitlines():
        m = _HUNK_RE.match(line)
        if m:
            if old_start is not None:
                hunks.append((old_start, body))
            old_start = int(m.group(1))
            body = []
            continue
        if line.startswith(("---", "+++", "diff ", "index ")):
            continue
        if old_start is not None:
            body.append(line)
    if old_start is not None:
        hunks.append((old_start, body))
    if not hunks:
        return {"ok": False, "error": "no hunks in patch"}
    # Apply bottom-up so earlier line numbers stay valid.
    result = list(current)
    for start1, hunk_body in sorted(hunks, key=lambda h: h[0], reverse=True):
        new_block: list[str] = []
        consumed = 0
        for line in hunk_body:
            if line.startswith("+") and not line.startswith("+++"):
                new_block.append(line[1:])
            elif line.startswith("-") and not line.startswith("---"):
                consumed += 1
            elif line.startswith(" "):
                new_block.append(line[1:])
                consumed += 1
            elif line == "":
                new_block.append("")
                consumed += 1
            else:
                new_block.append(line)
                consumed += 1
        idx = max(start1 - 1, 0)
        result[idx : idx + consumed] = new_block
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(result)
    target.write_text(text + ("\n" if text else ""), encoding="utf-8")
    return {"ok": True, "path": rel_path}
