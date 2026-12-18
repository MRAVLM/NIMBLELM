"""Workspace-bound filesystem tools."""

from __future__ import annotations

import fnmatch
import shutil
from pathlib import Path

from llm_agent.types import ToolResult


class WorkspaceTools:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def resolve(self, rel_path: str) -> Path:
        target = (self.root / rel_path).resolve()
        if self.root != target and self.root not in target.parents:
            raise ValueError("path escapes workspace")
        return target

    def list_dir(self, rel_path: str = ".") -> ToolResult:
        path = self.resolve(rel_path)
        if not path.is_dir():
            return ToolResult(ok=False, error="not a directory")
        items = []
        for child in sorted(path.iterdir(), key=lambda p: p.name.lower()):
            items.append(
                {
                    "name": child.name,
                    "is_dir": child.is_dir(),
                    "size": child.stat().st_size if child.is_file() else 0,
                }
            )
        return ToolResult(output="\n".join(i["name"] for i in items), data={"items": items})

    def read_file(self, rel_path: str, start: int = 1, limit: int = 400) -> ToolResult:
        path = self.resolve(rel_path)
        if not path.is_file():
            return ToolResult(ok=False, error="file not found")
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = max(1, start)
        end = min(len(lines), start + max(1, limit) - 1)
        chunk = "\n".join(lines[start - 1 : end])
        return ToolResult(output=chunk, data={"path": str(path), "lines": [start, end]})

    def search_text(self, query: str, rel_path: str = ".") -> ToolResult:
        root = self.resolve(rel_path)
        hits: list[str] = []
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() in {
                ".png",
                ".jpg",
                ".gguf",
                ".so",
                ".pyc",
            }:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if query in line:
                    hits.append(f"{path.relative_to(self.root)}:{number}: {line.strip()[:200]}")
                    if len(hits) >= 100:
                        break
            if len(hits) >= 100:
                break
        return ToolResult(output="\n".join(hits), data={"hits": hits})

    def search_files(self, pattern: str, rel_path: str = ".") -> ToolResult:
        root = self.resolve(rel_path)
        matches = [
            str(p.relative_to(self.root))
            for p in root.rglob("*")
            if p.is_file() and fnmatch.fnmatch(p.name, pattern)
        ]
        return ToolResult(output="\n".join(matches[:200]), data={"matches": matches[:200]})

    def write_file(self, rel_path: str, content: str) -> ToolResult:
        path = self.resolve(rel_path)
        if path.is_dir():
            return ToolResult(
                ok=False,
                error=f"{rel_path} is a folder. Give a file name, for example note.txt.",
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return ToolResult(output=f"wrote {rel_path}", data={"path": rel_path})

    def create_file(self, rel_path: str, content: str = "") -> ToolResult:
        return self.write_file(rel_path, content)

    def move(self, src: str, dst: str) -> ToolResult:
        source = self.resolve(src)
        target = self.resolve(dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        return ToolResult(output=f"moved {src} -> {dst}")

    def copy(self, src: str, dst: str) -> ToolResult:
        source = self.resolve(src)
        target = self.resolve(dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
        return ToolResult(output=f"copied {src} -> {dst}")

    def delete_to_trash(self, rel_path: str) -> ToolResult:
        path = self.resolve(rel_path)
        trash = self.root / ".nimblelm-trash"
        trash.mkdir(parents=True, exist_ok=True)
        target = trash / path.name
        suffix = 1
        while target.exists():
            target = trash / f"{path.stem}-{suffix}{path.suffix}"
            suffix += 1
        shutil.move(str(path), str(target))
        return ToolResult(output=f"moved to trash: {target.name}")
