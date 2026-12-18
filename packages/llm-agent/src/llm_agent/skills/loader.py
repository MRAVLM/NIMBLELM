"""Load skills from folders. A bad skill must not crash discovery."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class Skill(BaseModel):
    slug: str
    name: str = ""
    version: str = "0.1.0"
    description: str = ""
    permissions: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    entrypoint: str = ""
    instructions: str = ""


def load_skill(folder: Path) -> Skill:
    manifest_path = folder / "manifest.json"
    data: dict = {}
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    skill_md = folder / "SKILL.md"
    instructions = (
        skill_md.read_text(encoding="utf-8", errors="replace")[:8000] if skill_md.exists() else ""
    )
    slug = str(data.get("slug") or folder.name)
    return Skill(
        slug=slug,
        name=str(data.get("name") or slug),
        version=str(data.get("version") or "0.1.0"),
        description=str(data.get("description") or ""),
        permissions=list(data.get("permissions") or []),
        required_tools=list(data.get("required_tools") or []),
        entrypoint=str(data.get("entrypoint") or ""),
        instructions=instructions,
    )


def discover_skills(root: Path) -> list[Skill]:
    if not root.exists():
        return []
    skills: list[Skill] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if child.is_dir() and (child / "SKILL.md").exists():
            try:
                skills.append(load_skill(child))
            except Exception:
                continue
    return skills
