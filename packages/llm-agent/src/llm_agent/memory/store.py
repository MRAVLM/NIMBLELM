"""Small memory store. Secrets are blocked before save."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_SECRET = re.compile(
    r"(sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]+|hf_[A-Za-z0-9]+"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
    r"|\b\d{8,10}:AA[A-Za-z0-9_-]{20,}\b)",
    re.I,
)
_SECRET_WORDS = (
    "password",
    "passwd",
    "secret key",
    "private key",
    "api key",
    "access token",
    "refresh token",
)


def contains_secret(text: str) -> bool:
    lowered = (text or "").lower()
    if _SECRET.search(text or ""):
        return True
    return any(word in lowered for word in _SECRET_WORDS)


class MemoryItem(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    text: str
    category: str = "user_facts"
    scope: str = "global"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class MemoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._items: dict[str, MemoryItem] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = MemoryItem.model_validate_json(line)
            except Exception:
                continue
            if not contains_secret(item.text):
                self._items[item.id] = item

    def _save(self) -> None:
        lines = [item.model_dump_json() for item in self._items.values()]
        self.path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def add(
        self, text: str, category: str = "user_facts", scope: str = "global"
    ) -> MemoryItem | None:
        if contains_secret(text):
            return None
        item = MemoryItem(text=text.strip(), category=category, scope=scope)
        if not item.text:
            return None
        self._items[item.id] = item
        self._save()
        return item

    def suggest(self, text: str, category: str = "preferences") -> dict[str, Any]:
        if contains_secret(text):
            return {"accepted": False, "reason": "secret detected"}
        similar = [
            i
            for i in self._items.values()
            if i.category == category and i.text.lower() == text.strip().lower()
        ]
        return {
            "accepted": True,
            "conflict": bool(similar),
            "text": text.strip(),
            "category": category,
        }

    def list(self, scope: str | None = None) -> list[MemoryItem]:
        items = list(self._items.values())
        if scope:
            items = [i for i in items if i.scope == scope]
        return items

    def get(self, item_id: str) -> MemoryItem | None:
        return self._items.get(item_id)

    def update(self, item_id: str, text: str) -> MemoryItem | None:
        item = self._items.get(item_id)
        if not item or contains_secret(text):
            return None
        item.text = text.strip()
        item.updated_at = datetime.now(UTC).isoformat()
        self._save()
        return item

    def delete(self, item_id: str) -> bool:
        if item_id not in self._items:
            return False
        del self._items[item_id]
        self._save()
        return True

    def search(self, query: str, limit: int = 8) -> list[MemoryItem]:
        q = (query or "").lower()
        if not q:
            return self.list()[:limit]
        scored = []
        for item in self._items.values():
            score = sum(1 for token in q.split() if token and token in item.text.lower())
            if score:
                scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:limit]]
