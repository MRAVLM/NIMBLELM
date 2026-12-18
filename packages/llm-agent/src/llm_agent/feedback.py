"""Message feedback stored locally. Never sent for training."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

REASONS = {
    "wrong",
    "incomplete",
    "too_slow",
    "bad_persian",
    "bad_english",
    "bad_code",
    "unsafe",
    "ui_rendering",
    "hallucinated_source",
    "other",
}


def response_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


class Feedback(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    message_id: str = ""
    model: str = ""
    backend: str = ""
    rating: int = 0  # -1 thumbs down, 1 thumbs up, 1..5 stars also allowed
    stars: int = 0
    reason: str = "other"
    comment: str = ""
    response_hash: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class FeedbackStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._items: dict[str, Feedback] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                fb = Feedback.model_validate_json(line)
            except Exception:
                continue
            self._items[fb.id] = fb

    def _save(self) -> None:
        lines = [f.model_dump_json() for f in self._items.values()]
        self.path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def add(self, **kw) -> Feedback:
        reason = str(kw.get("reason") or "other")
        if reason not in REASONS:
            reason = "other"
        fb = Feedback(
            message_id=str(kw.get("message_id") or ""),
            model=str(kw.get("model") or ""),
            backend=str(kw.get("backend") or ""),
            rating=int(kw.get("rating") or 0),
            stars=max(0, min(5, int(kw.get("stars") or 0))),
            reason=reason,
            comment=str(kw.get("comment") or "")[:1000],
            response_hash=str(
                kw.get("response_hash")
                or (response_hash(kw.get("response", "")) if kw.get("response") else "")
            ),
        )
        self._items[fb.id] = fb
        self._save()
        return fb

    def list(self) -> list[Feedback]:
        return list(self._items.values())

    def delete(self, fid: str) -> bool:
        if fid not in self._items:
            return False
        del self._items[fid]
        self._save()
        return True

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for fb in self._items.values():
            out[fb.reason] = out.get(fb.reason, 0) + 1
        return out
