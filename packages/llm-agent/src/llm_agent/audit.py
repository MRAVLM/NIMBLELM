"""Append-only audit log. Secrets are redacted before write."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]+"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)",
    re.I,
)


def redact(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text or "")


class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, detail: dict) -> None:
        safe = {k: redact(str(v)) for k, v in detail.items()}
        row = {"ts": datetime.now(UTC).isoformat(), "event": event, "detail": safe}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def read(self, limit: int = 100) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()[-limit:]
        out: list[dict] = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
