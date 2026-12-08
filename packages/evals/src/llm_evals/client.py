"""HTTP client for eval targets."""

from __future__ import annotations

import httpx


def chat(base_url: str, messages: list, **kw) -> str:
    with httpx.Client(timeout=60.0) as c:
        r = c.post(f"{base_url}/v1/chat/completions", json={"messages": messages, **kw})
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]
