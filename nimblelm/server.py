"""Async OpenAI-compatible proxy to a backend (httpx)."""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

BACKEND_URL = os.getenv("NIMBLELM_BACKEND_URL", "http://127.0.0.1:8080")

app = FastAPI(title="NimbleLM Gateway")


@app.get("/health")
async def health() -> dict:
    async with httpx.AsyncClient() as client:
        try:
            r = await client.get(f"{BACKEND_URL}/health", timeout=5.0)
            return {"status": "ok", "backend": r.status_code}
        except Exception as e:
            return {"status": "degraded", "error": str(e)}


@app.get("/v1/models")
async def models() -> Any:
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{BACKEND_URL}/v1/models", timeout=10.0)
        return r.json()


@app.post("/v1/chat/completions")
async def chat(request: Request) -> Response:
    body = await request.json()
    stream = body.get("stream", False)
    async with httpx.AsyncClient() as client:
        if stream:
            async def gen():
                async with client.stream(
                    "POST", f"{BACKEND_URL}/v1/chat/completions", json=body, timeout=120.0
                ) as resp:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
            return StreamingResponse(gen(), media_type="text/event-stream")
        r = await client.post(f"{BACKEND_URL}/v1/chat/completions", json=body, timeout=120.0)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
