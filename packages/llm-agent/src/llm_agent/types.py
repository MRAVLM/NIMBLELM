"""Shared types for the local agent."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str = ""


class ToolResult(BaseModel):
    call_id: str = ""
    name: str = ""
    ok: bool = True
    output: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    error: str = ""
