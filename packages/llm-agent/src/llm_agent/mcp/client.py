"""Minimal MCP client config types.

Real stdio and HTTP transports plug in through ``call_tool``. Until a server
is configured and permission is granted, calls fail closed.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class MCPServerConfig(BaseModel):
    name: str
    transport: str = "stdio"
    command: str = ""
    url: str = ""
    enabled: bool = False
    tools: list[str] = Field(default_factory=list)


class MCPClient:
    def __init__(self, servers: list[MCPServerConfig] | None = None) -> None:
        self.servers = servers or []

    def list_servers(self) -> list[dict]:
        return [s.model_dump() for s in self.servers]

    def call_tool(self, server: str, tool: str, arguments: dict) -> dict:
        cfg = next((s for s in self.servers if s.name == server), None)
        if cfg is None or not cfg.enabled:
            return {"ok": False, "error": "MCP server is disabled"}
        if tool not in cfg.tools:
            return {"ok": False, "error": "MCP tool is not allowed"}
        return {"ok": False, "error": "MCP transport not connected"}
