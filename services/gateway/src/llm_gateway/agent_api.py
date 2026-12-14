"""Gateway routes for Agent, memory, skills, MCP, files, and settings.

Tool calls stay behind the same permission policy as the local agent tools.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

Json = dict[str, Any]


def _error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def _append_tool_message(task: Json, name: str, text: str) -> None:
    """Add a tool result to a paused run so it can continue."""
    run_state = task.get("run_state")
    if not isinstance(run_state, dict):
        return
    messages = run_state.get("messages")
    if isinstance(messages, list):
        messages.append({"role": "tool", "tool_name": name, "content": text[:4000]})


def _sse(payload: Json) -> str:
    return "data: " + json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n\n"


DEFAULT_SETTINGS: Json = {
    "prompt_improver_mode": "balanced",
    "show_reasoning": "summary",
    "search_activity_detail": True,
    "speculative": "auto",
    "voice_language": "auto",
    "stt_backend": "auto",
    "stt_model": "base",
    "theme": "dark",
    "accent": "#38bdf8",
    "density": "comfortable",
    "animations": "full",
    "ui_language": "en",
    "agent_risk": "ask",
}

_SETTINGS_TEXT = {
    "prompt_improver_mode",
    "show_reasoning",
    "speculative",
    "voice_language",
    "stt_backend",
    "stt_model",
    "theme",
    "accent",
    "density",
    "animations",
    "ui_language",
    "agent_risk",
}


class AgentState:
    def __init__(
        self, workspace: Path, mode: str = "agent", settings_path: Path | None = None
    ) -> None:
        from llm_agent.audit import AuditLog
        from llm_agent.feedback import FeedbackStore
        from llm_agent.loop import AgentLoop
        from llm_agent.mcp.client import MCPClient
        from llm_agent.memory.store import MemoryStore
        from llm_agent.skills.loader import discover_skills

        self.workspace = workspace.resolve()
        self.mode = mode
        self.audit = AuditLog(self.workspace / ".nimblelm" / "audit.jsonl")
        self.loop = AgentLoop(self.workspace, mode=mode, audit=self.audit)
        self.memory = MemoryStore(self.workspace / ".nimblelm" / "memory.jsonl")
        self.feedback = FeedbackStore(self.workspace / ".nimblelm" / "feedback.jsonl")
        self.mcp = MCPClient([])
        self.skills = discover_skills(self.workspace / "skills")
        self.tasks: dict[str, Any] = {}
        self.snapshots: dict[str, str] = {}
        self.approvals: dict[str, Any] = {}
        self.settings_path = settings_path or (self.workspace / ".nimblelm" / "settings.json")
        self.uploads_dir = self.workspace / ".nimblelm" / "uploads"
        self.quarantine_dir = self.workspace / ".nimblelm" / "quarantine"
        self.settings: Json = {**DEFAULT_SETTINGS, **self._load_settings()}

    def _load_settings(self) -> Json:
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {k: v for k, v in data.items() if k in DEFAULT_SETTINGS}

    def save_settings(self) -> None:
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings_path.write_text(
            json.dumps(self.settings, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def refresh_skills(self) -> None:
        from llm_agent.skills.loader import discover_skills

        self.skills = discover_skills(self.workspace / "skills")


async def _json(request: Request) -> Json:
    try:
        body = await request.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def register_agent_routes(app: Any, state: AgentState, gateway: Any = None) -> None:
    from llm_agent.prompting.improver import improve_prompt
    from llm_agent.types import ToolCall

    from llm_gateway.agent_runner import GATED_TOOLS

    @app.post("/v1/prompt/improve")
    async def prompt_improve(request: Request) -> Any:
        body = await _json(request)
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return _error(400, "prompt must be a non-empty string")
        mode = (
            body.get("mode")
            if isinstance(body.get("mode"), str)
            else state.settings.get("prompt_improver_mode", "balanced")
        )
        attachments = body.get("attachments") if isinstance(body.get("attachments"), list) else []
        return JSONResponse(
            improve_prompt(prompt, mode=str(mode), attachments=[str(a) for a in attachments])
        )

    @app.get("/v1/tools")
    async def list_tools() -> Json:
        return {"tools": state.loop.registry.list_tools()}

    @app.post("/v1/agent/tasks")
    async def create_task(request: Request) -> Any:
        body = await _json(request)
        task = str(body.get("task") or body.get("prompt") or "").strip()
        if not task:
            return _error(400, "task is required")
        mode = str(body.get("mode") or state.mode)
        task_id = uuid.uuid4().hex[:16]
        state.tasks[task_id] = {
            "id": task_id,
            "task": task,
            "mode": mode,
            "status": "planned",
            "events": [{"step": "planning", "status": "completed", "detail": task[:240]}],
            "result": "",
        }
        prompt_data = improve_prompt(
            task, str(state.settings.get("prompt_improver_mode", "balanced"))
        )
        state.tasks[task_id]["prompt"] = prompt_data
        state.audit.write("agent.task.create", {"task_id": task_id, "mode": mode})
        return JSONResponse(state.tasks[task_id], status_code=201)

    @app.get("/v1/agent/tasks")
    async def list_tasks() -> Json:
        return {"tasks": list(state.tasks.values())}

    @app.get("/v1/agent/tasks/{task_id}")
    async def get_task(task_id: str) -> Any:
        task = state.tasks.get(task_id)
        if task is None:
            return _error(404, "task not found", "not_found")
        return JSONResponse(task)

    @app.get("/v1/agent/tasks/{task_id}/events")
    async def task_events(task_id: str) -> Any:
        task = state.tasks.get(task_id)
        if task is None:
            return _error(404, "task not found", "not_found")
        return JSONResponse({"events": task.get("events", [])})

    @app.post("/v1/agent/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str) -> Any:
        task = state.tasks.get(task_id)
        if task is None:
            return _error(404, "task not found", "not_found")
        task["status"] = "cancelled"
        task["events"].append({"step": "cancel", "status": "cancelled", "detail": ""})
        return JSONResponse(task)

    @app.post("/v1/agent/tasks/{task_id}/run")
    async def run_task(task_id: str, request: Request) -> Any:
        """Run a task with the model and tools, and stream each step as an event."""
        from llm_gateway.agent_runner import MAX_STEPS, run_events

        task = state.tasks.get(task_id)
        if task is None:
            return _error(404, "task not found", "not_found")
        if gateway is None:
            return _error(409, "no model backend is connected", "no_backend")
        body = await _json(request)
        model_id = body.get("model") if isinstance(body.get("model"), str) else ""
        backends = gateway.config.backends
        backend = backends.get(model_id) or backends.get(gateway.config.default_backend or "")
        if backend is None:
            return _error(409, "no model backend is connected", "no_backend")
        steps = body.get("max_steps")
        valid_steps = isinstance(steps, int) and not isinstance(steps, bool)
        max_steps = max(1, min(int(steps), 12)) if valid_steps else MAX_STEPS
        resume = body.get("resume") is True
        if resume and not isinstance(task.get("run_state"), dict):
            # A stale Approve must not restart a finished task and run its tools again.
            return _error(409, "the task is not waiting for an approval", "invalid_state")

        async def events():
            async for event in run_events(
                client=gateway.client,
                backend=backend,
                task=task,
                loop=state.loop,
                task_id=task_id,
                risk=str(state.settings.get("agent_risk") or "ask"),
                max_steps=max_steps,
                approvals=state.approvals,
                resume=resume,
            ):
                yield _sse(event)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Agent-Task": task_id,
            },
        )

    @app.post("/v1/agent/tasks/{task_id}/tools")
    async def run_task_tool(task_id: str, request: Request) -> Any:
        task = state.tasks.get(task_id)
        if task is None:
            return _error(404, "task not found", "not_found")
        body = await _json(request)
        name = body.get("name")
        arguments = body.get("arguments") if isinstance(body.get("arguments"), dict) else {}
        if not isinstance(name, str) or not name:
            return _error(400, "tool name is required")
        # The same set the agent run loop uses: writes, commands and tests.
        destructive = name in GATED_TOOLS
        risk = state.settings.get("agent_risk")
        if risk == "deny" and destructive:
            state.audit.write("agent.tool.denied", {"tool": name})
            return _error(403, "tool denied by agent risk policy", "policy_denied")
        if risk == "ask" and destructive:
            approval_id = uuid.uuid4().hex[:16]
            state.approvals[approval_id] = {
                "id": approval_id,
                "task_id": task_id,
                "tool": name,
                "arguments": arguments,
                "status": "pending",
            }
            state.audit.write("agent.approval.request", {"approval_id": approval_id, "tool": name})
            task["events"].append({"step": "approval", "status": "pending", "detail": name})
            return JSONResponse(
                {"approval_required": True, "approval_id": approval_id}, status_code=202
            )
        result = state.loop.run_tool(ToolCall(name=name, arguments=arguments, call_id=task_id))
        task["events"].extend(state.loop.events[-2:])
        return JSONResponse(result.model_dump())

    @app.post("/v1/tasks/{task_id}/undo")
    async def undo_task(task_id: str) -> Any:
        snap = state.snapshots.get(task_id)
        if not snap:
            return _error(404, "snapshot not found", "not_found")
        result = state.loop.undo(snap)
        return JSONResponse(result.model_dump())

    @app.get("/v1/approvals")
    async def list_approvals() -> Json:
        return {"approvals": list(state.approvals.values())}

    @app.post("/v1/approvals/{approval_id}/approve")
    async def approve(approval_id: str) -> Any:
        approval = state.approvals.get(approval_id)
        if approval is None:
            return _error(404, "approval not found", "not_found")
        if approval["status"] != "pending":
            return _error(400, "approval already decided", "invalid_state")
        approval["status"] = "approved"
        state.audit.write("agent.approval.approve", {"approval_id": approval_id})
        if approval.get("deferred"):
            # A paused agent run owns this call: the run executes it on resume,
            # in the same order as the model asked for it.
            return JSONResponse(approval)
        task = state.tasks.get(approval["task_id"])
        result = state.loop.run_tool(
            ToolCall(
                name=approval["tool"], arguments=approval["arguments"], call_id=approval["task_id"]
            )
        )
        approval["result"] = result.model_dump()
        if task is not None:
            task["events"].extend(state.loop.events[-2:])
            _append_tool_message(
                task, approval["tool"], result.output if result.ok else (result.error or "failed")
            )
        return JSONResponse(approval)

    @app.post("/v1/approvals/{approval_id}/deny")
    async def deny(approval_id: str) -> Any:
        approval = state.approvals.get(approval_id)
        if approval is None:
            return _error(404, "approval not found", "not_found")
        if approval["status"] != "pending":
            return _error(400, "approval already decided", "invalid_state")
        approval["status"] = "denied"
        task = state.tasks.get(approval["task_id"])
        if task is not None and not approval.get("deferred"):
            _append_tool_message(task, approval["tool"], "The user denied this tool call.")
        if task is not None:
            task["events"].append(
                {"step": "approval", "status": "denied", "detail": approval["tool"]}
            )
        state.audit.write("agent.approval.deny", {"approval_id": approval_id})
        return JSONResponse(approval)

    @app.get("/v1/memory")
    async def list_memory(scope: str | None = None) -> Json:
        return {"items": [item.model_dump() for item in state.memory.list(scope)]}

    @app.post("/v1/memory")
    async def add_memory(request: Request) -> Any:
        body = await _json(request)
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            return _error(400, "text is required")
        item = state.memory.add(
            text, str(body.get("category") or "user_facts"), str(body.get("scope") or "global")
        )
        if item is None:
            return _error(400, "secret detected; memory was not saved", "secret_blocked")
        return JSONResponse(item.model_dump(), status_code=201)

    @app.patch("/v1/memory/{item_id}")
    async def patch_memory(item_id: str, request: Request) -> Any:
        body = await _json(request)
        text = body.get("text")
        if not isinstance(text, str):
            return _error(400, "text must be a string")
        item = state.memory.update(item_id, text)
        if item is None:
            return _error(404, "memory not found or secret blocked", "not_found")
        return JSONResponse(item.model_dump())

    @app.delete("/v1/memory/{item_id}")
    async def delete_memory(item_id: str) -> Any:
        if not state.memory.delete(item_id):
            return _error(404, "memory not found", "not_found")
        return JSONResponse({"deleted": item_id})

    @app.get("/v1/skills")
    async def list_skills() -> Json:
        state.refresh_skills()
        return {"skills": [s.model_dump() for s in state.skills]}

    @app.post("/v1/skills/{slug}/enable")
    async def enable_skill(slug: str) -> Any:
        state.refresh_skills()
        skill = next((s for s in state.skills if s.slug == slug), None)
        if skill is None:
            return _error(404, "skill not found", "not_found")
        return JSONResponse({"enabled": slug, "skill": skill.model_dump()})

    @app.get("/v1/mcp/servers")
    async def mcp_servers() -> Json:
        return {"servers": state.mcp.list_servers()}

    @app.get("/v1/files")
    async def list_files(path: str = ".") -> Any:
        result = state.loop.registry.fs.list_dir(path)
        return JSONResponse(result.model_dump())

    @app.post("/v1/files/extract")
    async def extract_file(request: Request) -> Any:
        from llm_agent.files.extract import extract_path

        body = await _json(request)
        path = body.get("path")
        if not isinstance(path, str) or not path:
            return _error(400, "path is required")
        try:
            data = extract_path(state.workspace, path)
        except ValueError as exc:
            return _error(400, str(exc), "invalid_path")
        state.audit.write("files.extract", {"path": path, "kind": data["kind"]})
        return JSONResponse(data)

    @app.post("/v1/files")
    async def upload_file(request: Request) -> Any:
        """Accept one upload into the workspace uploads folder, then extract text."""
        from llm_agent.files.extract import extract_bytes
        from starlette.datastructures import UploadFile

        form = await request.form()
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            return _error(400, "file field is required")
        raw = await upload.read()
        name = Path(upload.filename or "upload.bin").name
        state.uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = state.uploads_dir / f"{uuid.uuid4().hex[:8]}_{name}"
        dest.write_bytes(raw)
        data = extract_bytes(name, raw)
        data["stored"] = str(dest.relative_to(state.workspace))
        state.audit.write("files.upload", {"name": name, "kind": data["kind"], "size": len(raw)})
        return JSONResponse(data, status_code=201)

    @app.post("/v1/files/quarantine")
    async def quarantine_file(request: Request) -> Any:
        from llm_agent.files.extract import quarantine_archive

        body = await _json(request)
        path = body.get("path")
        if not isinstance(path, str) or not path:
            return _error(400, "path is required")
        origin = state.quarantine_dir / uuid.uuid4().hex[:8]
        try:
            data = quarantine_archive(state.workspace, path, origin)
        except (ValueError, OSError, Exception) as exc:
            return _error(400, f"archive rejected: {type(exc).__name__}", "invalid_archive")
        state.audit.write("files.quarantine", {"path": path, "entries": len(data["entries"])})
        return JSONResponse(data)

    @app.post("/v1/files/read")
    async def read_file_route(request: Request) -> Any:
        body = await _json(request)
        path = body.get("path")
        if not isinstance(path, str) or not path:
            return _error(400, "path is required")
        result = state.loop.registry.fs.read_file(
            path, int(body.get("start", 1)), int(body.get("limit", 400))
        )
        return JSONResponse(result.model_dump())

    @app.post("/v1/feedback")
    async def add_feedback(request: Request) -> Any:
        body = await _json(request)
        fb = state.feedback.add(**body)
        state.audit.write("feedback.add", {"id": fb.id, "rating": fb.rating, "reason": fb.reason})
        return JSONResponse(fb.model_dump(), status_code=201)

    @app.get("/v1/feedback")
    async def list_feedback() -> Json:
        return {
            "items": [f.model_dump() for f in state.feedback.list()],
            "summary": state.feedback.summary(),
        }

    @app.delete("/v1/feedback/{fid}")
    async def delete_feedback(fid: str) -> Any:
        if not state.feedback.delete(fid):
            return _error(404, "feedback not found", "not_found")
        return JSONResponse({"deleted": fid})

    @app.post("/v1/memory/suggest")
    async def suggest_memory(request: Request) -> Any:
        body = await _json(request)
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            return _error(400, "text is required")
        return JSONResponse(state.memory.suggest(text, str(body.get("category") or "preferences")))

    @app.get("/v1/settings")
    async def get_settings() -> Json:
        return {
            "settings": state.settings,
            "workspace": str(state.workspace),
            "agent_mode": state.mode,
        }

    @app.patch("/v1/settings")
    async def patch_settings(request: Request) -> Any:
        body = await _json(request)
        updated: list[str] = []
        for key in _SETTINGS_TEXT:
            value = body.get(key)
            if isinstance(value, str) and value.strip():
                state.settings[key] = value.strip()
                updated.append(key)
        if isinstance(body.get("search_activity_detail"), bool):
            state.settings["search_activity_detail"] = body["search_activity_detail"]
            updated.append("search_activity_detail")
        if updated:
            state.save_settings()
            state.audit.write("settings.patch", {"keys": updated})
        return JSONResponse({"settings": state.settings})

    @app.get("/v1/audit")
    async def get_audit(limit: int = 100) -> Json:
        safe_limit = max(1, min(int(limit), 500))
        return {"events": state.audit.read(safe_limit)}

    @app.get("/v1/models/capabilities")
    async def model_capabilities() -> Json:
        return {
            "models": [
                {
                    "id": "qwen2.5:3b",
                    "capabilities": {
                        "text": True,
                        "json": True,
                        "tools": False,
                        "vision": False,
                        "audio": False,
                    },
                },
                {
                    "id": "qwen2.5:1.5b-instruct",
                    "capabilities": {
                        "text": True,
                        "json": True,
                        "tools": False,
                        "vision": False,
                        "audio": False,
                    },
                },
            ]
        }
