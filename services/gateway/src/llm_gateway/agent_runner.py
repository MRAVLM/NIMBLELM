"""Run one agent task with the local model and the local tools.

The model picks a tool, the gateway runs it, the result goes back to the model,
and every step is streamed as an event. Writes and commands still follow the
agent risk setting, so nothing here bypasses the permission policy.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from llm_gateway.config import Backend
from llm_gateway.normalize import apply_sampling
from llm_gateway.ollama import CompletionAdapter, chat_url, to_native

Json = dict[str, Any]

MAX_STEPS = 6
MAX_TOOL_CHARS = 4000

WRITE_TOOLS = {
    "fs.write_file",
    "fs.create_file",
    "fs.patch_file",
    "fs.move",
    "fs.delete_to_trash",
}

# Commands can change files too, so they follow the same Auto-run gate as writes.
GATED_TOOLS = WRITE_TOOLS | {"terminal.run", "code.run_tests"}

SYSTEM_PROMPT = (
    "You are the NimbleLM local agent. You work in the user's workspace and you "
    "change files only through the tools you are given.\n"
    "Rules:\n"
    "- Read before you write. Use fs.list_dir and fs.read_file to learn the layout.\n"
    "- Call one tool at a time and wait for its result.\n"
    "- Use relative paths inside the workspace. Never use absolute paths.\n"
    "- Keep commands short and safe. Do not install packages or delete data.\n"
    "- When the task is done, answer with a short Markdown summary: what you did, "
    "which files changed, and how the user can check it.\n"
    "- If a tool fails, read the error and try one different approach. If it still "
    "fails, explain the problem instead of guessing.\n"
    "- Never invent file contents, test results or command output.\n"
    "- Answer in the same language as the task."
)

TOOLS: list[Json] = [
    {
        "type": "function",
        "function": {
            "name": "fs.list_dir",
            "description": "List files and folders in a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative folder, '.' for the root."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs.read_file",
            "description": "Read lines from a text file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "start": {"type": "integer", "description": "First line, default 1."},
                    "limit": {"type": "integer", "description": "How many lines, default 200."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs.search_text",
            "description": "Search for a text string in workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text to find."},
                    "path": {"type": "string", "description": "Relative folder or file."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs.write_file",
            "description": (
                "Create or overwrite one text file with its full content. "
                "The path is a file name, not a folder."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path with a name, for example note.txt.",
                    },
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal.run",
            "description": "Run one shell command in the workspace and read its output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command to run."},
                    "timeout_s": {"type": "integer", "description": "Timeout, default 60."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code.run_tests",
            "description": "Run the project test command and read the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Optional test command."},
                    "timeout_s": {"type": "integer", "description": "Timeout, default 120."},
                },
                "required": [],
            },
        },
    },
]


def _event(step: str, status: str, detail: str = "") -> Json:
    return {"step": step, "status": status, "detail": detail}


def _short(text: str, limit: int = MAX_TOOL_CHARS) -> str:
    clean = text if len(text) <= limit else text[:limit] + "\n...[cut]"
    return clean


def _args(call: Json) -> Json:
    raw = (call.get("function") or {}).get("arguments")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


async def _chat(client: httpx.AsyncClient, backend: Backend, messages: list[Json]) -> Json:
    """Ask the model for the next step. Returns its message object."""
    body: Json = {
        "model": backend.model,
        "messages": messages,
        "stream": False,
        "temperature": 0.2,
        "tools": TOOLS,
    }
    body = apply_sampling(body, backend.options, backend.engine)
    if backend.keep_alive:
        body["keep_alive"] = backend.keep_alive
    headers = {"Authorization": f"Bearer {backend.api_key}"} if backend.api_key else {}
    url = f"{backend.base_url}/chat/completions"
    if backend.ollama_native:
        body = to_native(body)
        url = chat_url(backend.base_url)
    response = await client.post(
        url,
        json=body,
        headers=headers,
        timeout=httpx.Timeout(300.0, connect=backend.connect_timeout_s),
    )
    response.raise_for_status()
    payload = response.json()
    if backend.ollama_native:
        payload = CompletionAdapter(backend.model).payload(payload, streaming=False)
    choices = payload.get("choices") or []
    message = (choices[0] or {}).get("message") if choices else None
    return message if isinstance(message, dict) else {}


async def run_events(
    *,
    client: httpx.AsyncClient,
    backend: Backend,
    task: Json,
    loop: Any,
    task_id: str,
    risk: str = "ask",
    max_steps: int = MAX_STEPS,
    approvals: dict[str, Json] | None = None,
    resume: bool = False,
) -> AsyncIterator[Json]:
    """Run the task and yield one event per step.

    When a gated tool needs approval, the run pauses with status
    ``awaiting_approval`` and keeps its message list. ``resume=True`` continues
    from that list after the user approves or denies the tool.
    """
    from llm_agent.types import ToolCall

    # Use the task as the user wrote it: the prompt improver forces one reply
    # language, and an agent must answer in the language of the task.
    text = str(task.get("task") or "").strip()
    events = task.setdefault("events", [])
    stored = task.get("run_state")
    messages = stored.get("messages") if isinstance(stored, dict) else None
    if resume and isinstance(messages, list) and messages:
        task["status"] = "running"
        events.append(_event("resume", "running", ""))
        yield _event("resume", "done", "continued after approval")
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        task.pop("run_state", None)
        task["status"] = "running"
        events.append(_event("run", "running", text[:200]))
        yield _event("plan", "running", text[:200])
    failures: list[str] = []

    for _ in range(max_steps):
        # The queue holds the calls that still need a result. It comes from a
        # paused run when we resume, so every call of the same model message
        # keeps its place and order.
        queue = None
        pending = task.get("run_state")
        if resume and isinstance(pending, dict) and isinstance(pending.get("calls"), list):
            queue = pending["calls"]
            task.pop("run_state", None)
        resume = False
        if queue is None:
            try:
                message = await _chat(client, backend, messages)
            except (httpx.HTTPError, ValueError) as exc:
                task["status"] = "failed"
                detail = f"Model call failed: {exc}"
                events.append(_event("error", "failed", detail))
                yield _event("error", "failed", detail)
                return

            raw_calls = message.get("tool_calls") or []
            calls = [call for call in raw_calls if isinstance(call, dict)]
            if not calls:
                answer = str(message.get("content") or "").strip()
                if not answer:
                    detail = "The model returned no answer and no tool call."
                    task["status"] = "failed"
                    events.append(_event("error", "failed", detail))
                    yield _event("error", "failed", detail)
                    return
                # A denial is not a tool error: the model can report it.
                real_failures = [
                    err for err in failures if "denied by the user" not in err
                ]
                if real_failures and not any(err in answer for err in real_failures):
                    # The model sometimes claims success after a failed tool. Keep
                    # the answer, but add the fact so the user is not misled.
                    answer += (
                        "\n\n> Tool error: "
                        + real_failures[-1]
                        + " The summary above may be wrong."
                    )
                task["status"] = "done"
                task.pop("run_state", None)
                task["result"] = answer
                events.append(_event("answer", "done", answer[:200]))
                yield _event("answer", "done", answer)
                yield _event("done", "done", task_id)
                return

            messages.append(
                {
                    "role": "assistant",
                    "content": str(message.get("content") or ""),
                    "tool_calls": calls,
                }
            )
            queue = [
                {
                    "name": str((call.get("function") or {}).get("name") or ""),
                    "arguments": _args(call),
                    "call_id": task_id,
                    "approval_id": None,
                }
                for call in calls
            ]

        for index, item in enumerate(queue):
            name = item["name"]
            arguments = item["arguments"] if isinstance(item["arguments"], dict) else {}
            summary = name + " " + json.dumps(arguments, ensure_ascii=False)[:180]
            yield _event("tool", "running", summary)
            if name in GATED_TOOLS and risk != "auto":
                decided = None
                approval_id = item.get("approval_id")
                if isinstance(approval_id, str) and approvals is not None:
                    decided = (approvals.get(approval_id) or {}).get("status")
                if decided == "denied":
                    output = "The user denied this tool call."
                    failures.append(f"{name} denied by the user")
                    events.append(_event(name, "failed", output))
                    yield _event("tool", "failed", name + ": " + output)
                    messages.append({"role": "tool", "tool_name": name, "content": output})
                    continue
                if decided != "approved":
                    if approvals is None:
                        detail = (
                            f"{name} blocked: commands and file changes need Auto-run. "
                            "Set Agent mode to Auto-run in Settings, then run the task again."
                        )
                        failures.append(detail)
                        events.append(_event(name, "failed", detail))
                        yield _event("tool", "failed", detail)
                        messages.append(
                            {"role": "tool", "tool_name": name, "content": detail}
                        )
                        continue
                    # Ask for every gated call that is still in the queue, so the
                    # user can decide them one by one and none is skipped.
                    for later in queue[index:]:
                        if later["name"] not in GATED_TOOLS or later.get("approval_id"):
                            continue
                        new_id = uuid.uuid4().hex[:16]
                        approvals[new_id] = {
                            "id": new_id,
                            "task_id": task_id,
                            "tool": later["name"],
                            "arguments": later["arguments"],
                            "status": "pending",
                            "deferred": True,
                        }
                        later["approval_id"] = new_id
                    task["run_state"] = {"messages": messages, "calls": queue[index:]}
                    task["status"] = "awaiting_approval"
                    events.append(_event("approval", "pending", name))
                    yield {
                        "step": "approval",
                        "status": "pending",
                        "detail": name,
                        "tool": name,
                        "approval_id": item["approval_id"],
                    }
                    return
            result = loop.run_tool(
                ToolCall(name=name, arguments=arguments, call_id=task_id)
            )
            output = result.output if result.ok else (result.error or "tool failed")
            status = "done" if result.ok else "failed"
            if not result.ok:
                failures.append(f"{name} failed: {output[:200]}")
            events.append(_event(name, status, output[:200]))
            yield _event("tool", status, name + ": " + _short(output, 240))
            messages.append(
                {
                    "role": "tool",
                    "tool_name": name,
                    "content": _short(output),
                }
            )

    detail = f"Stopped after {max_steps} steps without a final answer."
    task["status"] = "stopped"
    events.append(_event("error", "failed", detail))
    yield _event("error", "failed", detail)
