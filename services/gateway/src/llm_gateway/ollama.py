"""Native Ollama transport with an OpenAI-compatible response contract.

Ollama's /v1 adapter ignores num_ctx, num_batch and most of ``options``. Sending
them to /api/chat is essential: otherwise memory/sampling tuning is a no-op.
No remote images are fetched, templates replaced, or model weights modified.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from llm_gateway.normalize import SAMPLING_KEYS

Json = dict[str, Any]


def chat_url(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1") + "/api/chat"


def to_native(body: Json) -> Json:
    """Translate supported fields, rejecting rather than silently ignoring limits."""
    incoming_messages = body.get("messages", [])
    if not isinstance(incoming_messages, list) or any(not isinstance(m, dict) for m in incoming_messages):
        raise ValueError("messages must be a list of message objects")
    for key in ("n", "logit_bias", "parallel_tool_calls", "draft_model"):
        if key in body and body[key] is not None and not (key == "n" and body[key] == 1):
            raise ValueError(f"native Ollama does not support {key}; use an OpenAI backend for this request")
    if body.get("tool_choice") not in (None, "auto", "none"):
        raise ValueError("native Ollama supports only auto/none tool_choice")
    options = dict(body.get("options") or {})
    for key in (*SAMPLING_KEYS, "stop"):
        if key in body:
            options[key] = [body[key]] if key == "stop" and isinstance(body[key], str) else body[key]
    limit = body.get("max_completion_tokens", body.get("max_tokens"))
    if limit is not None:
        options["num_predict"] = limit
    messages: list[Json] = []
    tool_names = {
        call.get("id"): call.get("function", {}).get("name")
        for message in body.get("messages", [])
        for call in message.get("tool_calls", [])
    }
    for message in body.get("messages", []):
        item = dict(message)
        content = item.get("content")
        if isinstance(content, list):
            texts: list[str] = []
            images: list[str] = []
            for part in content:
                if part.get("type") == "text":
                    texts.append(part["text"])
                elif part.get("type") == "image_url":
                    image = part.get("image_url")
                    url = image.get("url") if isinstance(image, dict) else image
                    if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
                        raise ValueError("native Ollama images must be base64 data:image URLs")
                    images.append(url.split(";base64,", 1)[1])
                else:
                    raise ValueError(f"unsupported native Ollama content type: {part.get('type')}")
            item["content"] = "\n".join(texts)
            if images:
                item["images"] = images
        elif content is None:
            item["content"] = ""
        if "reasoning_content" in item or "reasoning" in item:
            item["thinking"] = item.pop("reasoning_content", None) or item.pop("reasoning", "")
            item.pop("reasoning", None)
        if item.get("tool_calls"):
            calls = []
            for call in item["tool_calls"]:
                function = dict(call["function"])
                if isinstance(function.get("arguments"), str):
                    try:
                        function["arguments"] = json.loads(function["arguments"])
                    except ValueError as exc:
                        raise ValueError("tool arguments must contain a JSON object") from exc
                if not isinstance(function.get("arguments", {}), dict):
                    raise ValueError("tool arguments must contain a JSON object")
                calls.append({**call, "function": function})
            item["tool_calls"] = calls
        if item.get("role") == "tool":
            name = item.pop("name", None) or tool_names.get(item.get("tool_call_id"))
            if name:
                item["tool_name"] = name
        messages.append(item)
    native: Json = {
        "model": body["model"], "messages": messages, "stream": bool(body.get("stream")), "options": options,
    }
    # Recent Ollama versions expose these controls. Never silently discard the
    # beginning of a long prompt or shift it away while generating an answer.
    native["truncate"] = body.get("truncate", False)
    native["shift"] = body.get("shift", False)
    for key in ("keep_alive", "logprobs", "top_logprobs"):
        if key in body:
            native[key] = body[key]
    reasoning = body.get("reasoning") or {}
    if not isinstance(reasoning, dict):
        raise ValueError("reasoning must be an object")
    effort = reasoning.get("effort", body.get("reasoning_effort"))
    if "think" in body:
        native["think"] = body["think"]
    elif effort is not None:
        native["think"] = False if effort in ("none", "off") else effort
    if body.get("tools") and body.get("tool_choice") != "none":
        native["tools"] = body["tools"]
    response_format = body.get("response_format") or {}
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    if response_format.get("type") == "json_object":
        native["format"] = "json"
    elif response_format.get("type") == "json_schema":
        native["format"] = response_format["json_schema"]["schema"]
    return native


class CompletionAdapter:
    def __init__(self, model: str) -> None:
        self.id = "chatcmpl-" + uuid.uuid4().hex
        self.created = int(time.time())
        self.model = model
        self.sent_role = False
        self.tool_count = 0

    def payload(self, data: Json, *, streaming: bool) -> Json:
        if data.get("error"):
            raise ValueError(f"upstream inference failed: {data['error']}")
        message = data.get("message") or {}
        part: Json = {}
        if not streaming or not self.sent_role:
            part["role"] = "assistant"
            self.sent_role = True
        if message.get("content") or not streaming:
            part["content"] = message.get("content", "")
        if message.get("thinking"):
            part["reasoning_content"] = message["thinking"]
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call["function"]
                arguments = function.get("arguments", {})
                converted = {
                    "id": call.get("id") or f"call_{self.id[9:]}_{self.tool_count}", "type": "function",
                    "function": {"name": function["name"], "arguments": arguments if isinstance(arguments, str)
                                 else json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))},
                }
                if streaming:
                    converted["index"] = self.tool_count
                calls.append(converted)
                self.tool_count += 1
            part["tool_calls"] = calls
        finish = None
        if data.get("done"):
            finish = data.get("done_reason") or "stop"
            if finish == "stop" and self.tool_count:
                finish = "tool_calls"
        choice: Json = {"index": 0, "delta" if streaming else "message": part, "finish_reason": finish}
        if data.get("logprobs"):
            choice["logprobs"] = {"content": data["logprobs"]}
        payload: Json = {"id": self.id, "object": "chat.completion.chunk" if streaming else "chat.completion",
                         "created": self.created, "model": self.model, "choices": [choice]}
        if data.get("done"):
            prompt, output = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
            payload["usage"] = {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output}
            if data.get("prompt_eval_cached_count") is not None:
                payload["usage"]["prompt_tokens_details"] = {"cached_tokens": data["prompt_eval_cached_count"]}
        return payload


async def iter_payloads(upstream: httpx.Response, *, native: bool, model: str) -> AsyncIterator[Json]:
    adapter = CompletionAdapter(model) if native else None
    done = False
    async for line in upstream.aiter_lines():
        if not line.strip():
            continue
        if not native:
            if not line.startswith("data:"):
                continue
            line = line[5:].strip()
            if line == "[DONE]":
                break
        data = json.loads(line)
        if data.get("error"):
            raise ValueError(f"upstream inference failed: {data['error']}")
        payload = adapter.payload(data, streaming=True) if adapter else data
        if native and data.get("done"):
            done = True
            usage = payload.pop("usage", None)
            yield payload
            if usage is not None:
                yield {**payload, "choices": [], "usage": usage}
        else:
            yield payload
    if native and not done:
        raise ValueError("native Ollama stream ended without a completion marker")
