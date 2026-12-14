"""Hide engine quirks behind one OpenAI-style contract.

Inbound: clients use the standard ``reasoning_effort`` field; we translate it to the
switch each engine actually understands. Outbound: reasoning text arrives as
``reasoning`` (Ollama, MLX) or ``reasoning_content`` (llama.cpp); clients always get
``reasoning_content``.
"""

from __future__ import annotations

from typing import Any

from llm_gateway.config import EngineKind
from llm_gateway.optimize import clean_generated_text

Json = dict[str, Any]


def apply_reasoning_effort(body: Json, engine: EngineKind) -> Json:
    """Return a copy of ``body`` with ``reasoning_effort`` mapped for ``engine``."""
    body = dict(body)
    effort = body.pop("reasoning_effort", None)
    if effort is None:
        return body
    match engine:
        case EngineKind.LLAMACPP | EngineKind.VULKAN | EngineKind.MLX:
            template_kwargs = dict(body.get("chat_template_kwargs") or {})
            template_kwargs["enable_thinking"] = effort not in ("none", "off")
            body["chat_template_kwargs"] = template_kwargs
        case EngineKind.OLLAMA | EngineKind.OPENAI:
            body["reasoning_effort"] = effort
    return body


def normalize_payload(payload: Json, model_id: str, *, clean_output: bool = False) -> Json:
    """Rewrite a completion or stream chunk in place to the gateway's contract."""
    payload["model"] = model_id
    for choice in payload.get("choices") or []:
        for key in ("delta", "message"):
            part = choice.get(key)
            if isinstance(part, dict) and "reasoning" in part:
                reasoning = part.pop("reasoning")
                if reasoning and not part.get("reasoning_content"):
                    part["reasoning_content"] = reasoning
            if clean_output and isinstance(part, dict) and isinstance(part.get("content"), str):
                part["content"] = clean_generated_text(part["content"])
    return payload


# Sampling keys translated by the native adapter. Ollama /v1 supports only a
# subset of top-level keys; /api/chat takes them inside options.
SAMPLING_KEYS = (
    "temperature", "top_p", "top_k", "min_p", "seed", "repeat_penalty",
    "presence_penalty", "frequency_penalty",
)


def apply_sampling(body: Json, backend_options: Json, engine: EngineKind) -> Json:
    """Translate explicitly configured sampling without changing model defaults.

    A universal gateway must not impose one 3B model's sampling on every model,
    clamp caller temperatures, or silently override the model's own defaults.
    OpenAI-compatible Ollama reads top-level fields, NOT the options bag. Native
    Ollama reads options; its adapter merges these fields into that bag later.
    """
    out = dict(body)
    client_options = out.pop("options", None) or {}
    merged = {**backend_options, **(client_options if isinstance(client_options, dict) else {})}
    for key in SAMPLING_KEYS:
        if key in merged:
            out.setdefault(key, merged[key])
    if engine is EngineKind.OLLAMA and merged:
        out["options"] = merged
    return out


def has_generated_text(chunk: Json) -> bool:
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content"):
            return True
    return False
