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


def normalize_payload(payload: Json, model_id: str) -> Json:
    """Rewrite a completion or stream chunk in place to the gateway's contract."""
    payload["model"] = model_id
    for choice in payload.get("choices") or []:
        for key in ("delta", "message"):
            part = choice.get(key)
            if isinstance(part, dict) and "reasoning" in part:
                reasoning = part.pop("reasoning")
                if reasoning and not part.get("reasoning_content"):
                    part["reasoning_content"] = reasoning
            if isinstance(part, dict) and isinstance(part.get("content"), str):
                part["content"] = clean_generated_text(part["content"])
    return payload


# Sampling keys that both engines speak in the top-level body.
# ``repeat_penalty`` only lives in Ollama ``options``; llama.cpp takes it at
# the top level too (verified on this build: a direct request with
# repeat_penalty 1.15 shortens answers vs the server default 1.1).
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "seed", "repeat_penalty")

# Defaults for plain chat. The UI asks for temperature 0.6 top_p 0.9, which at
# 3B scale invents rare tokens (seen as broken Persian words). These values
# keep answers varied but sane; a backend may override via its options.
# repeat_penalty 1.0 (off) measured 2026-12-11 through the gateway,
# interleaved A/B on the standard 6 tasks (scripts/bench-rp-final.py):
# median 370ms at 1.0 vs 519ms at 1.1, 534ms at 1.05, 572ms at 1.15,
# quality 24/24 in every arm, median output 38.5 tokens at 1.0 vs 52 at
# 1.1. A penalty makes this model write longer, not better: it steers
# sampling away from good tokens and the answer rambles. The value used
# to sit in backend ``options``, which llama.cpp ignores, so the server
# default 1.1 was really in force. Sending it at the top level makes
# the gateway value real for both engines.
DEFAULT_SAMPLING: dict[str, Any] = {
    "temperature": 0.35,
    "top_p": 0.85,
    "top_k": 20,
    "min_p": 0.05,
    "repeat_penalty": 1.0,
}


def apply_sampling(body: Json, backend_options: Json, engine: EngineKind) -> Json:
    """Merge safe sampling defaults into a chat body for one engine.

    Priority: explicit client value, then backend options, then the safe
    default. Ollama takes these keys only inside ``options``; llama.cpp
    (and OpenAI-style engines) take them at the top level. Requests with
    tools keep the client's values untouched (tool calls need free sampling).
    """
    out = dict(body)
    if out.get("tools"):
        return out
    # Backend options and safe defaults only fill keys the client did not set.
    # A client temperature is clamped to 0.5 on plain chat so the small model
    # cannot invent characters (the UI used to send 0.6).
    client_options = out.pop("options", None) or {}
    has_temp = "temperature" in out or (
        isinstance(client_options, dict) and "temperature" in client_options
    )
    # Memory-safe copy of backend options: the ``options`` bag is rebuilt
    # below for Ollama, and dropped for llama.cpp (the server ignores it).
    # Keep sampling keys only; engine keys like num_ctx/num_thread belong to
    # Ollama and would be dead weight on a llama.cpp request.
    backend_sampling = {
        key: backend_options[key] for key in SAMPLING_KEYS if key in backend_options
    }
    fill: Json = {}
    for key, value in backend_sampling.items():
        fill[key] = value
    for key, value in DEFAULT_SAMPLING.items():
        fill.setdefault(key, value)
    if isinstance(client_options, dict):
        fill = {**fill, **client_options}
    if not has_temp:
        fill.setdefault("temperature", DEFAULT_SAMPLING["temperature"])
    temp = out.get("temperature")
    if isinstance(temp, (int, float)) and temp > 0.5:
        out["temperature"] = 0.5
    fill_temp = fill.get("temperature")
    if isinstance(fill_temp, (int, float)) and fill_temp > 0.5:
        fill["temperature"] = 0.5
    if engine is EngineKind.OLLAMA:
        merged = {**fill, **{k: out.pop(k) for k in SAMPLING_KEYS if k in out}}
        out["options"] = merged
    else:
        # llama.cpp reads sampling at the top level. ``options`` is ignored
        # there, so never forward it (it only confused earlier benchmarks).
        out.pop("options", None)
        for key, value in fill.items():
            out.setdefault(key, value)
    return out


def has_generated_text(chunk: Json) -> bool:
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content"):
            return True
    return False
