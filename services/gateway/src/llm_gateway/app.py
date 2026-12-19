"""FastAPI application: OpenAI-compatible routes, streaming relay, metrics and the chat UI."""

from __future__ import annotations

import asyncio
import functools
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from llm_gateway import __version__
from llm_gateway.admission import Admission, Slot
from llm_gateway.agent_api import AgentState, register_agent_routes
from llm_gateway.config import Backend, GatewayConfig
from llm_gateway.metrics import GatewayMetrics
from llm_gateway.normalize import (
    apply_reasoning_effort,
    apply_sampling,
    has_generated_text,
    normalize_payload,
)
from llm_gateway.ollama import CompletionAdapter, chat_url, iter_payloads, to_native
from llm_gateway.optimize import (
    ResponseCache,
    cache_key,
    context_budget_chars,
    has_rust,
    language_grammar,
    last_user_text,
    message_text,
    ollama_relay_process,
    optimize_prompt,
    relay_process,
    trim_request,
)
from llm_gateway.websearch import search_web

Json = dict[str, Any]

# TPOT from a handful of tokens is dominated by scheduling noise.
_MIN_TOKENS_FOR_TPOT = 8


@dataclass
class _Retryable:
    """A failure that happened before any token was sent, so a fallback may take over."""

    response: Response


def _error(
    status: int, message: str, kind: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    """OpenAI-style error body, so SDK clients surface the message properly."""
    return JSONResponse(
        {"error": {"message": message, "type": kind}}, status_code=status, headers=headers
    )


def _waiting(admission: Admission) -> float:
    return admission.waiting


def _sse(payload: Json) -> bytes:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


def _auth_headers(backend: Backend) -> dict[str, str]:
    return {"Authorization": f"Bearer {backend.api_key}"} if backend.api_key else {}


def _trimmed_headers(trimmed: bool) -> dict[str, str]:
    """Tell the client that older history was left out to fit the context."""
    return {"X-Context-Trimmed": "1"} if trimmed else {}


def _auto_improve(body: Json, profile: str) -> Json:
    """Give the model a structured copy of the newest user text.

    The rewrite exists only in the upstream request. The client keeps the text it
    sent, so the UI never shows the optimized copy. Short messages, image turns and
    tool calls keep their original text.

    Measured hazard (2026-12-11): with auto_improve on and the balanced profile,
    a plain "write a fibonacci function" ask was rewritten into a Task/Rules
    scaffold and the 3B model answered with just "no" (2 tokens). The scaffold
    invites a clarification question instead of code. So the template is only
    applied when the caller opts in explicitly with body["optimize_prompt"]=True;
    plain chat keeps the user's own words.
    """
    if body.get("optimize_prompt") is not True:
        return body
    messages = body.get("messages")
    if not isinstance(messages, list) or body.get("tools"):
        return body
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        ):
            return body
        text = message_text(content)
        if len(text.split()) < 3:
            return body
        try:
            improved = optimize_prompt(text, style=profile).prompt
        except ValueError:
            return body
        if improved == text:
            return body
        rewritten = [*messages[:index], {**message, "content": improved}]
        return {**body, "messages": [*rewritten, *messages[index + 1 :]]}
    return body


class Gateway:
    def __init__(self, config: GatewayConfig, client: httpx.AsyncClient) -> None:
        self.config = config
        self.client = client
        self.metrics = GatewayMetrics()
        self.cache = ResponseCache(config.cache_ttl_s, config.cache_max_entries)
        self.admissions = {
            name: Admission(b.max_concurrency, b.max_queue, b.queue_timeout_s)
            for name, b in config.backends.items()
        }
        for name, admission in self.admissions.items():
            self.metrics.init_backend(name)
            self.metrics.queue_depth.labels(name).set_function(
                functools.partial(_waiting, admission)
            )

    async def warmup(self, name: str) -> None:
        """Load the default model before the first user request. Never raises."""
        backend = self.config.backends.get(name)
        if backend is None:
            return
        body: Json = {
            "model": backend.model,
            "messages": [{"role": "user", "content": "Reply with: ready"}],
            "stream": False,
            "temperature": 0,
            "max_tokens": 1,
        }
        body = apply_sampling(body, backend.options, backend.engine)
        if backend.keep_alive:
            body["keep_alive"] = backend.keep_alive
        url = f"{backend.base_url}/chat/completions"
        if backend.ollama_native:
            # Preload without generating a reasoning trace for a one-token answer.
            body["messages"] = []
            body = to_native(body)
            url = chat_url(backend.base_url)
        with suppress(httpx.HTTPError):
            await self.client.post(
                url,
                json=body,
                headers=_auth_headers(backend),
                timeout=httpx.Timeout(120.0, connect=backend.connect_timeout_s),
            )

    async def is_available(self, backend: Backend) -> bool:
        try:
            response = await self.client.get(
                f"{backend.base_url}/models", headers=_auth_headers(backend), timeout=2.0
            )
            response.raise_for_status()
            served = {m.get("id") for m in response.json().get("data", [])}
        except (httpx.HTTPError, ValueError, AttributeError):
            return False
        # Ollama lists every pulled model; others list what they serve.
        return not served or backend.model in served

    async def list_models(self) -> Json:
        backends = self.config.backends
        available = await asyncio.gather(*(self.is_available(b) for b in backends.values()))
        data = [
            {
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": backend.engine.value,
                "label": backend.label or name,
                "upstream_model": backend.model,
                "available": up,
            }
            for (name, backend), up in zip(backends.items(), available, strict=True)
        ]
        return {"object": "list", "data": data, "default": self.config.default_backend}

    async def chat_completions(self, body: Json) -> Response:
        started = time.perf_counter()
        model_id = body.get("model") or self.config.default_backend
        backend = self.config.backends.get(model_id) if isinstance(model_id, str) else None
        if backend is None or not isinstance(model_id, str):
            known = ", ".join(self.config.backends)
            return _error(404, f"model '{model_id}' not found; available: {known}", "not_found")
        # The history budget belongs to the chosen backend: a 4096-token window
        # cannot take the text an 8192-token one can, and going over it is a hard
        # 400 from the engine (measured: one pasted file grew a chat to 10570
        # tokens and every reply in it failed). Trim to fit before the request
        # leaves the gateway.
        budget = context_budget_chars(
            self.config.max_context_chars, backend.context_tokens, body.get("max_tokens")
        )
        body, trimmed = trim_request(body, budget)
        if trimmed:
            self.metrics.context_trimmed.inc()
        if self.config.auto_improve:
            body = _auto_improve(body, self.config.improve_profile)
        # An omitted model must not collide with an explicitly different default.
        body = {**body, "model": model_id}

        # Reuse a deterministic answer before any backend does work. The key covers the
        # model, messages and sampling settings; streaming and creative calls bypass it.
        key = cache_key(body)
        if key is not None:
            cached = self.cache.get(key)
            if cached is not None:
                payload, cached_backend = cached
                self.metrics.cache.labels("hit").inc()
                return JSONResponse(
                    payload,
                    headers={
                        "X-Cache": "HIT",
                        "X-Backend": cached_backend,
                        **_trimmed_headers(trimmed),
                    },
                )
            self.metrics.cache.labels("miss").inc()

        # Try the requested backend, then its fallbacks. Only failures that happen before
        # any token is sent are retried, so a client never sees two half-answers.
        failure: Response | None = None
        for index, name in enumerate([model_id, *backend.fallbacks]):
            if failure is not None:
                self.metrics.fallbacks.labels(model_id, name).inc()
            # With a fallback available, one refused connect is enough to move on.
            # A second try only doubles the outage latency on Windows (~2s each).
            retry_connect = not (index == 0 and backend.fallbacks)
            result = await self._try_backend(
                name, body, started, key, trimmed, retry_connect=retry_connect
            )
            if not isinstance(result, _Retryable):
                return result
            failure = result.response
        assert failure is not None
        return failure

    def _apply_language_lock(
        self, body: Json, upstream: Json, backend: str, engine: Any
    ) -> Json:
        """Lock a plain llama.cpp chat reply to the user's own script(s).

        The small model invents foreign glyphs mid-sentence (the observed
        failure: Chinese/Cyrillic inside Persian). A native GBNF grammar
        forbids every script the user did not write in at decode time, for
        any language, at no download or GPU cost. Skipped for tools, image
        content, and when the user wrote plain Latin (no lock needed).
        """
        if (
            not self.config.backends[backend].language_lock
            or engine.value != "llamacpp" or upstream.get("tools") or upstream.get("grammar")
        ):
            return upstream
        messages = body.get("messages") or []
        if any(
            isinstance(m, dict)
            and isinstance(m.get("content"), list)
            and any(
                isinstance(p, dict) and p.get("type") == "image_url"
                for p in m["content"]
            )
            for m in messages
        ):
            return upstream
        text = last_user_text(messages) if isinstance(messages, list) else ""
        if not text:
            return upstream
        grammar = language_grammar(text)
        if grammar is None:
            return upstream
        out = dict(upstream)
        out["grammar"] = grammar
        return out

    async def _try_backend(
        self,
        name: str,
        body: Json,
        started: float,
        key: str | None = None,
        trimmed: bool = False,
        *,
        retry_connect: bool = True,
    ) -> Response | _Retryable:
        backend = self.config.backends[name]
        slot = await self.admissions[name].acquire()
        if slot is None:
            self.metrics.requests.labels(name, "rejected").inc()
            return _Retryable(
                _error(
                    429,
                    f"backend '{name}' is at capacity, retry shortly",
                    "rate_limited",
                    headers={"Retry-After": "1", "X-Backend": name},
                )
            )

        streaming = bool(body.get("stream"))
        stream_options = body.get("stream_options")
        client_options: Json = stream_options if isinstance(stream_options, dict) else {}
        streaming_started = False
        try:
            upstream_body = apply_sampling(
                {**body, "model": backend.model}, backend.options or {}, backend.engine
            )
            upstream_body = apply_reasoning_effort(upstream_body, backend.engine)
            upstream_body.pop("cache", None)
            upstream_body = self._apply_language_lock(body, upstream_body, name, backend.engine)
            if backend.keep_alive:
                upstream_body["keep_alive"] = backend.keep_alive
            # Draft decoding is a launch-time setting: llama.cpp takes -md when the
            # server starts, and native Ollama rejects a draft_model field outright.
            # Forwarding it per request did nothing on one engine and answered 400
            # on the other, so the gateway keeps it out of the request path.
            if streaming:
                # Always ask for usage so token counters and TPOT work for every client;
                # the relay strips it again for clients that didn't ask.
                upstream_body["stream_options"] = {**client_options, "include_usage": True}
            url = f"{backend.base_url}/chat/completions"
            if backend.ollama_native:
                try:
                    upstream_body = to_native(upstream_body)
                except (ValueError, KeyError, TypeError) as exc:
                    return _error(400, str(exc), "invalid_request_error")
                url = chat_url(backend.base_url)
            request = self.client.build_request(
                "POST",
                url,
                json=upstream_body,
                headers=_auth_headers(backend),
                timeout=httpx.Timeout(600.0, connect=backend.connect_timeout_s),
            )
            try:
                upstream = await self._send(request, retry=retry_connect)
            except httpx.HTTPError as exc:
                self.metrics.requests.labels(name, "upstream_unavailable").inc()
                return _Retryable(
                    _error(
                        502,
                        f"backend '{name}' is unreachable: {type(exc).__name__}: {exc}",
                        "upstream_unavailable",
                        headers={"X-Backend": name},
                    )
                )

            if upstream.status_code != httpx.codes.OK:
                content = await upstream.aread()
                await upstream.aclose()
                self.metrics.requests.labels(name, f"upstream_{upstream.status_code}").inc()
                lowered = content.decode("utf-8", errors="replace").lower()
                if "exceed" in lowered and "context" in lowered:
                    # Keep the engine's status (400, like OpenAI) but give the failure a
                    # stable type and a message a user can act on.
                    return _error(
                        upstream.status_code,
                        "This chat is too long for the model context. Start a new chat "
                        "or remove the large attachment, then try again.",
                        "context_overflow",
                        headers={"X-Backend": name},
                    )
                if backend.ollama_native:
                    try:
                        message = str(json.loads(content).get("error", content.decode(errors="replace")))
                    except (ValueError, AttributeError):
                        message = content.decode(errors="replace")
                    kind = "upstream_error" if upstream.status_code >= 500 else "invalid_request_error"
                    response = _error(upstream.status_code, message, kind, headers={"X-Backend": name})
                    return _Retryable(response) if upstream.status_code >= 500 else response
                response = Response(
                    content,
                    status_code=upstream.status_code,
                    media_type=upstream.headers.get("content-type"),
                    headers={"X-Backend": name},
                )
                return _Retryable(response) if upstream.status_code >= 500 else response

            if not streaming:
                try:
                    payload = json.loads(await upstream.aread())
                    if backend.ollama_native:
                        payload = CompletionAdapter(name).payload(payload, streaming=False)
                except (ValueError, KeyError, TypeError) as exc:
                    self.metrics.requests.labels(name, "upstream_error").inc()
                    return _Retryable(_error(502, str(exc), "upstream_error", headers={"X-Backend": name}))
                finally:
                    await upstream.aclose()
                self._record_usage(name, payload.get("usage"))
                self.metrics.requests.labels(name, "ok").inc()
                normalized = normalize_payload(payload, name, clean_output=backend.clean_output)
                # A fallback answer cannot stand in for a stronger requested model.
                # Incomplete replies must not poison subsequent deterministic calls.
                choices = payload.get("choices") or []
                finished = bool(choices) and all(c.get("finish_reason") == "stop" for c in choices)
                if key is not None and body.get("model") == name and finished:
                    self.cache.put(key, normalized, name)
                return JSONResponse(
                    normalized,
                    headers={
                        "X-Backend": name,
                        "X-Cache": "MISS" if key is not None else "BYPASS",
                        **_trimmed_headers(trimmed),
                    },
                )

            streaming_started = True
            return StreamingResponse(
                self._relay(
                    upstream,
                    name,
                    started,
                    slot,
                    forward_usage=bool(client_options.get("include_usage")),
                    native=backend.ollama_native,
                    clean_output=backend.clean_output,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Backend": name,
                    **_trimmed_headers(trimmed),
                },
                # Also release here: if the client disconnects before the first chunk, the
                # generator never starts and its finally block never runs.
                background=BackgroundTask(slot.release),
            )
        finally:
            if not streaming_started:
                slot.release()

    async def _send(self, request: httpx.Request, *, retry: bool = True) -> httpx.Response:
        """Send a request, retrying once if the connection could not be established.

        A connect failure means the engine never saw the request, so the retry cannot
        duplicate work. Under heavy load Docker Desktop can take seconds to connect.
        When a fallback is configured the caller disables the retry, so a refused
        primary fails over at once instead of waiting for a second connect timeout.
        """
        try:
            return await self.client.send(request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if not retry:
                raise
            return await self.client.send(request, stream=True)

    async def _relay(
        self,
        upstream: httpx.Response,
        model_id: str,
        started: float,
        slot: Slot,
        *,
        forward_usage: bool,
        native: bool = False,
        clean_output: bool = False,
    ) -> AsyncIterator[bytes]:
        """Re-emit upstream SSE chunks in the gateway's format while timing them.

        If the client disconnects, the generator is closed, which closes the upstream
        connection; llama.cpp, MLX and Ollama all stop generating when that happens.
        """
        first_at: float | None = None
        last_at: float | None = None
        usage: Json | None = None
        outcome = "ok"
        self.metrics.in_flight.labels(model_id).inc()
        try:
            if has_rust():
                # Rust core handles line splitting, JSON, normalization, usage
                # stripping and frame encoding in one call per upstream read for
                # every engine: OpenAI-style SSE for llama.cpp/MLX/OpenAI backends
                # and native Ollama NDJSON.
                async def upstream_texts() -> AsyncIterator[tuple[str, bool]]:
                    async for text in upstream.aiter_text():
                        yield text, False
                    yield "", True  # flush a final line without newline

                buffer = ""
                done = False
                sent_role = False
                tool_count = 0
                chat_id = "chatcmpl-" + uuid.uuid4().hex
                created = int(time.time())
                async for text, finished in upstream_texts():
                    if native:
                        native_result = ollama_relay_process(
                            buffer + text,
                            model_id,
                            chat_id=chat_id,
                            created=created,
                            sent_role=sent_role,
                            tool_count=tool_count,
                            clean_output=clean_output,
                            forward_usage=forward_usage,
                            finished=finished,
                        )
                        if native_result is None:  # pragma: no cover
                            break
                        buffer, frames, usage_json, done, sent_role, tool_count = native_result
                    else:
                        processed = relay_process(
                            buffer + text,
                            model_id,
                            clean_output=clean_output,
                            forward_usage=forward_usage,
                            finished=finished,
                        )
                        if processed is None:  # pragma: no cover
                            break
                        buffer, frames, usage_json, done = processed
                    if usage_json is not None:
                        usage = json.loads(usage_json)
                    for frame, has_text in frames:
                        if has_text:
                            last_at = time.perf_counter()
                            first_at = first_at or last_at
                        yield frame.encode("utf-8")
                    if done:
                        break
            else:
                async for payload in iter_payloads(upstream, native=native, model=model_id):
                    chunk = normalize_payload(payload, model_id, clean_output=clean_output)
                    if has_generated_text(chunk):
                        last_at = time.perf_counter()
                        first_at = first_at or last_at
                    usage = chunk.get("usage") or usage
                    if not forward_usage and "usage" in chunk:
                        del chunk["usage"]
                        if not chunk.get("choices"):
                            continue  # the usage-only chunk this client didn't ask for
                    yield _sse(chunk)
            yield b"data: [DONE]\n\n"
        except (httpx.HTTPError, ValueError) as exc:
            outcome = "upstream_error"
            yield _sse({"error": {"message": f"upstream stream failed: {exc}", "type": outcome}})
        except (asyncio.CancelledError, GeneratorExit):
            outcome = "cancelled"
            raise
        finally:
            slot.release()
            await upstream.aclose()
            self.metrics.in_flight.labels(model_id).dec()
            self.metrics.requests.labels(model_id, outcome).inc()
            self._record_timing(model_id, started, first_at, last_at, usage)
            self._record_usage(model_id, usage)

    def _record_timing(
        self,
        model_id: str,
        started: float,
        first_at: float | None,
        last_at: float | None,
        usage: Json | None,
    ) -> None:
        if first_at is None:
            return
        self.metrics.ttft.labels(model_id).observe(first_at - started)
        completion_tokens = (usage or {}).get("completion_tokens") or 0
        if last_at is not None and completion_tokens >= _MIN_TOKENS_FOR_TPOT:
            tpot = (last_at - first_at) / (completion_tokens - 1)
            self.metrics.tpot.labels(model_id).observe(tpot)

    def _record_usage(self, model_id: str, usage: Json | None) -> None:
        if not usage:
            return
        self.metrics.prompt_tokens.labels(model_id).inc(usage.get("prompt_tokens") or 0)
        self.metrics.output_tokens.labels(model_id).inc(usage.get("completion_tokens") or 0)


def create_app(
    config: GatewayConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    ui_dir: Path | None = None,
) -> FastAPI:
    client = httpx.AsyncClient(
        transport=transport,
        timeout=httpx.Timeout(600.0, connect=5.0),
        # Keep idle upstream connections for a minute: a chat turn that follows an
        # idle gap then reuses the socket instead of reconnecting on a busy VPS.
        limits=httpx.Limits(
            max_connections=200, max_keepalive_connections=50, keepalive_expiry=60.0
        ),
    )
    gateway = Gateway(config, client)
    agent_state = AgentState(
        Path(config.workspace_dir or "."),
        mode=config.agent_mode,
        settings_path=Path(config.settings_path) if config.settings_path else None,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        warm: list[asyncio.Task[None]] = []
        if config.warmup:
            names = (
                list(config.backends) if config.warmup_all else list(config.warmup_backends)
            )
            if config.default_backend:
                names.insert(0, config.default_backend)
            warm = [asyncio.create_task(gateway.warmup(name)) for name in dict.fromkeys(names)]
        yield
        for task in warm:
            task.cancel()
        await asyncio.gather(*warm, return_exceptions=True)
        await client.aclose()

    app = FastAPI(title="llm-gateway", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Compress the UI and non-streaming JSON for small VPS uplinks. Starlette
    # skips text/event-stream, so SSE chunks still arrive one by one.
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)
    app.state.gateway = gateway

    @app.get("/healthz")
    async def healthz() -> Json:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> Response:
        body, content_type = gateway.metrics.render()
        return Response(body, media_type=content_type)

    @app.get("/v1/models")
    async def list_models() -> Json:
        return await gateway.list_models()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "request body must be JSON", "invalid_request_error")
        if not isinstance(body, dict):
            return _error(400, "request body must be a JSON object", "invalid_request_error")
        return await gateway.chat_completions(body)

    @app.get("/v1/web/search")
    async def web_search(q: str = "", limit: int = 5) -> Response:
        query = q.strip()
        if len(query) < 2:
            return _error(400, "query must have at least 2 characters", "invalid_request_error")
        if len(query) > 400:
            return _error(400, "query is too long", "invalid_request_error")
        try:
            results = await search_web(gateway.client, query, limit)
        except (httpx.HTTPError, ValueError) as exc:
            message = f"web search failed: {type(exc).__name__}: {exc}"
            return _error(502, message, "web_search_error")
        return JSONResponse({"query": query, "results": results})

    @app.post("/v1/prompt/optimize")
    async def prompt_optimize(request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "request body must be JSON", "invalid_request_error")
        if not isinstance(body, dict) or not isinstance(body.get("prompt"), str):
            return _error(400, "prompt must be a string", "invalid_request_error")
        style = body.get("style") if isinstance(body.get("style"), str) else "balanced"
        language = body.get("language") if isinstance(body.get("language"), str) else "auto"
        try:
            result = optimize_prompt(body["prompt"], style, language)
        except ValueError as exc:
            return _error(400, str(exc), "invalid_request_error")
        return JSONResponse(result.to_dict())

    @app.get("/v1/cache/stats")
    async def cache_stats() -> Json:
        return {
            "hits": gateway.cache.hits,
            "misses": gateway.cache.misses,
            "stores": gateway.cache.stores,
            "entries": len(gateway.cache),
            "ttl_s": gateway.cache.ttl_s,
            "max_entries": gateway.cache.max_entries,
        }

    register_agent_routes(app, agent_state, gateway)

    @app.post("/v1/audio/transcribe")
    async def audio_transcribe(request: Request) -> Response:
        """Local speech-to-text. Multipart upload, or JSON with a workspace path."""
        from starlette.datastructures import UploadFile

        from llm_gateway.audio import TranscribeUnavailable, transcribe_bytes

        content_type = request.headers.get("content-type", "")
        language = "auto"
        model_size = "base"
        filename = "audio.wav"
        data = b""
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                return _error(400, "file field is required", "invalid_request_error")
            data = await upload.read()
            filename = upload.filename or filename
            language = str(form.get("language") or language)
            model_size = str(form.get("model") or model_size)
        else:
            body = await request.json()
            if not isinstance(body, dict):
                return _error(400, "request body must be a JSON object", "invalid_request_error")
            language = str(body.get("language") or language)
            model_size = str(body.get("model") or model_size)
            path_value = body.get("path")
            if isinstance(path_value, str) and path_value:
                from llm_agent.files.extract import safe_resolve

                try:
                    target = safe_resolve(Path(agent_state.workspace), path_value)
                except ValueError as exc:
                    return _error(400, str(exc), "invalid_path")
                if not target.is_file():
                    return _error(400, "audio file not found", "invalid_path")
                data = target.read_bytes()
                filename = target.name
        try:
            # Local whisper runs for seconds and may shell out for up to 300s;
            # keep the event loop free while it works.
            result = await asyncio.to_thread(transcribe_bytes, data, filename, language, model_size)
        except ValueError as exc:
            return _error(400, str(exc), "invalid_request_error")
        except TranscribeUnavailable as exc:
            return _error(501, str(exc), "not_installed")
        return JSONResponse(result)

    if ui_dir is not None and ui_dir.is_dir():
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")

    return app
