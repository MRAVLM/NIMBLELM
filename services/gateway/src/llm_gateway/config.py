"""Gateway configuration: the upstream backends clients can address by name."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EngineKind(StrEnum):
    """Which server sits behind a backend; decides how engine quirks are translated."""

    LLAMACPP = "llamacpp"
    VULKAN = "vulkan"
    MLX = "mlx"
    OLLAMA = "ollama"
    OPENAI = "openai"  # any spec-compliant server or hosted API


class Backend(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = ""
    engine: EngineKind
    base_url: str = Field(description="Upstream base URL including /v1.")
    model: str = Field(description="Model id the upstream server expects.")
    ollama_native: bool = Field(
        default=False,
        description="Use /api/chat with an OpenAI response adapter so Ollama runtime options really apply.",
    )
    language_lock: bool = Field(
        default=False, description="Opt in to a script-restricting llama.cpp grammar; may limit valid answers.",
    )
    clean_output: bool = Field(
        default=False, description="Opt in to legacy foreign-script removal. Disabled to preserve model output.",
    )
    draft_model: str | None = Field(
        default=None,
        description=(
            "Documentation only: the draft model the launch script should pair with this "
            "backend. llama.cpp takes it as -md at startup and the gateway never sends it "
            "per request."
        ),
    )
    draft_num_predict: int | None = Field(
        default=None,
        ge=0,
        description="Documentation only: draft tokens per step for the launch script.",
    )
    api_key_env: str | None = None
    keep_alive: str | None = Field(
        default=None, description="Ollama keep-alive duration, for example '30m'."
    )
    options: dict[str, Any] = Field(
        default_factory=dict,
        description="Engine options merged into the request, such as num_ctx or num_batch.",
    )
    context_tokens: int = Field(
        default=0,
        ge=0,
        description=(
            "Context window in tokens, so the gateway trims history to fit. 0 means "
            "unknown: only max_context_chars applies."
        ),
    )
    max_concurrency: int | None = Field(
        default=None, ge=1, description="Requests admitted at once; None means unlimited."
    )
    max_queue: int = Field(default=0, ge=0, description="Requests allowed to wait for a slot.")
    queue_timeout_s: float = Field(default=30.0, gt=0, description="Longest wait for a slot.")
    connect_timeout_s: float = Field(
        default=5.0, gt=0, description="TCP connect timeout; one retry on connect failure."
    )
    fallbacks: list[str] = Field(
        default_factory=list,
        description="Backends to try, in order, if this one is unreachable, full or failing.",
    )

    @field_validator("base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @model_validator(mode="after")
    def _native_engine(self) -> Backend:
        if self.ollama_native and self.engine is not EngineKind.OLLAMA:
            raise ValueError("ollama_native requires engine: ollama")
        # Native Ollama has no draft-model path and rejects the field, so a config
        # that asks for one would fail every request with a 400. Fail at load instead.
        if self.ollama_native and (self.draft_model or self.draft_num_predict is not None):
            raise ValueError(
                "ollama_native has no draft-model support; start llama-server with -md for "
                "speculative decoding and point a llamacpp backend at it"
            )
        return self

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None


class GatewayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backends: dict[str, Backend] = Field(min_length=1)
    default_backend: str | None = None
    max_context_chars: int = Field(
        default=24000, ge=0, description="History character budget sent to a backend; 0 disables."
    )
    cache_ttl_s: float = Field(
        default=300.0, ge=0, description="Seconds to keep deterministic non-streaming replies."
    )
    cache_max_entries: int = Field(
        default=128, ge=0, description="Maximum cached non-streaming replies; 0 disables."
    )
    warmup: bool = Field(
        default=False,
        description=(
            "Send one tiny request to the default backend at startup, so the model is loaded."
        ),
    )
    auto_improve: bool = Field(
        default=False,
        description=(
            "Rewrite the newest user text into a structured prompt before it goes to "
            "the model. The client keeps its own text and never sees the rewrite."
        ),
    )
    improve_profile: str = Field(
        default="balanced",
        description="Style used by auto_improve: balanced, concise, detailed, code or analysis.",
    )
    warmup_backends: list[str] = Field(
        default_factory=list,
        description=(
            "Extra backends to preload at startup when warmup is on. Warm the ones the "
            "router can pick, so the first question does not wait for a model load."
        ),
    )
    warmup_all: bool = Field(
        default=False,
        description=(
            "With warmup on, also load every other backend. Models then stay warm when the "
            "user switches model, so the first reply does not wait for a load."
        ),
    )
    workspace_dir: str | None = Field(
        default=None,
        description="Root folder for Agent file tools. Empty means the current folder.",
    )
    agent_mode: str = Field(default="agent", description="ask, plan, agent, or auto.")
    memory_path: str | None = Field(
        default=None,
        description="Memory file path. Empty means .nimblelm/memory.jsonl in the workspace.",
    )
    skills_dir: str | None = Field(
        default=None,
        description="Skills folder. Empty means skills/ in the workspace.",
    )
    settings_path: str | None = Field(
        default=None,
        description="Settings file. Empty means .nimblelm/settings.json in the workspace.",
    )

    @model_validator(mode="after")
    def _references_exist(self) -> GatewayConfig:
        if self.default_backend is not None and self.default_backend not in self.backends:
            raise ValueError(
                f"default_backend '{self.default_backend}' is not a configured backend"
            )
        for name in self.warmup_backends:
            if name not in self.backends:
                raise ValueError(f"warmup_backends has an unknown backend '{name}'")
        for name, backend in self.backends.items():
            for fallback in backend.fallbacks:
                if fallback == name or fallback not in self.backends:
                    raise ValueError(f"backend '{name}' has an invalid fallback '{fallback}'")
        return self

    @classmethod
    def load(cls, path: Path) -> GatewayConfig:
        with path.open(encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))
