"""Model registry and selection for NimbleLM."""

from __future__ import annotations

from dataclasses import dataclass, field

from .hardware import estimate_fit


@dataclass(slots=True)
class ModelSpec:
    id: str
    params_b: float
    context: int
    persian: str
    license: str
    notes: str = ""
    tags: list[str] = field(default_factory=list)
    family: str = ""
    layers: int | None = None
    hidden_size: int | None = None
    num_heads: int | None = None
    num_kv_heads: int | None = None
    head_dim: int | None = None
    native_context: int | None = None
    license_spdx: str = ""
    sha256: str = ""
    backends: list[str] = field(default_factory=list)
    capabilities: dict = field(default_factory=dict)
    persian_score: float | None = None
    english_score: float | None = None
    multilingual_score: float | None = None
    mobile_score: float | None = None
    draft_model: str = ""


MODELS: list[ModelSpec] = [
    ModelSpec(
        "qwen3-0.6b",
        0.6,
        32768,
        "good",
        "Apache-2.0",
        "Small, fast",
        ["cpu", "gpu"],
        family="qwen3",
        layers=28,
        hidden_size=1024,
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        native_context=32768,
        license_spdx="Apache-2.0",
        backends=["ollama", "llama.cpp"],
        capabilities={"text": True, "json": True, "tools": True},
        persian_score=0.7,
        english_score=0.8,
        multilingual_score=0.75,
        mobile_score=0.9,
        draft_model="",
    ),
    ModelSpec(
        "qwen3-1.7b",
        1.7,
        32768,
        "good",
        "Apache-2.0",
        "Balanced",
        ["cpu", "gpu"],
        family="qwen3",
        layers=28,
        hidden_size=2048,
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        native_context=32768,
        license_spdx="Apache-2.0",
        backends=["ollama", "llama.cpp"],
        capabilities={"text": True, "json": True, "tools": True},
        persian_score=0.75,
        english_score=0.85,
        multilingual_score=0.8,
        mobile_score=0.5,
        draft_model="qwen3-0.6b",
    ),
    ModelSpec(
        "qwen3-4b",
        4.0,
        32768,
        "good",
        "Apache-2.0",
        "Higher quality",
        ["gpu"],
        family="qwen3",
        layers=36,
        hidden_size=2560,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        native_context=32768,
        license_spdx="Apache-2.0",
        backends=["ollama", "llama.cpp"],
        capabilities={"text": True, "json": True, "tools": True},
        persian_score=0.8,
        english_score=0.9,
        multilingual_score=0.85,
        mobile_score=0.1,
        draft_model="qwen3-0.6b",
    ),
    ModelSpec(
        "qwen2.5-3b",
        3.0,
        32768,
        "good",
        "Apache-2.0",
        "Persian default",
        ["cpu", "gpu"],
        family="qwen2.5",
        layers=36,
        hidden_size=2048,
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        native_context=32768,
        license_spdx="Apache-2.0",
        backends=["ollama", "llama.cpp"],
        capabilities={"text": True, "json": True},
        persian_score=0.8,
        english_score=0.85,
        multilingual_score=0.8,
        mobile_score=0.2,
        draft_model="qwen2.5-0.5b",
    ),
    ModelSpec(
        "qwen2.5-0.5b",
        0.5,
        32768,
        "limited",
        "Apache-2.0",
        "Draft model",
        ["cpu", "gpu"],
        family="qwen2.5",
        layers=24,
        hidden_size=896,
        num_heads=14,
        num_kv_heads=2,
        head_dim=64,
        native_context=32768,
        license_spdx="Apache-2.0",
        backends=["ollama", "llama.cpp"],
        capabilities={"text": True},
        mobile_score=1.0,
    ),
    ModelSpec(
        "smollm2-1.7b",
        1.7,
        8192,
        "limited",
        "Apache-2.0",
        "English-first",
        ["cpu"],
        family="smollm2",
        layers=24,
        hidden_size=2048,
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        native_context=8192,
        license_spdx="Apache-2.0",
        backends=["llama.cpp"],
        capabilities={"text": True},
        english_score=0.8,
        persian_score=0.4,
        mobile_score=0.6,
    ),
]


def list_models() -> list[ModelSpec]:
    return list(MODELS)


def _variant(m: ModelSpec) -> str:
    if m.params_b <= 0.5:
        return "micro"
    if m.params_b <= 1.7:
        return "small"
    return "base"


def select(profile) -> list[dict]:
    vram = getattr(profile, "vram_available_gb", None)
    if vram is None:
        vram = getattr(profile, "vram_total_gb", None)
    gpu = vram is not None
    ranked = []
    for m in MODELS:
        est = estimate_fit(
            profile,
            m.params_b,
            4,
            2048,
            layers=m.layers,
            kv_heads=m.num_kv_heads,
            head_dim=m.head_dim,
        )
        ranked.append({"model": m, "estimate": est})
    if gpu:
        ranked.sort(key=lambda x: (0 if x["estimate"]["fits_vram"] else 1, -x["model"].params_b))
    else:
        ranked.sort(key=lambda x: (0 if x["estimate"]["fits_ram"] else 1, x["model"].params_b))
    return ranked


def explain_fit(model: ModelSpec, profile, ctx: int = 2048, quant_bits: int = 4) -> dict:
    est = estimate_fit(
        profile,
        model.params_b,
        quant_bits,
        ctx,
        layers=model.layers,
        kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
    )
    return {"model": model.id, "estimate": est}


def select_model(profile, task: str = "chat", persian_required: bool = False) -> dict:
    ranked = select(profile)
    if persian_required:
        for item in ranked:
            if item["model"].persian in ("good", "excellent"):
                return {
                    "model": item["model"].id,
                    "reason": "Persian quality is good and the model fits.",
                    "estimate": item["estimate"],
                }
    top = ranked[0]
    return {
        "model": top["model"].id,
        "reason": "Best fit for this hardware.",
        "estimate": top["estimate"],
    }


def recommend(profile) -> dict:
    ranked = select(profile)
    top = ranked[0]
    m = top["model"]
    return {
        "model": m.id,
        "variant": _variant(m),
        "params_b": m.params_b,
        "context": m.context,
        "persian": m.persian,
        "estimate": top["estimate"],
    }
