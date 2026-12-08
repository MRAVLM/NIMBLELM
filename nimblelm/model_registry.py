"""Model registry and selection for NimbleLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache


@dataclass(slots=True)
class ModelSpec:
    id: str
    params_b: float
    context: int
    persian: str
    license: str
    notes: str = ""
    tags: list[str] = field(default_factory=list)


MODELS: list[ModelSpec] = [
    ModelSpec("qwen3-0.6b", 0.6, 32768, "good", "Apache-2.0", "Small, fast", ["cpu", "gpu"]),
    ModelSpec("qwen3-1.7b", 1.7, 32768, "good", "Apache-2.0", "Balanced", ["cpu", "gpu"]),
    ModelSpec("qwen3-4b", 4.0, 32768, "good", "Apache-2.0", "Higher quality", ["gpu"]),
    ModelSpec("smollm2-1.7b", 1.7, 8192, "limited", "Apache-2.0", "English-first", ["cpu"]),
]


def list_models() -> list[ModelSpec]:
    return list(MODELS)


@lru_cache(maxsize=1)
def _cached_select(vram_gb: float | None, ram_gb: float) -> str:
    # Prefer GPU-fitting models on GPU profiles; smaller RAM-fitting models on CPU-only.
    if vram_gb is not None and vram_gb >= 4:
        for m in sorted(MODELS, key=lambda x: -x.params_b):
            if m.params_b <= vram_gb / 2.0:
                return m.id
    # CPU-only: pick largest that fits in RAM (with headroom).
    for m in sorted(MODELS, key=lambda x: -x.params_b):
        if m.params_b * 1.2 <= ram_gb / 4.0:
            return m.id
    return MODELS[0].id


def select(profile) -> ModelSpec:
    vram = getattr(profile, "vram_total_gb", None)
    ram = getattr(profile, "ram_total_gb", 8.0)
    mid = _cached_select(vram, ram)
    return next(m for m in MODELS if m.id == mid)


def recommend(profile) -> dict:
    m = select(profile)
    return {"model": m.id, "params_b": m.params_b, "context": m.context, "persian": m.persian}
