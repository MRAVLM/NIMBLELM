"""Optimization flow for NimbleLM: config-driven, measured."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .hardware import HardwareProfile


@dataclass(slots=True)
class OptimConfig:
    model_id: str
    quant: str
    ctx: int
    n_gpu_layers: int
    threads: int
    batch_size: int
    kv_cache_type: str
    flash_attn: bool
    speculative: bool

    def to_dict(self) -> dict:
        return asdict(self)


def optimize(model_id: str, hw: HardwareProfile) -> OptimConfig:
    vram = hw.vram_total_gb
    ram = hw.ram_available_gb
    gpu = vram is not None
    if gpu and (vram or 0) >= 6:
        quant = "Q4_K_M"
        ngl = 99
    elif gpu:
        quant = "Q4_K_M"
        ngl = 99
    else:
        quant = "Q4_K_M"
        ngl = 0
    ctx = 4096 if (ram or 0) >= 8 else 2048
    threads = (hw.cpu_cores or 4)
    batch = 4 if (ram or 0) >= 8 else 2
    kv = "q8_0" if gpu else "f16"
    flash = True
    spec = False
    return OptimConfig(
        model_id=model_id,
        quant=quant,
        ctx=ctx,
        n_gpu_layers=ngl,
        threads=threads,
        batch_size=batch,
        kv_cache_type=kv,
        flash_attn=flash,
        speculative=spec,
    )


def to_llama_cpp_flags(cfg: OptimConfig) -> list[str]:
    flags = ["--quant", cfg.quant, "--ctx-size", str(cfg.ctx)]
    flags += ["--n-gpu-layers", str(cfg.n_gpu_layers)]
    flags += ["--threads", str(cfg.threads), "--parallel", str(cfg.batch_size)]
    flags += ["--cache-type-k", cfg.kv_cache_type, "--cache-type-v", cfg.kv_cache_type]
    if cfg.flash_attn:
        flags += ["--flash-attn", "on"]
    return flags
