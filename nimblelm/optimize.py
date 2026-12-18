"""Hardware-aware optimization flow for NimbleLM.

The order follows the optimization notes in ``docs/optimization-flow.md``:
weights first, then KV cache, context and batching. Every choice is explained in
``notes`` so a result can be reviewed and reproduced.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .hardware import HardwareProfile, estimate_fit

_PARAMS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB](?:\b|-)", re.ASCII)


@dataclass(slots=True)
class OptimConfig:
    model_id: str
    quant: str
    kv_quant: str
    ctx: int
    threads: int
    physical_batch: int
    paged_kv: bool
    chunked_prefill: bool
    prefix_cache: bool
    speculative: bool
    n_gpu_layers: int
    flash_attn: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def params_from_id(model_id: str) -> float:
    """Read a parameter count from a model id, for example qwen3-1.7b -> 1.7."""
    match = _PARAMS_RE.search(model_id or "")
    return float(match.group(1)) if match else 3.0


def _pick_quant(hw: HardwareProfile, params_b: float, ctx: int) -> tuple[str, list[str]]:
    """Choose the largest 4-bit quant that fits, then step down only if needed."""
    notes: list[str] = []
    fit = estimate_fit(hw, params_b, quant_bits=4, ctx=ctx)
    if fit["fits_vram"]:
        notes.append(f"Q4_K_M fits VRAM ({fit['total_gb']} GB estimate)")
        return "Q4_K_M", notes
    if fit["fits_ram"]:
        notes.append(f"Q4_K_M fits RAM ({fit['total_gb']} GB estimate)")
        return "Q4_K_M", notes
    fit3 = estimate_fit(hw, params_b, quant_bits=3, ctx=ctx)
    if fit3["fits_ram"]:
        notes.append("Q4_K_M does not fit; stepped down to Q3_K_M")
        return "Q3_K_M", notes
    notes.append("Q3_K_M does not fit; stepped down to Q2_K")
    return "Q2_K", notes


def optimize(model_id: str, hw: HardwareProfile) -> OptimConfig:
    """Build a conservative, measured-first config for one model and machine."""
    params_b = params_from_id(model_id)
    gpu = hw.vram_total_gb is not None and hw.vram_total_gb > 0
    ram = hw.ram_available_gb or hw.ram_total_gb or 0.0
    threads = max(1, int(hw.cpu_physical_cores or hw.cpu_cores or 1))
    notes: list[str] = []

    # Start at 4K context. Drop to 2K only when the machine cannot hold it.
    ctx = 4096 if (gpu or ram >= 6.0) else 2048
    quant, quant_notes = _pick_quant(hw, params_b, ctx)
    notes.extend(quant_notes)
    if not gpu and quant != "Q4_K_M":
        ctx = min(ctx, 2048)
        notes.append("context reduced to 2048 for the smaller quant")

    # A larger physical batch raises prefill throughput; keep it moderate on CPU.
    physical_batch = 512 if (gpu or ram >= 8.0) else 256
    kv_quant = "q8_0" if (gpu or ram < 16.0) else "f16"
    notes.append(f"threads={threads}, physical_batch={physical_batch}, ctx={ctx}")
    notes.append(f"KV cache {kv_quant} (quantized only when capacity helps)")
    notes.append("prefix cache enabled for the repeated system prompt")
    notes.append("speculative decoding stays off until a compatible draft and a measured gain are available")

    return OptimConfig(
        model_id=model_id,
        quant=quant,
        kv_quant=kv_quant,
        ctx=ctx,
        threads=threads,
        physical_batch=physical_batch,
        paged_kv=True,
        chunked_prefill=ctx >= 8192,
        prefix_cache=True,
        speculative=False,
        n_gpu_layers=99 if gpu else 0,
        flash_attn=True,
        notes=notes,
    )


def to_llama_cpp_flags(cfg: OptimConfig) -> list[str]:
    """Return llama-server flags that match the config.

    ``--quant`` is not a runtime flag; the quantization is part of the GGUF file.
    ``--parallel`` is the number of request slots, not the physical batch.
    """
    flags = [
        "--ctx-size",
        str(cfg.ctx),
        "--threads",
        str(cfg.threads),
        "--batch-size",
        str(cfg.physical_batch),
        "--ubatch-size",
        str(cfg.physical_batch),
        "--parallel",
        "1",
        "--n-gpu-layers",
        str(cfg.n_gpu_layers),
        "--cache-type-k",
        cfg.kv_quant,
        "--cache-type-v",
        cfg.kv_quant,
    ]
    if cfg.flash_attn:
        flags += ["--flash-attn", "on"]
    if cfg.paged_kv:
        flags += ["--kv-unified"]
    return flags


def to_ollama_options(cfg: OptimConfig) -> dict[str, int | float | str]:
    """Return the subset of Ollama options that mirrors the chosen config."""
    options: dict[str, int | float | str] = {
        "num_ctx": cfg.ctx,
        "num_batch": cfg.physical_batch,
        "num_thread": cfg.threads,
    }
    if cfg.n_gpu_layers:
        options["num_gpu"] = cfg.n_gpu_layers
    return options
