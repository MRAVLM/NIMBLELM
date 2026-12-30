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
    prefill_threads: int
    physical_batch: int
    paged_kv: bool
    chunked_prefill: bool
    prefix_cache: bool
    speculative: bool
    draft_model: str | None
    draft_tokens: int
    n_gpu_layers: int
    flash_attn: bool
    cache_reuse: int
    ctx_checkpoints: int
    mlock: bool
    numa: bool
    cpu_moe: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def params_from_id(model_id: str) -> float:
    """Read a parameter count from a model id, for example qwen3-1.7b -> 1.7."""
    match = _PARAMS_RE.search(model_id or "")
    return float(match.group(1)) if match else 3.0


def optimize(model_id: str, hw: HardwareProfile) -> OptimConfig:
    """Build a conservative, measured-first config for one model and machine."""
    params_b = params_from_id(model_id)
    gpu = hw.vram_total_gb is not None and hw.vram_total_gb > 0
    ram = hw.ram_available_gb or hw.ram_total_gb or 0.0
    threads = max(1, int(hw.cpu_physical_cores or hw.cpu_cores or 1))
    # Decode benefits from fewer threads on big.LITTLE; prefill uses all cores.
    decode_threads = max(1, min(threads, 4)) if (hw.cpu_physical_cores or 0) > 4 else threads
    prefill_threads = threads
    cpu_moe = any(tag in model_id.lower() for tag in ("moe", "a3b", "a22b", "a17b"))
    notes: list[str] = []

    def fits(bits: int, context: int) -> bool:
        est = estimate_fit(hw, params_b, quant_bits=bits, ctx=context)
        return est["fits_vram"] if gpu else est["fits_ram"]

    # Prefer quality: keep Q4_K_M and shrink context before lowering quantization.
    if gpu or ram >= 6.0:
        if fits(4, 4096):
            ctx, quant = 4096, "Q4_K_M"
            notes.append("Q4_K_M fits at 4096 context")
        elif fits(4, 2048):
            ctx, quant = 2048, "Q4_K_M"
            notes.append("Q4_K_M fits at 2048 context (reduced from 4096)")
        elif fits(3, 2048):
            ctx, quant = 2048, "Q3_K_M"
            notes.append("Q4_K_M does not fit; stepped down to Q3_K_M at 2048 context")
        else:
            ctx, quant = 2048, "Q2_K"
            notes.append("Q3_K_M does not fit; stepped down to Q2_K at 2048 context")
    else:
        if fits(4, 2048):
            ctx, quant = 2048, "Q4_K_M"
            notes.append("Q4_K_M fits at 2048 context")
        elif fits(3, 2048):
            ctx, quant = 2048, "Q3_K_M"
            notes.append("Q4_K_M does not fit; stepped down to Q3_K_M")
        else:
            ctx, quant = 2048, "Q2_K"
            notes.append("Q3_K_M does not fit; stepped down to Q2_K")

    if quant != "Q4_K_M" and ctx > 2048:
        ctx = 2048
        notes.append("context reduced to 2048 for the smaller quant")

    # A larger physical batch raises prefill throughput; keep it moderate on CPU.
    if gpu or ram >= 8.0:
        physical_batch = 512
    elif ram >= 4.0:
        physical_batch = 256
    else:
        physical_batch = 128
    kv_quant = "q8_0" if (gpu or ram < 16.0) else "f16"
    notes.append(f"threads={threads} (decode={decode_threads}, prefill={prefill_threads}), physical_batch={physical_batch}, ctx={ctx}")
    notes.append(f"KV cache {kv_quant} (quantized only when capacity helps)")
    notes.append("prefix cache enabled for the repeated system prompt")
    notes.append("speculative decoding stays off until a compatible draft and a measured gain are available")

    return OptimConfig(
        model_id=model_id,
        quant=quant,
        kv_quant=kv_quant,
        ctx=ctx,
        threads=decode_threads,
        prefill_threads=prefill_threads,
        physical_batch=physical_batch,
        paged_kv=True,
        chunked_prefill=ctx >= 8192,
        prefix_cache=True,
        speculative=False,
        draft_model=None,
        draft_tokens=0,
        n_gpu_layers=99 if gpu else 0,
        flash_attn=True,
        cache_reuse=256,
        ctx_checkpoints=4,
        mlock=False,
        numa=False,
        cpu_moe=cpu_moe,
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
        "--threads-batch",
        str(cfg.prefill_threads),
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
        "--cache-reuse",
        str(cfg.cache_reuse),
        "--ctx-checkpoints",
        str(cfg.ctx_checkpoints),
        "--cache-ram",
        "256",
    ]
    if cfg.flash_attn:
        flags += ["--flash-attn", "on"]
    if cfg.paged_kv:
        flags += ["--kv-unified"]
    if cfg.mlock:
        flags += ["--mlock"]
    if cfg.numa:
        flags += ["--numa", "distribute"]
    if cfg.cpu_moe:
        flags += ["--cpu-moe"]
    if cfg.draft_model:
        flags += ["--model-draft", cfg.draft_model, "--draft", str(cfg.draft_tokens or 4)]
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
