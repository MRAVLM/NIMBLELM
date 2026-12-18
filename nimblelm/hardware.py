"""Hardware detection and resource estimation for NimbleLM.

Detects CPU, RAM, GPU/VRAM, disk and available acceleration backends so the
runtime can pick a model + quantization + context size that actually fits.
"""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(slots=True)
class HardwareProfile:
    os: str
    arch: str
    cpu_model: str
    cpu_cores: int
    ram_total_gb: float
    ram_available_gb: float
    gpu_model: str | None
    vram_total_gb: float | None
    vram_available_gb: float | None
    backends: list[str]
    disk_free_gb: float
    cpu_physical_cores: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _cpu_model() -> str:
    try:
        # Linux
        with Path("/proc/cpuinfo").open() as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except FileNotFoundError:
        pass
    try:
        import subprocess

        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or "unknown"


def _ram() -> tuple[float, float]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total / (1024**3), vm.available / (1024**3)
    except ImportError:
        pass
    # Fallback via /proc/meminfo
    try:
        info = {}
        with Path("/proc/meminfo").open() as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k.strip()] = int(v.strip().split()[0])
        total = info.get("MemTotal", 0) / (1024**2)
        avail = info.get("MemAvailable", info.get("MemFree", 0)) / (1024**2)
        return total, avail
    except FileNotFoundError:
        return 0.0, 0.0


def _gpu() -> tuple[str | None, float | None, float | None]:
    # Try torch first
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total = props.total_memory / (1024**3)
            free = total - (torch.cuda.memory_reserved(0) / (1024**3))
            return props.name, total, free
    except Exception:
        pass
    # Try nvidia-smi
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            name, total, free = [x.strip() for x in out.splitlines()[0].split(",")]
            return name, float(total) / 1024.0, float(free) / 1024.0
    except Exception:
        pass
    return None, None, None


def _backends() -> list[str]:
    backends = ["cpu"]
    try:
        import torch

        if torch.cuda.is_available():
            backends.append("cuda")
    except Exception:
        pass
    # Fall back to nvidia-smi when torch is unavailable.
    if "cuda" not in backends:
        try:
            import subprocess

            r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                backends.append("cuda")
        except Exception:
            pass
    # llama.cpp presence
    if shutil.which("llama-cli") or shutil.which("llama-server"):
        backends.append("llama.cpp")
    # MLX (macOS)
    try:
        import mlx  # noqa: F401

        backends.append("mlx")
    except Exception:
        pass
    return backends


_CACHED_PROFILE: HardwareProfile | None = None


def detect(force: bool = False) -> HardwareProfile:
    global _CACHED_PROFILE
    if _CACHED_PROFILE is not None and not force:
        return _CACHED_PROFILE
    ram_total, ram_avail = _ram()
    gpu_name, vram_total, vram_avail = _gpu()
    disk = shutil.disk_usage(str(Path.cwd()))
    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or 0
    except ImportError:
        physical = 0
    physical = physical or max(1, (os.cpu_count() or 2) // 2)
    prof = HardwareProfile(
        os=platform.system(),
        arch=platform.machine(),
        cpu_model=_cpu_model(),
        cpu_cores=os.cpu_count() or 1,
        ram_total_gb=round(ram_total, 2),
        ram_available_gb=round(ram_avail, 2),
        gpu_model=gpu_name,
        vram_total_gb=None if vram_total is None else round(vram_total, 2),
        vram_available_gb=None if vram_avail is None else round(vram_avail, 2),
        backends=_backends(),
        disk_free_gb=round(disk.free / (1024**3), 2),
        cpu_physical_cores=physical,
    )
    _CACHED_PROFILE = prof
    return prof


def _kv_gb(
    params_b: float, ctx: int, layers: int | None, kv_heads: int | None, head_dim: int | None
) -> float:
    """Estimate KV cache size in GB.

    With architecture fields: 2 (K and V) * layers * kv_heads * head_dim * ctx * 2 bytes.
    Without them: a coarse heuristic that scales with model size and context.
    """
    if layers and kv_heads and head_dim:
        kv_bytes = 2 * layers * kv_heads * head_dim * ctx * 2
        return kv_bytes / (1024**3)
    return params_b * 0.02 * (ctx / 2048)


def estimate_fit(
    profile: HardwareProfile,
    params_b: float,
    quant_bits: int = 4,
    ctx: int = 2048,
    layers: int | None = None,
    kv_heads: int | None = None,
    head_dim: int | None = None,
    kv_bytes_per_value: int = 2,
) -> dict:
    """Estimate memory fit (weights + KV cache + overhead) in GB.

    Pass layers/kv_heads/head_dim for a real KV estimate. Omit them for the
    coarse heuristic used by small models with unknown architecture.
    """
    weight_gb = params_b * 1e9 * (quant_bits / 8) / (1024**3)
    kv_gb = _kv_gb(params_b, ctx, layers, kv_heads, head_dim)
    if kv_bytes_per_value != 2 and layers and kv_heads and head_dim:
        kv_gb = (2 * layers * kv_heads * head_dim * ctx * kv_bytes_per_value) / (1024**3)
    overhead_gb = 0.5
    total = weight_gb + kv_gb + overhead_gb
    fits_ram = total <= profile.ram_available_gb * 0.85
    fits_vram = profile.vram_available_gb is not None and total <= profile.vram_available_gb * 0.9
    return {
        "params_b": params_b,
        "quant_bits": quant_bits,
        "ctx": ctx,
        "weight_gb": round(weight_gb, 2),
        "kv_gb": round(kv_gb, 2),
        "overhead_gb": overhead_gb,
        "total_gb": round(total, 2),
        "fits_ram": fits_ram,
        "fits_vram": fits_vram,
    }


def explain_fit(estimate: dict, profile: HardwareProfile) -> str:
    """Explain an estimate in one short sentence."""
    total = estimate.get("total_gb", 0)
    if estimate.get("fits_vram"):
        return f"Fits GPU memory. Total estimate {total} GB."
    if estimate.get("fits_ram"):
        return f"Fits RAM, not GPU memory. Total estimate {total} GB."
    return (
        f"Does not fit. Total estimate {total} GB. "
        "Use a smaller model, lower context, or stronger quantization."
    )
