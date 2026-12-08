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
    )
    _CACHED_PROFILE = prof
    return prof


def estimate_fit(
    profile: HardwareProfile, params_b: float, quant_bits: int = 4, ctx: int = 2048
) -> dict:
    """Rough memory estimate (weights + KV cache) in GB."""
    weight_gb = params_b * 1e9 * (quant_bits / 8) / (1024**3)
    # KV cache: 2 * layers * ctx * hidden (very rough; assume ~hidden/64 head)
    kv_gb = params_b * 0.02 * (ctx / 2048)  # heuristic
    total = weight_gb + kv_gb + 0.5  # runtime overhead
    fits_ram = total <= profile.ram_available_gb * 0.85
    fits_vram = profile.vram_available_gb is not None and total <= profile.vram_available_gb * 0.9
    return {
        "params_b": params_b,
        "quant_bits": quant_bits,
        "ctx": ctx,
        "weight_gb": round(weight_gb, 2),
        "kv_gb": round(kv_gb, 2),
        "total_gb": round(total, 2),
        "fits_ram": fits_ram,
        "fits_vram": fits_vram,
    }
