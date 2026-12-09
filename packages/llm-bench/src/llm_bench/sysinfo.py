from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass


@dataclass
class SystemInfo:
    cpu: str
    memory_gb: float
    gpu: str | None
    os: str


def collect_system_info() -> SystemInfo:
    cpu = platform.processor() or "unknown"
    try:
        import psutil

        memory_gb = psutil.virtual_memory().total / (1024**3)
    except ImportError:
        memory_gb = 0.0
    gpu = None
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        if result.returncode == 0:
            gpu = result.stdout.strip()
    except FileNotFoundError:
        pass
    return SystemInfo(cpu=cpu, memory_gb=round(memory_gb, 1), gpu=gpu, os=platform.system())
