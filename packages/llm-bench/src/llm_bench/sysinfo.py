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


@dataclass
class GpuTelemetry:
    vram_peak_mib: int | None = None
    power_mean_w: float | None = None
    power_peak_w: float | None = None
    util_mean_pct: float | None = None


def _parse_smi_sample(sample: str) -> tuple[int, float | None, float] | None:
    # Expected: "vram_mib, power_w, util_pct" with [N/A] allowed for power.
    parts = [p.strip() for p in sample.split(",")]
    if len(parts) != 3:
        return None
    try:
        vram = int(float(parts[0]))
    except ValueError:
        return None
    power_str = parts[1]
    if power_str.upper() in ("[N/A]", "N/A", ""):
        power = None
    else:
        try:
            power = float(power_str)
        except ValueError:
            return None
    try:
        util = float(parts[2])
    except ValueError:
        return None
    return vram, power, util


@dataclass
class GpuMonitor:
    """Sample peak VRAM, power and utilisation for the duration of a level."""

    enabled: bool = True
    telemetry: GpuTelemetry | None = None

    def __enter__(self) -> GpuMonitor:
        if self.enabled:
            self.telemetry = self._collect()
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def sample(self) -> GpuTelemetry | None:
        return self._collect() if self.enabled else None

    def _collect(self) -> GpuTelemetry | None:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,power.draw,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        sample = _parse_smi_sample(result.stdout.strip())
        if sample is None:
            return None
        vram, power, util = sample
        return GpuTelemetry(
            vram_peak_mib=vram,
            power_mean_w=power,
            power_peak_w=power,
            util_mean_pct=util,
        )


def collect_system_info() -> SystemInfo:
    cpu = platform.processor() or "unknown"
    try:
        import psutil

        memory_gb = psutil.virtual_memory().total / (1024**3)
    except ImportError:
        memory_gb = 0.0
    gpu = None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            gpu = result.stdout.strip()
    except FileNotFoundError:
        pass
    return SystemInfo(cpu=cpu, memory_gb=round(memory_gb, 1), gpu=gpu, os=platform.system())
