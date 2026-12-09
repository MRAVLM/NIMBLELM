import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nimblelm.hardware import HardwareProfile
from nimblelm.model_registry import recommend, select


def _gpu_profile():
    return HardwareProfile(
        os="Linux",
        arch="x86_64",
        cpu_model="i5",
        cpu_cores=6,
        ram_total_gb=16.0,
        ram_available_gb=14.0,
        gpu_model="RTX 4060",
        vram_total_gb=8.0,
        vram_available_gb=7.5,
        backends=["cpu", "cuda"],
        disk_free_gb=100.0,
    )


def _cpu_profile():
    return HardwareProfile(
        os="Linux",
        arch="x86_64",
        cpu_model="i5",
        cpu_cores=4,
        ram_total_gb=16.0,
        ram_available_gb=14.0,
        gpu_model=None,
        vram_total_gb=None,
        vram_available_gb=None,
        backends=["cpu"],
        disk_free_gb=100.0,
    )


def test_gpu_prefers_larger_fit():
    ranked = select(_gpu_profile())
    # On GPU, should prefer a model that fits VRAM and is larger than micro.
    assert ranked[0]["estimate"]["fits_vram"] is True
    assert ranked[0]["model"].params_b >= 1.0


def test_cpu_prefers_smaller():
    ranked = select(_cpu_profile())
    # On CPU-only, top should be a small model (<=1.7B).
    assert ranked[0]["model"].params_b <= 1.7


def test_recommend_gpu():
    r = recommend(_gpu_profile())
    assert r["estimate"]["fits_vram"] is True
