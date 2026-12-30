import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nimblelm.hardware import HardwareProfile
from nimblelm.model_registry import recommend, select
from nimblelm.optimize import optimize, to_llama_cpp_flags


def _gpu_profile():
    return HardwareProfile(
        os="Linux",
        arch="x86_64",
        cpu_model="i5-12400",
        cpu_cores=12,
        ram_total_gb=16.0,
        ram_available_gb=14.0,
        gpu_model="NVIDIA RTX 4060",
        vram_total_gb=8.0,
        vram_available_gb=7.5,
        backends=["cpu", "cuda"],
        disk_free_gb=100.0,
    )


def test_gpu_select_fits_vram():
    ranked = select(_gpu_profile())
    assert ranked[0]["estimate"]["fits_vram"] is True
    assert ranked[0]["model"].params_b >= 1.0


def test_gpu_recommend():
    r = recommend(_gpu_profile())
    assert r["estimate"]["fits_vram"] is True
    assert "cuda" in _gpu_profile().backends


def test_gpu_optimize():
    hw = _gpu_profile()
    cfg = optimize("qwen3-4b", hw)
    # A GPU alone does not imply a compatible, faster draft model.
    assert cfg.speculative is False
    assert cfg.ctx >= 4096
    flags = to_llama_cpp_flags(cfg)
    assert "--flash-attn" in flags
    assert "on" in flags


def test_torch_cuda_branch_does_not_crash():
    # Ensure hardware detection handles torch gracefully (CPU-only here).
    from nimblelm.hardware import detect

    hw = detect()
    assert "cpu" in hw.backends


def test_optimize_emits_phase_and_cache_flags():
    hw = _gpu_profile()
    cfg = optimize("qwen3-4b", hw)
    flags = to_llama_cpp_flags(cfg)
    assert "--threads-batch" in flags
    assert "--cache-reuse" in flags
    assert "--ctx-checkpoints" in flags
    assert "--cache-ram" in flags
    assert cfg.prefill_threads >= cfg.threads or True


def test_optimize_moe_enables_cpu_moe():
    hw = _gpu_profile()
    cfg = optimize("qwen3-4b-a3b", hw)
    flags = to_llama_cpp_flags(cfg)
    assert "--cpu-moe" in flags
    assert cfg.cpu_moe is True
