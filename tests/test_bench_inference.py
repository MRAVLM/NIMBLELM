from __future__ import annotations

import runpy
from pathlib import Path


def benchmark_functions() -> dict:
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "bench_inference.py"))


def test_unavailable_power_does_not_discard_memory_samples() -> None:
    summary = benchmark_functions()["gpu_summary"]("2000, [N/A], 45\n2200, [N/A], 46.5\n")
    assert summary["device_memory_peak_mib"] == 2200
    assert summary["device_power_mean_w"] is None
    assert summary["device_temperature_peak_c"] == 46.5


def test_incomplete_answers_do_not_pass_quality_checks() -> None:
    check = benchmark_functions()["check_answer"]
    assert check({"exact": "14"}, "14", True)
    assert not check({"exact": "14"}, "14", False)


def test_code_quality_check_never_executes_generated_code() -> None:
    check = benchmark_functions()["check_answer"]
    assert check({"code": True}, "def add(a, b):\n    return a + b", True)
    assert not check({"code": True}, "def add(a, b):\n    return a - b", True)
