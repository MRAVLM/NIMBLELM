from __future__ import annotations

from copy import deepcopy

from nimblelm.quality_gate import compare_reports


def report() -> dict:
    return {
        "measurement_valid": True,
        "expected_requests": 1,
        "settings": {"model": "m", "thinking": "on", "ctx": 8192, "rounds": 1, "max_tokens": 2048,
                     "tasks": "all", "sampling": {"temperature": 0}, "suite_sha256": "same-suite"},
        "results": [{"task": "math", "iteration": 0, "quality_pass": True, "finish_reason": "stop",
                     "wall_s": 2, "ttft_s": 0.1, "first_content_s": 1, "decode_tok_s": 50}],
    }


def test_unchanged_quality_can_pass_smoke_gate() -> None:
    candidate = deepcopy(report())
    candidate["results"][0]["wall_s"] = 1
    result = compare_reports(report(), candidate)
    assert result["status"] == "smoke_gate_passed"
    assert result["cost_comparison"]["wall_s"]["candidate_over_reference"] == 0.5


def test_a_faster_but_weaker_candidate_is_rejected() -> None:
    candidate = deepcopy(report())
    candidate["results"][0].update(quality_pass=False, wall_s=0.001)
    assert compare_reports(report(), candidate)["status"] == "rejected"


def test_disabling_thinking_does_not_masquerade_as_lossless_speedup() -> None:
    candidate = deepcopy(report())
    candidate["settings"]["thinking"] = "off"
    assert compare_reports(report(), candidate)["status"] == "rejected"


def test_contaminated_or_incomplete_measurements_are_rejected() -> None:
    for change in ({"measurement_valid": False}, {"expected_requests": 2}, {"error": "timeout"}):
        candidate = {**report(), **change}
        assert compare_reports(report(), candidate)["status"] == "rejected"


def test_speed_only_runs_cannot_approve_quality() -> None:
    reference = report()
    reference["results"][0]["quality_pass"] = None
    assert compare_reports(reference, reference)["status"] == "rejected"


def test_changed_task_suite_and_token_limit_are_rejected() -> None:
    for key, value in (("max_tokens", 128), ("suite_sha256", "other"), ("ctx", 2048)):
        candidate = deepcopy(report())
        candidate["settings"][key] = value
        assert compare_reports(report(), candidate)["status"] == "rejected"
