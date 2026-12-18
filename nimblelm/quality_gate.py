"""Fail-closed comparison of inference reports, not a claim of universal quality.

Small task suites are smoke tests, never evidence of equal perplexity or general
reasoning ability. All quality-changing candidates still need representative
held-out evaluations before deployment, especially after weight quantization.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

Json = dict[str, Any]


def compare_reports(reference: Json, candidate: Json) -> Json:
    reasons: list[str] = []
    for label, report in (("reference", reference), ("candidate", candidate)):
        if report.get("measurement_valid") is not True:
            reasons.append(f"{label}: measurement was not explicitly marked valid/isolated")
        if report.get("error"):
            reasons.append(f"{label}: run contains an error")
    settings = reference.get("settings", {}), candidate.get("settings", {})
    for key in ("model", "thinking", "ctx", "rounds", "max_tokens", "tasks", "sampling", "suite_sha256"):
        values = [s.get(key) for s in settings]
        if any(value is None for value in values) or values[0] != values[1]:
            reasons.append(f"incompatible or missing comparison setting: {key}")
    rows = reference.get("results", []), candidate.get("results", [])
    indexed: list[dict[tuple[str, int], Json]] = []
    for label, results in zip(("reference", "candidate"), rows, strict=True):
        index = {(row["task"], row["iteration"]): row for row in results}
        if len(index) != len(results) or not index:
            reasons.append(f"{label}: empty results or duplicate task measurements")
        indexed.append(index)
    if indexed[0].keys() != indexed[1].keys():
        reasons.append("task coverage or repetition count differs")
    if reference.get("expected_requests") != len(rows[0]) or candidate.get("expected_requests") != len(rows[1]):
        reasons.append("incomplete task coverage (expected_requests mismatch)")
    regressions = []
    checked = 0
    baseline_passes = 0
    for key in indexed[0].keys() & indexed[1].keys():
        before, after = indexed[0][key], indexed[1][key]
        if before.get("finish_reason") not in ("stop", "tool_calls"):
            reasons.append(f"{key[0]}: reference reply is incomplete")
        if after.get("finish_reason") not in ("stop", "tool_calls"):
            reasons.append(f"{key[0]}: candidate reply is incomplete or missing a completion marker")
        if before.get("quality_pass") is not None:
            checked += 1
            baseline_passes += before.get("quality_pass") is True
            if after.get("quality_pass") is None:
                reasons.append(f"{key[0]}: candidate quality check missing")
            if before["quality_pass"] is True and after.get("quality_pass") is not True:
                regressions.append({"task": key[0], "iteration": key[1]})
    if not checked:
        reasons.append("no scored quality tasks; speed-only runs cannot pass the quality gate")
    elif not baseline_passes:
        reasons.append("reference passed no quality checks; cannot establish a usable quality baseline")
    if regressions:
        reasons.append("one or more previously passing quality checks regressed")
    cost: Json = {}
    for metric in ("wall_s", "ttft_s", "first_content_s", "decode_tok_s"):
        medians = []
        for results in rows:
            values = [r.get(metric) for r in results]
            valid = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v) and v > 0]
            medians.append(statistics.median(valid) if valid else None)
        if all(medians):
            before, after = medians
            cost[metric] = {"reference_median": before, "candidate_median": after,
                            "candidate_over_reference": round(after / before, 4)}
    return {
        "status": "rejected" if reasons else "smoke_gate_passed",
        "quality_checks_compared": checked,
        "regressions": regressions,
        "reasons": reasons,
        "cost_comparison": cost,
        "caveat": (
            "A smoke gate is not proof of unchanged general quality. Run held-out Persian/English, reasoning, "
            "code, long-context and vision/tool evals for supported use cases; measure PPL/KL for lossy compression."
        ),
    }
