from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from llm_evals.reply import Reply
from llm_evals.report import macro_average, paired, shared_tasks, task_order, to_markdown
from llm_evals.results import BackendInfo, EvalReport, ItemResult, SuiteInfo

T0 = datetime(2026, 1, 1, tzinfo=UTC)

def _item(backend: str, task: str, item_id: str, passed: bool, **extra: object) -> ItemResult:
    suite = task.split("/")[0]
    fields: dict[str, object] = {
        "reply": Reply(content=f"reply to {item_id}", completion_tokens=10),
        "reason": None if passed else "expected 1, got 2",
        **extra,
    }
    return ItemResult.model_validate(
        {
            "backend": backend,
            "suite": suite,
            "task": task,
            "item_id": item_id,
            "prompt": "p",
            "passed": passed,
            "latency_s": 1.5,
            **fields,
        }
    )

def _report(
    backend: str, results: dict[str, list[bool]], *, minutes: int = 0, fingerprint: str = "abc"
) -> EvalReport:
    report = EvalReport(
        created_at=T0 + timedelta(minutes=minutes),
        tool_version="0.1.0",
        system={"cpu": "Test CPU", "memory_gb": 16.0, "os": "TestOS"},
        backends={
            backend: BackendInfo(
                label=f"{backend} label",
                model="m",
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                max_tokens=1024,
                temperature=0,
            )
        },
        suites={
            "math": SuiteInfo(kind="math", items=10, fingerprint=fingerprint, tasks=["math"]),
            "json": SuiteInfo(
                kind="json",
                items=4,
                fingerprint="def",
                tasks=["json/prompted", "json/constrained"],
            ),
        },
    )
    report.add(
        _item(backend, task, f"{task}-{i}", ok)
        for task, oks in results.items()
        for i, ok in enumerate(oks)
    )
    return report


BASE = _report("base", {"math": [True, False, True], "json/prompted": [True], "json/constrained": [False]})


def test_summary_and_macro() -> None:
    summary = BASE.summary("base", "math")
    assert summary is not None
    assert (summary.n, summary.passed, summary.errors) == (3, 2, 0)
    assert summary.accuracy == pytest.approx(2 / 3)
    assert summary.ci_low < 2 / 3 < summary.ci_high
    assert summary.checks == {"format": {"passed": 2, "total": 2}}
    assert summary.completion_tokens_mean == 10.0
    assert summary.latency_p50_s == 1.5
    assert summary.latency_p95_s == 1.5
    assert macro_average(BASE, "base") == pytest.approx(0.5)


def test_paired_and_shared_tasks() -> None:
    other = _report("other", {"math": [False, True, True], "json/prompted": [True]})
    delta = paired(BASE, "base", "other")
    assert len(delta) == 4
    assert [d.passed_base for d in delta] == [True, False, True, True]
    assert [d.passed_other for d in delta] == [False, True, True, True]
    assert shared_tasks(BASE, "base", "other") == ["json/prompted", "math"]
    assert task_order(BASE) == ["json/prompted", "json/constrained", "math"]


def test_merge_and_mismatched() -> None:
    merged = EvalReport.merge([BASE, _report("other", {"math": [True]}, minutes=5)])
    assert set(merged.backends) == {"base", "other"}
    assert merged.created_at == BASE.created_at
    assert len(merged.items) == 7
    assert merged.items[-1].backend == "other"
    with pytest.raises(ValueError, match="different tool_version"):
        EvalReport.merge([BASE, _report("other", {"math": [True]}, minutes=5, tool_version="x")])
    with pytest.raises(ValueError, match="different system info"):
        EvalReport.merge([BASE, _report("other", {"math": [True]}, minutes=5, system={"cpu": "Other"})])
    with pytest.raises(ValueError, match="backend 'base' appears twice"):
        EvalReport.merge([BASE, BASE])
    other_version = _report("other", {"math": [True]}, fingerprint="xyz")
    with pytest.raises(ValueError, match="suite 'math' differs"):
        EvalReport.merge([BASE, other_version])
    with pytest.raises(ValueError, match="nothing to merge"):
        EvalReport.merge([])


def test_failure_cells_are_escaped() -> None:
    report = _report("base", {"math": [True]})
    report.add(
        [
            _item(
                "base",
                "math",
                "x",
                False,
                reason="no <<title>> | here",
                reply=Reply(content="a | b\n`code`\n\nend"),
            )
        ]
    )
    markdown = to_markdown(report)
    assert "| `x` | no &lt;&lt;title&gt;&gt; \\| here | `a \\| b \u23ce 'code' \u23ce end` |" in markdown


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    BASE.save(path)
    assert EvalReport.load(path) == BASE
