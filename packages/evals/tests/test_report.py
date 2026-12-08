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
