"""Compare the Rust core with the pure-Python reference on real hot paths.

Run from the repository root after building the extension (scripts/build_rust.sh):

    python scripts/bench_rust_core.py
"""

from __future__ import annotations

import json
import re
import statistics
import time
from typing import Any

from llm_gateway import optimize

FOREIGN_RE = re.compile("[\u3400-\u9FFF\uF900-\uFAFF\u3040-\u30FF\uAC00-\uD7AF\u0400-\u04FF]")
DBL_SPACE_RE = re.compile(r" {2,}")


def py_clean(text: str) -> str:
    cleaned = FOREIGN_RE.sub("", text)
    if cleaned == text:
        return text
    return DBL_SPACE_RE.sub(" ", cleaned)


def timeit(fn: Any, repeat: int) -> float:
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(repeat):
            fn()
        samples.append((time.perf_counter() - start) / repeat * 1e6)
    return statistics.median(samples)


def make_sse() -> str:
    lines = []
    for index in range(64):
        chunk = {
            "choices": [
                {"index": 0, "delta": {"content": f"توکن {index} "}, "finish_reason": None}
            ]
        }
        lines.append("data: " + json.dumps(chunk, ensure_ascii=False, separators=(",", ":")))
    lines.append("data: [DONE]")
    return "\n\n".join(lines) + "\n\n"


def py_relay(raw: str, model: str) -> list[str]:
    out: list[str] = []
    for line in raw.splitlines():
        if not line.strip() or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        data = json.loads(payload)
        data["model"] = model
        out.append("data: " + json.dumps(data, separators=(",", ":")) + "\n\n")
    return out


def main() -> int:
    if not optimize.has_rust():
        print("nimblelm_core is not built; run scripts/build_rust.sh first")
        return 1
    sse = make_sse()
    text = "سلام 世界 این یک پاسخ نمونه است 123 hello  " * 4
    rows: list[tuple[str, float, float]] = []
    rows.append(
        (
            "clean_generated_text (160 chars)",
            timeit(lambda: py_clean(text), 20000),
            timeit(lambda: optimize.clean_generated_text(text), 20000),
        )
    )
    rows.append(
        (
            "relay 64 tokens (python dict loop vs Rust batch)",
            timeit(lambda: py_relay(sse, "persian"), 2000),
            timeit(
                lambda: optimize.relay_process(
                    sse, "persian", clean_output=False, forward_usage=False, finished=False
                ),
                2000,
            ),
        )
    )
    result = {
        "rust": True,
        "rows": [
            {"name": name, "python_us": round(py, 2), "rust_us": round(rs, 2), "speedup": round(py / rs, 2)}
            for name, py, rs in rows
        ],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
