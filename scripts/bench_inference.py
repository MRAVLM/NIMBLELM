"""Offline, quality-gated inference measurements (no downloads or GPU changes).

Compare runs with the SAME model, thinking mode, sampling and context. Each prompt
has a leading nonce to avoid accidentally measuring a full prompt-cache hit.
GPU samples cover the whole device, not just the inference process.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import statistics
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

SAMPLING = {"temperature": 0, "top_p": 1, "top_k": 20, "min_p": 0,
            "repeat_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0, "seed": 42}


def quality_tasks() -> list[dict[str, Any]]:
    return [
        {"id": "arithmetic", "prompt": "What is 2 + 3 * 4? Answer with only the number.", "exact": "14"},
        {"id": "percent", "prompt": "What is 17 percent of 240? Answer with only the number.", "exact": "40.8"},
        {"id": "logic", "prompt": "All nims are blue. No blue things are red. Can a nim be red? Answer only yes or no.",
         "exact": "no"},
        {"id": "fact", "prompt": "Who wrote the novel Dune? Answer in one short sentence.",
         "contains": ["frank", "herbert"]},
        {"id": "fa_math", "prompt": "حاصل ۱۲ ضربدر ۱۳ چند است؟ فقط عدد را با رقم انگلیسی بنویس.", "exact": "156"},
        {"id": "fa_fact", "prompt": "پایتخت ژاپن کجاست؟ فقط نام شهر را به فارسی بنویس.", "contains": ["توکیو"]},
        {"id": "fa_summary",
         "prompt": "این جمله را کوتاه‌تر کن و عدد را تغییر نده: شرکت در سال ۲۰۲۴ تعداد ۱۵۰ دستگاه فروخت.",
         "contains": ["۲۰۲۴", "۱۵۰"]},
        {"id": "json", "prompt": 'Return ONLY JSON with exactly these values: name = Mina, count = 7, active = true.',
         "json": {"name": "Mina", "count": 7, "active": True}},
        {"id": "sort", "prompt": 'Sort [9, 2, 5, 2, -1] ascending. Return ONLY a JSON array.',
         "json": [-1, 2, 2, 5, 9]},
        {"id": "code", "prompt": "Write a Python function add(a, b) that returns a + b. Code only, no explanation.",
         "code": True},
        {"id": "recall", "prompt": "The secret project code is NIMBLE-7391.\n" +
         "A log entry follows: the worker completed an ordinary maintenance task successfully.\n" * 110 +
         "What is the secret project code from the beginning? Reply with only that code.", "exact": "nimble-7391"},
        {"id": "history", "messages": [
            {"role": "user", "content": "Remember: my reservation code is AZ-851 and my name is Sara."},
            {"role": "assistant", "content": "I will remember that for this conversation."},
            {"role": "user", "content": "Return only my reservation code, then a comma, then my name."}],
         "contains": ["az-851", "sara"]},
    ]


def performance_tasks() -> list[dict[str, Any]]:
    return [
        {"id": "chat", "prompt": "Explain CPU caching in three short sentences."},
        {"id": "fa_chat", "prompt": "در سه جملهٔ کوتاه فارسی توضیح بده کش پردازنده چیست."},
        {"id": "decode", "prompt": "Explain how an LRU cache works in approximately 150 words, including one example."},
        {"id": "prefill", "prompt": "Read these notes:\n" +
         "The service stores recent requests in a bounded local cache.\n" * 160 +
         "Summarize the notes in two sentences."},
    ]


def check_answer(task: dict[str, Any], text: str, finished: bool) -> bool | None:
    if not any(k in task for k in ("exact", "contains", "json", "code")):
        return None
    if not finished:
        return False
    clean = text.strip().removeprefix("```json").removeprefix("```python").removeprefix("```")
    clean = clean.removesuffix("```").strip()
    if "exact" in task:
        return clean.lower().rstrip(".!") == task["exact"]
    if "contains" in task:
        return all(s in clean.lower() for s in task["contains"])
    if "json" in task:
        try:
            return json.loads(clean) == task["json"]
        except ValueError:
            return False
    try:
        tree = ast.parse(clean)
    except SyntaxError:
        return False
    # Inspect the AST; never execute model-generated code on the user's machine.
    return any(
        isinstance(node, ast.FunctionDef) and node.name == "add"
        and [a.arg for a in node.args.args] == ["a", "b"]
        and any(isinstance(ret, ast.Return) and isinstance(ret.value, ast.BinOp)
                and isinstance(ret.value.op, ast.Add)
                and isinstance(ret.value.left, ast.Name) and ret.value.left.id == "a"
                and isinstance(ret.value.right, ast.Name) and ret.value.right.id == "b"
                for ret in node.body)
        for node in tree.body
    )


def request_json(url: str, body: dict[str, Any] | None = None) -> Any:
    request = Request(url, data=json.dumps(body).encode() if body is not None else None,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def measure(args: argparse.Namespace, task: dict[str, Any], iteration: int) -> dict[str, Any]:
    messages = [dict(m) for m in task.get("messages", [{"role": "user", "content": task.get("prompt", "")}])]
    messages[0]["content"] = f"[measurement {uuid.uuid4().hex}]\n" + messages[0]["content"]
    body: dict[str, Any] = {"model": args.model, "messages": messages, "stream": True}
    if args.protocol == "ollama":
        body.update(options={**args.options, **SAMPLING, "num_predict": args.max_tokens}, keep_alive="5m",
                    truncate=False, shift=False)
        if args.thinking != "default":
            body["think"] = args.thinking == "on"
        url = args.base_url.rstrip("/") + "/api/chat"
    else:
        body.update(SAMPLING, max_tokens=args.max_tokens, cache=False, stream_options={"include_usage": True})
        if args.thinking != "default":
            body["reasoning_effort"] = "high" if args.thinking == "on" else "none"
        if args.options:
            body["options"] = args.options
        url = args.base_url.rstrip("/") + "/chat/completions"
    text = reasoning = ""
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    first = first_content = None
    finish = None
    started = time.perf_counter()
    request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        for line in response:
            raw = line.decode().strip()
            if not raw or raw == "data: [DONE]":
                continue
            if args.protocol != "ollama":
                if not raw.startswith("data:"):
                    continue
                raw = raw[5:].strip()
            data = json.loads(raw)
            if data.get("error"):
                raise RuntimeError(data["error"])
            if args.protocol == "ollama":
                delta = data.get("message", {})
                if data.get("done"):
                    finish = data.get("done_reason", "stop")
                    usage = {"prompt_tokens": data.get("prompt_eval_count", 0),
                             "completion_tokens": data.get("eval_count", 0)}
                    timings = {k: data[k] for k in (
                        "total_duration", "load_duration", "prompt_eval_duration", "eval_duration",
                    ) if k in data}
            else:
                choice = (data.get("choices") or [{}])[0]
                delta = choice.get("delta", {})
                finish = choice.get("finish_reason") or finish
                usage = data.get("usage") or usage
                timings = data.get("timings") or timings
            content = delta.get("content") or ""
            thought = delta.get("thinking") or delta.get("reasoning_content") or delta.get("reasoning") or ""
            now = time.perf_counter()
            if content or thought:
                first = first if first is not None else now - started
            if content:
                first_content = first_content if first_content is not None else now - started
            text += content
            reasoning += thought
    wall = time.perf_counter() - started
    decode_s = timings.get("eval_duration", 0) / 1e9 or timings.get("predicted_ms", 0) / 1000
    tokens = usage.get("completion_tokens", 0)
    row = {"task": task["id"], "iteration": iteration, "ttft_s": first, "first_content_s": first_content,
           "wall_s": wall, "usage": usage, "timings": timings, "decode_tok_s": tokens / decode_s if decode_s else None,
           "finish_reason": finish, "text": text, "reasoning": reasoning,
           "quality_pass": check_answer(task, text, finish not in (None, "length"))}
    print(json.dumps({k: row[k] for k in ("task", "ttft_s", "wall_s", "decode_tok_s", "quality_pass")}), flush=True)
    return row


def gpu_summary(text: str) -> dict[str, Any]:
    rows = []
    for line in text.splitlines():
        try:
            values = line.split(",")
            rows.append([float(v.strip()) if "N/A" not in v else None for v in values])
        except ValueError:
            continue
    if not rows:
        return {}
    result: dict[str, Any] = {"samples": len(rows)}
    for column, name, reduce in ((0, "device_memory_peak_mib", max), (0, "device_memory_median_mib", statistics.median),
                                  (1, "device_power_mean_w", statistics.mean), (2, "device_temperature_peak_c", max)):
        available = [row[column] for row in rows if len(row) > column and row[column] is not None]
        result[name] = reduce(available) if available else None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("ollama", "openai"), required=True)
    parser.add_argument("--base-url", required=True, help="Ollama root URL or OpenAI /v1 URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--options", type=json.loads, default={})
    parser.add_argument("--ctx", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--thinking", choices=("on", "off", "default"), default="on")
    parser.add_argument("--tasks", choices=("performance", "quality", "all"), default="all")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--isolated", action="store_true", help="Explicitly attest no competing inference/GPU workload")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.options.update({key: value for key, value in {
        "num_ctx": args.ctx, "num_batch": args.batch, "num_thread": args.threads,
    }.items() if value is not None})
    if args.rounds < 1 or args.max_tokens < 1:
        parser.error("rounds and max-tokens must be positive")
    tasks = ([] if args.tasks == "performance" else quality_tasks())
    tasks += [] if args.tasks == "quality" else performance_tasks()
    result: dict[str, Any] = {"settings": {**vars(args), "output": str(args.output)}, "results": []}
    result["settings"]["sampling"] = SAMPLING
    result["settings"]["suite_sha256"] = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()
    result["measurement_valid"] = args.isolated
    result["expected_requests"] = len(tasks) * args.rounds
    result["caveat"] = "Task smoke tests, not a complete quality evaluation; GPU measurements are device-wide."
    monitor = None
    with tempfile.TemporaryFile(mode="w+b") as samples:
        if args.gpu:
            monitor = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits", "-lms", "200"],
                stdout=samples, stderr=subprocess.DEVNULL,
            )
        try:
            # Do not include cold loading in warm-inference measurements.
            warm = {"id": "warmup", "prompt": "Reply only: ready"}
            result["warmup"] = measure(args, warm, 0)
            for iteration in range(args.rounds):
                for task in tasks:
                    result["results"].append(measure(args, task, iteration))
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["measurement_valid"] = False
            raise
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait(timeout=10)
                samples.seek(0)
                result["gpu"] = gpu_summary(samples.read().decode(errors="replace"))
            rows = result["results"]
            checked = [r for r in rows if r["quality_pass"] is not None]
            result["summary"] = {
                "completed_requests": len(rows), "quality_passed": sum(r["quality_pass"] for r in checked),
                "quality_checked": len(checked),
                **{f"{field}_median": statistics.median(r[field] for r in rows if r[field] is not None)
                   for field in ("ttft_s", "first_content_s", "wall_s", "decode_tok_s")
                   if any(r[field] is not None for r in rows)},
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
