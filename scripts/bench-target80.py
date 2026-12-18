"""Target +80% (= 1.8x speed) vs the shipped pre-round state.

Interleaved A/B through the gateway (seed=42):
  old = shipped system prompt + repeat_penalty 1.15 (config default)
  new = compact system prompt + repeat_penalty 1.0
Quality is checked with keyword keys (12 tasks x 2 rounds).
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.request

OLD_SYS = (
    "You are NimbleLM, a helpful assistant. Reply in the same language as the user's last message. "
    "Do not switch languages.\n\n"
    "Be accurate. If a fact is missing or uncertain, say so. Never invent facts, names, numbers, links or sources. "
    "Keep code, URLs and names exactly as written. "
    "Answer clearly and directly. Always use Markdown: short paragraphs, **bold** key terms, and lists when useful.\n\n"
    "Give the shortest complete answer: no greeting, no heading or table unless the task needs one. "
    "Markdown only when it helps; fenced code blocks with a language tag for code.\n\n"
    "Use AI memory only when it directly helps answer the current question. "
    "Do not mention memory or old chats otherwise."
)
NEW_SYS = (
    "You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, numbers or links. "
    "Keep code, URLs and names exact. Reply in the user's language. "
    "Give the shortest complete answer: no greeting, no heading or table unless the task needs one. "
    "Markdown only when it helps; fenced code blocks with a language tag for code."
)

TASKS = [
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"], False),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"], False),
    ("py-fib", "Write a Python function that returns the nth Fibonacci number. Only code.", ["def", "fibonacci"], True),
    ("ram", "What does RAM do in a computer? Answer in three short sentences.", ["RAM"], False),
    ("sky", "Why is the sky blue? Answer in three short sentences.", ["sky", "blue"], False),
    ("os-fa", "سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو.", ["عامل"], False),
    ("list", "List threePrimary colors. One short sentence.", ["red", "blue"], False),
    ("greet-fa", "سلام، حالت چطور است؟ در یک جمله کوتاه فارسی جواب بده.", ["سلام"], False),
    ("sum", "What is 17 + 25? Answer with just the number.", ["42"], False),
    ("dict-fa", "معنی کلمه «سرعت» را در یک جمله کوتاه فارسی بگو.", ["سرعت"], False),
    ("dict-en", "Define the word 'kernel' in one short sentence.", ["kernel"], False),
    ("js", "Write a JavaScript function that reverses a string. Only code.", ["reverse", "function"], True),
]


def call(system: str, prompt: str, cap: int, rep_pen: float) -> tuple[float, int, str]:
    body = {
        "model": "tuned",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "top_p": 0.85,
        "top_k": 20,
        "max_tokens": cap,
        "seed": 42,
        "repeat_penalty": rep_pen,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())
    wall = (time.perf_counter() - t0) * 1000
    usage = data.get("usage") or {}
    text = (data["choices"][0].get("message") or {}).get("content") or ""
    return wall, int(usage.get("completion_tokens") or 0), text


def main() -> None:
    acc: dict[str, dict] = {
        "old": {"wall": [], "tok": [], "ok": 0, "n": 0},
        "new": {"wall": [], "tok": [], "ok": 0, "n": 0},
    }
    for rnd in range(2):
        arms = [("old", OLD_SYS, 1.15), ("new", NEW_SYS, 1.0)]
        if rnd == 1:
            arms.reverse()
        for label, prompt, keys, is_code in TASKS:
            for arm, system, rep_pen in arms:
                cap = 1024 if is_code else 320
                wall, tok, text = call(system, prompt, cap, rep_pen)
                acc[arm]["wall"].append(wall)
                acc[arm]["tok"].append(tok)
                acc[arm]["n"] += 1
                acc[arm]["ok"] += all(k.lower() in text.lower() for k in keys)
                print(f"round {rnd} {label} {arm} {wall:.0f}ms tok={tok}", flush=True)
    stats = {}
    for arm in acc:
        stats[arm] = {
            "med_ms": statistics.median(acc[arm]["wall"]),
            "mean_ms": statistics.mean(acc[arm]["wall"]),
            "med_tok": statistics.median(acc[arm]["tok"]),
            "ok": acc[arm]["ok"],
            "n": acc[arm]["n"],
        }
        print(arm, stats[arm])
    old_med, new_med = stats["old"]["med_ms"], stats["new"]["med_ms"]
    old_mean, new_mean = stats["old"]["mean_ms"], stats["new"]["mean_ms"]
    print(
        f"median speedup {old_med / new_med:.2f}x ({(old_med - new_med) / old_med * 100:.1f}% faster), "
        f"mean speedup {old_mean / new_mean:.2f}x ({(old_mean - new_mean) / old_mean * 100:.1f}% faster)"
    )
    print(f"target 1.80x: {'MET on median' if old_med / new_med >= 1.8 else 'NOT met on median'}; "
          f"{'MET on mean' if old_mean / new_mean >= 1.8 else 'NOT met on mean'}")


if __name__ == "__main__":
    main()
