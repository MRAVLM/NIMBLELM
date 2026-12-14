"""Check the fast-first router on real questions, over the stream path.

For every question this sends two streaming requests through the gateway: one to
`fast` (1.5B) and one to `optimized` (3B). It reports time to first token, total
time, tokens and whether the answer kept its required words. The same question
text goes through the same system prompt the UI builds, so the numbers describe
what a user gets, not a separate bench shape.

Usage
  python scripts/route-check.py            # 2 rounds
  python scripts/route-check.py 3          # 3 rounds

Note
  The router rule lives in ui/dist/index.html (routeModel). This file mirrors it:
  short, non-code, non-Persian, no web results, short history goes to the 1.5B.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from bench import BUDGET, CHAT_CAP, ui_prompt

GATEWAY = "http://127.0.0.1:8000/v1/chat/completions"
CODE_ASK = re.compile(
    r"\b(code|function|script|program|class|bug|debug|python|javascript|typescript|java|"
    r"rust|golang|sql|regex|algorithm|fibonacci|api|endpoint)\b",
    re.I,
)
RTL = re.compile(r"[\u0590-\u05FF\u0600-\u06FF]")

# (label, question, words the answer must keep)
ASKS = [
    ("capital", "What is the capital of Japan?", ["Tokyo"]),
    ("ram", "What does RAM do in a computer?", ["RAM"]),
    ("boil", "At what temperature does water boil at sea level?", ["100"]),
    ("why-night", "Why is the night sky dark?", ["dark"]),
    ("http", "What does HTTP stand for?", ["Hypertext"]),
    ("git-revert", "How do I undo the last commit in git without losing changes?", ["git"]),
    ("fib", "Write a Python function that returns the nth Fibonacci number. Only code.", ["def"]),
    ("fa-os", "سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو.", ["عامل"]),
    ("fa-rain", "باران چگونه تشکیل می‌شود؟ کوتاه بگو.", ["باران"]),
    ("long-ask", "Explain the difference between a process and a thread in operating systems, "
                 "including how they share memory and what a context switch costs, in simple terms.",
     ["process"]),
]


def routes_fast(text: str) -> bool:
    """Mirror of routeModel() in the UI for a fresh chat with no web results."""
    ask = text.strip()
    if not ask or len(ask) > 160 or RTL.search(ask):
        return False
    return not (CODE_ASK.search(ask) or "```" in ask)


def ask(target: str, model: str, system: str, prompt: str, cap: int) -> tuple[float, float, int, str]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "temperature": 0.4, "top_p": 0.85, "top_k": 20,
        "max_tokens": cap, "stream": True, "stream_options": {"include_usage": True},
    }).encode()
    request = urllib.request.Request(target, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    ttft = None
    text = ""
    tokens = 0
    with urllib.request.urlopen(request, timeout=300) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or {}
            if usage.get("completion_tokens"):
                tokens = usage["completion_tokens"]
            choices = chunk.get("choices") or []
            piece = (choices[0].get("delta") or {}).get("content") if choices else ""
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - started
                text += piece
    return ((ttft or 0) * 1000, (time.perf_counter() - started) * 1000, tokens, text.strip())


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    models = ("fast", "optimized")
    stats = {name: {"ttft": [], "total": [], "tok": [], "ok": 0, "n": 0} for name in models}
    for rd in range(rounds):
        for label, question, keys in ASKS:
            system = ui_prompt(question, BUDGET)
            cap = 1024 if CODE_ASK.search(question) else CHAT_CAP
            order = models if rd % 2 == 0 else tuple(reversed(models))
            row = []
            for name in order:
                ttft, total, tok, text = ask(GATEWAY, name, system, question, cap)
                ok = all(k in text for k in keys)
                stats[name]["ttft"].append(ttft)
                stats[name]["total"].append(total)
                stats[name]["tok"].append(tok)
                stats[name]["ok"] += ok
                stats[name]["n"] += 1
                row.append(f"{name:9s} ttft={ttft:5.0f} total={total:5.0f} tok={tok:3d} ok={ok}")
                if rd == 0:
                    print(f"    {text[:110].replace(chr(10), ' ')}")
            pick = "fast" if routes_fast(question) else "optimized"
            print(f"r{rd} {label:10s} router={pick:9s} | " + " | ".join(row), flush=True)
    print()
    for name in models:
        s = stats[name]
        print(f"{name:9s} ttft_median={statistics.median(s['ttft']):.0f}ms "
              f"total_median={statistics.median(s['total']):.0f}ms "
              f"tokens_median={statistics.median(s['tok']):.0f} quality={s['ok']}/{s['n']}")


if __name__ == "__main__":
    main()
