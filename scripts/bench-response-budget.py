"""Before/after: answer length budget + shorter system prompt.

Interleaved A/B through the gateway (same model/sampling/seed):
  today : UI system prompt (long) + max_tokens 1024
  new   : compact system prompt + max_tokens 320
For code questions the cap is a budget too, so code variants are tested
at 320 as well (only-code answers fit). Quality = required keywords.
Also reports the old 1024-cap cost on the same tasks (today arm).
Fresh prompts each round to avoid cache/prompt-cache bias is handled by
seed + interleaving; server prompt cache only helps the common prefix.

Usage: python scripts/bench-response-budget.py [rounds]
"""
import json
import statistics
import sys
import time
import urllib.request

UI_SYSTEM = (
    "You are NimbleLM, a helpful assistant. Be accurate. If a fact is missing "
    "or uncertain, say so. Never invent facts, names, numbers, links or "
    "sources. Keep code, URLs and names exactly as written. Always answer "
    "in Markdown, like ChatGPT. Start with a short heading (##) when the "
    "answer has more than one part. Use short paragraphs, **bold** for key "
    "terms, bullet or numbered lists for steps, a Markdown table for "
    "comparisons, and fenced code blocks with a language tag for code. "
    "The user wrote in English. Reply in English only."
)
COMPACT_SYSTEM = (
    "You are NimbleLM. Be accurate; say if unsure; never invent facts. "
    "Answer in the user's language, briefly, in Markdown only when it helps."
)
ARMS = {"today": (UI_SYSTEM, 1024), "new": (COMPACT_SYSTEM, 320)}

ROUNDS = [
    {"cpu-en": ("What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"]),
     "cpu-fa": ("تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"]),
     "py": ("Write a Python function that returns the nth Fibonacci number. Only code.", ["def", "fib"]),
     "why": ("Why is the sky blue? Answer in three short sentences.", ["sky", "blue"])},
    {"ram-en": ("What does RAM do in a computer? Answer in three short sentences.", ["RAM"]),
     "ram-fa": ("رم در کامپیوتر چه کاری می‌کند؟ در سه جمله کوتاه فارسی بگو.", ["رم"]),
     "py2": ("Write a Python function to reverse a string. Only code.", ["def"]),
     "moon": ("Why does the Moon shine? Answer in three short sentences.", ["Moon", "sun"])},
    {"os-en": ("What is an operating system? Answer in three short sentences.", ["operating system"]),
     "os-fa": ("سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو.", ["عامل"]),
     "py3": ("Write a Python function to sum a list of numbers. Only code.", ["def", "sum"]),
     "rain": ("Why does it rain? Answer in three short sentences.", ["rain", "cloud"])},
]


def call(system, cap, prompt):
    body = json.dumps({
        "model": "tuned",
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "stream": False, "temperature": 0.35, "top_p": 0.85, "top_k": 20,
        "max_tokens": cap, "seed": 42}).encode()
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return (time.time() - t0) * 1000, ch["message"]["content"].strip(), \
        (d.get("usage") or {}).get("completion_tokens")


if __name__ == "__main__":
    nrounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    acc = {a: {"wall": [], "tok": [], "ok": 0, "n": 0} for a in ARMS}
    order = ["today", "new"]
    for ri in range(nrounds):
        tasks = ROUNDS[ri % len(ROUNDS)]
        for label, (prompt, keys) in tasks.items():
            for arm in order:
                system, cap = ARMS[arm]
                dt, text, tok = call(system, cap, prompt)
                ok = all(k in text for k in keys)
                acc[arm]["wall"].append(dt)
                acc[arm]["tok"].append(tok or 0)
                acc[arm]["ok"] += ok
                acc[arm]["n"] += 1
                print(f"r{ri} {label:7s} {arm:6s} {dt:7.0f}ms out={tok} keys={'ok' if ok else 'MISS'}", flush=True)
            order.reverse()  # alternate first arm each task
    print("\n--- SUMMARY (median across all tasks) ---")
    for arm, r in acc.items():
        print(f"{arm:6s} wall={statistics.median(r['wall']):7.0f}ms mean={statistics.mean(r['wall']):7.0f}ms "
              f"out_med={statistics.median(r['tok']):.0f}tok quality={r['ok']}/{r['n']}")
    wt, wn = statistics.median(acc["today"]["wall"]), statistics.median(acc["new"]["wall"])
    print(f"wall improvement: {(wt-wn)/wt*100:.1f}% faster (median)")
