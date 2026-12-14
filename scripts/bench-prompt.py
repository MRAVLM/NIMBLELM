"""Three response-shaping system prompts on the same six tasks.

Token count is the main lever left: at ~93 tok/s, 48 tokens cost 505ms and
41 tokens cost ~436ms. Each arm keeps the same request shape, so only the
system prompt changes. Interleaved, 3 rounds, keyword quality per arm.

Usage: python scripts/bench-prompt.py [rounds]
"""
import json
import re
import statistics
import sys
import time
import urllib.request

NEW = (
    "You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, "
    "numbers or links. Keep code, URLs and names exact. Reply in the user's "
    "language. Give the shortest complete answer: no greeting, no heading or "
    "table unless the task needs one. Markdown only when it helps; fenced code "
    "blocks with a language tag for code."
)
P1 = (
    "You are NimbleLM. Be accurate; if unsure say so; never invent facts. Keep "
    "names and code exact. Reply in the user's language. Use at most three short "
    "sentences or 45 words. No preamble, no closing line, no heading. For code, "
    "output only the code block."
)
P2 = (
    "You are NimbleLM. Be accurate and brief. Reply in the user's language. "
    "At most 40 words. No preamble. Code asks: only the code block, no text."
)
ARMS = {"P0": NEW, "P1": P1, "P2": P2}
TASKS = [
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"], False),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"], False),
    ("py", "Write a Python function that returns the nth Fibonacci number. Only code.", ["def", "fibonacci"], True),
    ("ram", "What does RAM do in a computer? Answer in three short sentences.", ["RAM"], False),
    ("sky", "Why is the sky blue? Answer in three short sentences.", ["sky", "blue"], False),
    ("os-fa", "سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو.", ["عامل"], False),
]
FOREIGN = re.compile(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]")
URL = "http://127.0.0.1:8000/v1/chat/completions"


def call(system, cap, prompt):
    body = json.dumps({
        "model": "optimized",
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0.35, "top_p": 0.85, "top_k": 20,
        "max_tokens": cap, "seed": 42, "repeat_penalty": 1.0}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return ((time.perf_counter() - t0) * 1000,
            (d.get("usage") or {}).get("completion_tokens") or 0,
            d["choices"][0]["message"]["content"].strip())


if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    acc = {name: {"wall": [], "tok": [], "ok": 0, "n": 0} for name in ARMS}
    for rd in range(rounds):
        order = list(ARMS) if rd % 2 == 0 else list(reversed(ARMS))
        for label, prompt, keys, is_code in TASKS:
            for name in order:
                dt, tok, text = call(ARMS[name], 1024 if is_code else 320, prompt)
                ok = all(k in text for k in keys) and not FOREIGN.search(text)
                a = acc[name]
                a["wall"].append(dt)
                a["tok"].append(tok)
                a["ok"] += ok
                a["n"] += 1
                print(f"r{rd} {label:8s} {name} {dt:6.0f}ms tok={tok:3d} ok={ok}", flush=True)
    print("\n--- PROMPT A/B ---")
    for name, a in acc.items():
        secs = sum(a["wall"]) / 1000
        print(f"{name} median={statistics.median(a['wall']):.0f}ms "
              f"mean={statistics.mean(a['wall']):.0f}ms "
              f"median_tokens={statistics.median(a['tok']):.0f} "
              f"tok/s={sum(a['tok']) / secs:.1f} quality={a['ok']}/{a['n']}")
