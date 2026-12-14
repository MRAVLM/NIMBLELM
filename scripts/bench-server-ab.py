"""Screen one llama-server configuration against another on the six tasks.

Calls both servers directly with the same request shape the gateway sends
(compact system prompt, cap 320, code 1024, repeat_penalty 1.0), interleaved,
and prints median wall time, tokens and keyword quality per server.

Usage: python scripts/bench-server-ab.py <portA> <portB> [rounds]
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
TASKS = [
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"], False),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"], False),
    ("py", "Write a Python function that returns the nth Fibonacci number. Only code.", ["def", "fibonacci"], True),
    ("ram", "What does RAM do in a computer? Answer in three short sentences.", ["RAM"], False),
    ("sky", "Why is the sky blue? Answer in three short sentences.", ["sky", "blue"], False),
    ("os-fa", "سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو.", ["عامل"], False),
]
FOREIGN = re.compile(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]")


def call(port, cap, prompt):
    body = json.dumps({
        "model": "qwen2.5-3b",
        "messages": [{"role": "system", "content": NEW},
                     {"role": "user", "content": prompt}],
        "temperature": 0.35, "top_p": 0.85, "top_k": 20,
        "max_tokens": cap, "seed": 42, "repeat_penalty": 1.0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return ((time.perf_counter() - t0) * 1000,
            (d.get("usage") or {}).get("completion_tokens") or 0,
            d["choices"][0]["message"]["content"].strip())


if __name__ == "__main__":
    a, b = sys.argv[1], sys.argv[2]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    acc = {a: {"wall": [], "tok": [], "ok": 0, "n": 0},
           b: {"wall": [], "tok": [], "ok": 0, "n": 0}}
    for rd in range(rounds):
        order = [a, b] if rd % 2 == 0 else [b, a]
        for label, prompt, keys, is_code in TASKS:
            for port in order:
                dt, tok, text = call(port, 1024 if is_code else 320, prompt)
                ok = all(k in text for k in keys) and not FOREIGN.search(text)
                r = acc[port]
                r["wall"].append(dt)
                r["tok"].append(tok)
                r["ok"] += ok
                r["n"] += 1
                print(f"r{rd} {label:8s} :{port} {dt:7.0f}ms tok={tok:3d} ok={ok}", flush=True)
    print("\n--- SERVER A/B ---")
    for port, r in acc.items():
        secs = sum(r["wall"]) / 1000
        print(f":{port} median={statistics.median(r['wall']):.0f}ms "
              f"mean={statistics.mean(r['wall']):.0f}ms "
              f"median_tokens={statistics.median(r['tok']):.0f} "
              f"tok/s={sum(r['tok']) / secs:.1f} quality={r['ok']}/{r['n']}")
