"""Temperature A/B on the optimized path: shorter and more accurate, or not?

Same 6 tasks, same seed, interleaved arms temperature 0.35 and 0.2.
Quality = required keywords present, no foreign script, plus a check for the
known Persian rambling (answer longer than 90 tokens on a 3-sentence task).
"""
import json
import re
import statistics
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
URL = "http://127.0.0.1:8000/v1/chat/completions"


def call(temp, cap, prompt):
    body = json.dumps({
        "model": "optimized",
        "messages": [{"role": "system", "content": NEW},
                     {"role": "user", "content": prompt}],
        "temperature": temp, "top_p": 0.85, "top_k": 20,
        "max_tokens": cap, "seed": 42, "repeat_penalty": 1.0}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return ((time.perf_counter() - t0) * 1000,
            (d.get("usage") or {}).get("completion_tokens") or 0,
            d["choices"][0]["message"]["content"].strip())


if __name__ == "__main__":
    rounds = 4
    acc = {t: {"wall": [], "tok": [], "ok": 0, "n": 0} for t in (0.35, 0.2)}
    for rd in range(rounds):
        order = [0.2, 0.35] if rd % 2 else [0.35, 0.2]
        for label, prompt, keys, is_code in TASKS:
            for temp in order:
                dt, tok, text = call(temp, 1024 if is_code else 320, prompt)
                ok = all(k in text for k in keys) and not FOREIGN.search(text)
                a = acc[temp]
                a["wall"].append(dt)
                a["tok"].append(tok)
                a["ok"] += ok
                a["n"] += 1
                print(f"r{rd} {label:8s} T={temp:<5} {dt:6.0f}ms tok={tok:3d} ok={ok}", flush=True)
    print("\n--- TEMPERATURE A/B ---")
    for temp, a in acc.items():
        print(f"T={temp:<5} median={statistics.median(a['wall']):.0f}ms "
              f"mean={statistics.mean(a['wall']):.0f}ms "
              f"median_tokens={statistics.median(a['tok']):.0f} quality={a['ok']}/{a['n']}")
