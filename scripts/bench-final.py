"""Final full-stack benchmark: old UI shape vs new, same model and sampling.

Arms (through gateway, model "tuned", seed 42, same sampler):
  old: long UI system prompt + max_tokens 1024 for every chat
  new: compact system prompt + max_tokens 320 for chat, 1024 for code asks
Tasks are fresh and interleaved; quality = required keywords present.
Server must be running: tuned llama-server on 8091, gateway on 8000.

Usage: python scripts/bench-final.py [rounds]
"""
import json
import statistics
import sys
import time
import urllib.request

OLD = (
    "You are NimbleLM, a helpful assistant. Be accurate. If a fact is missing "
    "or uncertain, say so. Never invent facts, names, numbers, links or "
    "sources. Keep code, URLs and names exactly as written. Always answer "
    "in Markdown, like ChatGPT. Start with a short heading (##) when the "
    "answer has more than one part. Use short paragraphs, **bold** for key "
    "terms, bullet or numbered lists for steps, a Markdown table for "
    "comparisons, and fenced code blocks with a language tag for code. "
    "The user wrote in English. Reply in English only."
)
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
    ("disk", "What is the difference between SSD and HDD? Answer in three short sentences.", ["SSD", "HDD"], False),
    ("disk-fa", "تفاوت SSD و HDD را در سه جمله کوتاه فارسی توضیح بده.", ["SSD", "HDD"], False),
    ("net", "What does DNS do in one short paragraph?", ["DNS"], False),
    ("net-fa", "DNS چه کاری می‌کند؟ در یک پاراگراف کوتاه فارسی بگو.", ["DNS"], False),
    ("sort", "Write a Python function to sort a list of numbers in ascending order. Only code.", ["def", "sort"], True),
    ("math", "What is 17 * 24? Answer with only the number.", ["408"], False),
]
URL = "http://127.0.0.1:8000/v1/chat/completions"


def call(system, cap, prompt):
    body = json.dumps({
        "model": "tuned",
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0.35, "top_p": 0.85, "top_k": 20,
        "max_tokens": cap, "seed": 42}).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return (time.time() - t0) * 1000, \
        (d.get("usage") or {}).get("completion_tokens") or 0, \
        ch["message"]["content"].strip()


if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    acc = {"old": {"wall": [], "tok": [], "ok": 0, "n": 0},
           "new": {"wall": [], "tok": [], "ok": 0, "n": 0}}
    for rd in range(rounds):
        arms = [("old", OLD, 1024), ("new", NEW, 320)] if rd % 2 == 0 \
            else [("new", NEW, 320), ("old", OLD, 1024)]
        for label, prompt, keys, is_code in TASKS:
            for arm, system, cap in arms:
                c = 1024 if is_code else cap
                dt, tok, text = call(system, c, prompt)
                ok = all(k in text for k in keys)
                r = acc[arm]
                r["wall"].append(dt)
                r["tok"].append(tok)
                r["ok"] += ok
                r["n"] += 1
                print(f"r{rd} {label:8s} {arm:3s} {dt:7.0f}ms out={tok:3d} ok={ok}", flush=True)
    print("\n--- FINAL ---")
    for arm, r in acc.items():
        print(f"{arm:3s} median_wall={statistics.median(r['wall']):.0f}ms "
              f"mean_wall={statistics.mean(r['wall']):.0f}ms "
              f"median_tokens={statistics.median(r['tok']):.0f} "
              f"quality={r['ok']}/{r['n']}")
    o, n = acc["old"], acc["new"]
    om = statistics.median(o["wall"])
    nm = statistics.median(n["wall"])
    oa = statistics.mean(o["wall"])
    na = statistics.mean(n["wall"])
    print(f"median improvement: {(om - nm) / om * 100:.1f}%")
    print(f"mean improvement:   {(oa - na) / oa * 100:.1f}%")
