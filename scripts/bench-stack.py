"""Full-stack before/after bench: direct server vs gateway, per task type.

Variants (same model weights, same sampling, same seed):
  A direct        llama-server 8091 alone, short system, cap 160
  B gateway-short gateway 8000, short system, cap 160 (same generation)
  C gateway-ui    gateway 8000, REAL UI system prompt + cap 1024 (today)
  D gateway-ui-short  gateway + REAL UI system prompt, cap 160
Tasks cover free chat (EN/FA), code, and a paste-rewrite task (where
ngram spec helps). Quality = required keywords present.

Usage: python scripts/bench-stack.py [variant ...]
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
    "comparisons, and fenced code blocks with a language tag for code."
)
SHORT_SYSTEM = "You are NimbleLM, a helpful assistant. Answer briefly and accurately."

TASKS = [
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"]),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"]),
    ("math", "What is 17 * 24? Answer with only the number.", ["408"]),
    ("py", "Write a Python function that returns the nth Fibonacci number. Only code.", ["def", "fib"]),
    ("rewrite", "Rewrite friendlier, keep facts: The meeting is moved to Friday "
     "at 10:00 in room 3B and bring the printed report.", ["Friday", "10:00"]),
]

ENDPOINTS = {
    "direct": ("http://127.0.0.1:8091/v1/chat/completions", "qwen2.5-3b", SHORT_SYSTEM, 160),
    "gateway-short": ("http://127.0.0.1:8000/v1/chat/completions", "tuned", SHORT_SYSTEM, 160),
    "gateway-ui": ("http://127.0.0.1:8000/v1/chat/completions", "tuned", UI_SYSTEM, 1024),
    "gateway-ui-short": ("http://127.0.0.1:8000/v1/chat/completions", "tuned", UI_SYSTEM, 160),
}


def call(url, model, system, prompt, max_tokens):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "stream": False, "temperature": 0.35, "top_p": 0.85, "top_k": 20,
        "max_tokens": max_tokens, "seed": 42}).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    dt = (time.time() - t0) * 1000
    ch = d["choices"][0]
    text = ch["message"]["content"].strip()
    tim = ch.get("timings") or d.get("timings") or {}
    usage = d.get("usage") or {}
    return text, dt, tim, usage.get("completion_tokens")


def bench_variant(name):
    url, model, system, cap = ENDPOINTS[name]
    try:
        call(url, model, system, "Say hi in one short sentence.", 16)
    except Exception as e:
        print(f"{name:18s} UNAVAILABLE ({type(e).__name__})")
        return None
    walls, speeds, passed = [], [], 0
    print(f"\n=== {name} (cap={cap}) ===")
    for label, prompt, keys in TASKS:
        text, dt, tim, out_tok = call(url, model, system, prompt, cap)
        ok = all(k in text for k in keys)
        passed += ok
        walls.append(dt)
        if tim.get("predicted_per_second"):
            speeds.append(tim["predicted_per_second"])
        print(f"  {label:8s} {dt:7.0f}ms out={out_tok}tok "
              f"keys={'ok' if ok else 'MISS'} :: {text[:70]!r}", flush=True)
    med_wall = statistics.median(walls)
    med_sp = statistics.median(speeds) if speeds else float("nan")
    print(f"  TOTAL quality={passed}/5 median_wall={med_wall:.0f}ms "
          f"median_decode={med_sp:.1f} tok/s", flush=True)
    return passed, med_wall, med_sp


if __name__ == "__main__":
    names = sys.argv[1:] or list(ENDPOINTS)
    res = {}
    for n in names:
        res[n] = bench_variant(n)
    print("\n--- SUMMARY ---")
    for n, v in res.items():
        print(n, v)
