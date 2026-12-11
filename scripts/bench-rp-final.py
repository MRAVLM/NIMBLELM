"""Final +80% check through the gateway: repeat_penalty 1.0 vs 1.1.

Same 6 tasks, 8 interleaved rounds = 48 runs per arm, stream on,
temperature 0.4 (the UI request), cap 320 (code 1024), seed 42.
Targets: median <= 472ms (849/1.8), quality 48/48 in both arms.

This supersedes scripts/bench-target80.sh (prompt-only comparison).
"""
import json
import re
import statistics
import time
import urllib.request

SHORT = ("You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, "
         "numbers or links. Keep code, URLs and names exact. Reply in the user's "
         "language. Give the shortest complete answer: no greeting, no heading or "
         "table unless the task needs one. Markdown only when it helps; fenced code "
         "blocks with a language tag for code.")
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


def call(prompt, code, rp):
    body = {"model": "tuned",
            "messages": [{"role": "system", "content": SHORT},
                         {"role": "user", "content": prompt}],
            "temperature": 0.4, "top_p": 0.85, "top_k": 20,
            "max_tokens": 1024 if code else 320, "seed": 42,
            "stream": True, "repeat_penalty": rp}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode("utf-8", "replace")
    wall = (time.perf_counter() - t0) * 1000
    text, chunks = "", 0
    for line in raw.splitlines():
        if line.startswith("data: ") and "[DONE]" not in line:
            try:
                content = json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
            except Exception:
                continue
            text += content
            chunks += bool(content)
    return wall, chunks, text


acc = {"rp1.0": {"wall": [], "ok": 0, "n": 0}, "rp1.1": {"wall": [], "ok": 0, "n": 0}}
for rd in range(8):
    order = [("rp1.1", 1.1), ("rp1.0", 1.0)] if rd % 2 == 0 else [("rp1.0", 1.0), ("rp1.1", 1.1)]
    for label, prompt, keys, code in TASKS:
        for arm, rp in order:
            dt, _tok, txt = call(prompt, code, rp)
            ok = all(k in txt for k in keys) and not FOREIGN.search(txt)
            a = acc[arm]
            a["wall"].append(dt)
            a["ok"] += ok
            a["n"] += 1
            print(f"r{rd} {label:8s} {arm:6s} {dt:6.0f}ms ok={ok}", flush=True)

print("\n--- RESULT (48 runs per arm) ---")
for arm, a in acc.items():
    print(f"{arm:6s} median={statistics.median(a['wall']):.0f}ms "
          f"mean={statistics.mean(a['wall']):.0f}ms quality={a['ok']}/{a['n']}")
om = statistics.median(acc["rp1.1"]["wall"])
nm = statistics.median(acc["rp1.0"]["wall"])
print(f"median speedup {om / nm:.2f}x; target 849/1.8 = 472ms; "
      f"new median {nm:.0f}ms -> {'MET' if nm <= 472 else 'NOT MET'}")
