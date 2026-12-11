"""Target +80% (= 1.8x speed) vs the currently shipped defaults.

Arms (through gateway, model "tuned", seed 42):
  cur : shipped compact prompt + cap 320 (code 1024), repeat_penalty 1.15 (config)
  new : two-sentence prompt + cap 160 (code 512), repeat_penalty 1.15
Quality = keyword keys on 12 interleaved tasks x 2 rounds.
"""
import json
import statistics
import time
import urllib.request

CUR = ("You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, "
       "numbers or links. Keep code, URLs and names exact. Reply in the user's "
       "language. Give the shortest complete answer: no greeting, no heading or "
       "table unless the task needs one. Markdown only when it helps; fenced code "
       "blocks with a language tag for code.")
NEW = ("You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, "
       "numbers or links. Keep code, URLs and names exact. Reply in the user's "
       "language. Answer in at most three short sentences unless the task needs "
       "more. No greeting, heading or table unless needed. Markdown only when it "
       "helps; fenced code blocks with a language tag for code.")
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
    acc = {"cur": {"wall": [], "tok": [], "ok": 0, "n": 0},
           "new": {"wall": [], "tok": [], "ok": 0, "n": 0}}
    for rd in range(2):
        arms = [("cur", CUR, 320), ("new", NEW, 160)] if rd % 2 == 0 \
            else [("new", NEW, 160), ("cur", CUR, 320)]
        for label, prompt, keys, is_code in TASKS:
            for arm, system, cap in arms:
                c = 512 if (is_code and arm == "new") else (1024 if is_code else cap)
                dt, tok, text = call(system, c, prompt)
                ok = all(k in text for k in keys)
                r = acc[arm]
                r["wall"].append(dt)
                r["tok"].append(tok)
                r["ok"] += ok
                r["n"] += 1
                print(f"r{rd} {label:8s} {arm:3s} {dt:7.0f}ms out={tok:3d} ok={ok}", flush=True)
    print("\n--- RESULT ---")
    for arm, r in acc.items():
        print(f"{arm:3s} median={statistics.median(r['wall']):.0f}ms "
              f"mean={statistics.mean(r['wall']):.0f}ms "
              f"median_tokens={statistics.median(r['tok']):.0f} quality={r['ok']}/{r['n']}")
    cm = statistics.median(acc["cur"]["wall"])
    nm = statistics.median(acc["new"]["wall"])
    ca = statistics.mean(acc["cur"]["wall"])
    na = statistics.mean(acc["new"]["wall"])
    print(f"median speedup {cm / nm:.2f}x ({(cm - nm) / cm * 100:.1f}% faster)")
    print(f"mean   speedup {ca / na:.2f}x ({(ca - na) / ca * 100:.1f}% faster)")
    print(f"target 1.80x: {'MET' if cm / nm >= 1.8 else 'NOT MET'} on median; "
          f"{'MET' if ca / na >= 1.8 else 'NOT MET'} on mean")
