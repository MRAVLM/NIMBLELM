"""Word-budget A/B on the exact UI prompt: 3 sentences/45 words vs 2/30.

Decode on this machine is fixed at ~100 tok/s, so the median answer length sets
the median latency. This measures whether a tighter budget keeps the answers
correct (keyword quality) while cutting tokens.

Usage: python scripts/bench-budget.py [rounds]
"""
import importlib.util
import json
import re
import statistics
import sys
import time
import urllib.request

spec = importlib.util.spec_from_file_location("bm", "scripts/bench-models.py")
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

TIGHT = ("Use at most two short sentences or 30 words. No preamble, no closing "
         "line, no heading. For code, output only the code fence with a language tag.")
TASKS = bm.TASKS
FOREIGN = re.compile(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]")
URL = "http://127.0.0.1:8000/v1/chat/completions"


def prompt_for(text, budget):
    base = bm.ui_prompt(text)
    return base.replace(bm.BUDGET, budget)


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
    arms = {"B45": bm.BUDGET, "B30": TIGHT}
    acc = {name: {"wall": [], "tok": [], "ok": 0, "n": 0} for name in arms}
    for rd in range(rounds):
        order = list(arms) if rd % 2 == 0 else list(reversed(arms))
        for label, prompt, keys, is_code in TASKS:
            for name in order:
                dt, tok, text = call(prompt_for(prompt, arms[name]),
                                     1024 if is_code else 320, prompt)
                ok = all(k in text for k in keys) and not FOREIGN.search(text)
                a = acc[name]
                a["wall"].append(dt)
                a["tok"].append(tok)
                a["ok"] += ok
                a["n"] += 1
                print(f"r{rd} {label:8s} {name} {dt:6.0f}ms tok={tok:3d} ok={ok}", flush=True)
    print("\n--- BUDGET A/B ---")
    for name, a in acc.items():
        print(f"{name} median={statistics.median(a['wall']):.0f}ms "
              f"mean={statistics.mean(a['wall']):.0f}ms "
              f"median_tokens={statistics.median(a['tok']):.0f} "
              f"quality={a['ok']}/{a['n']}")
