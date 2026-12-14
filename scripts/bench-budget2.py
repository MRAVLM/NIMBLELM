"""Three word budgets on the exact UI prompt: 30 / 24 / 20 words.

Median latency is decode-bound (98 tok/s), so the answer budget sets it. This
finds the shortest budget that keeps keyword quality and no truncation.

Usage: python scripts/bench-budget2.py [rounds] [B30 B24 B20]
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

TAIL = (" No preamble, no closing line, no heading. For code, output only the "
        "code fence with a language tag.")
ARMS = {
    "B30": bm.BUDGET,
    "B24": "Use at most two short sentences or 24 words." + TAIL,
    "B20": "Use at most two short sentences or 20 words." + TAIL,
}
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
    choice = d["choices"][0]
    return ((time.perf_counter() - t0) * 1000,
            (d.get("usage") or {}).get("completion_tokens") or 0,
            choice["message"]["content"].strip(),
            choice.get("finish_reason"))


if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    picked = [a for a in sys.argv[2:] if a in ARMS] or list(ARMS)
    acc = {name: {"wall": [], "tok": [], "ok": 0, "n": 0, "cut": 0} for name in picked}
    for rd in range(rounds):
        order = list(acc) if rd % 2 == 0 else list(reversed(list(acc)))
        for label, prompt, keys, is_code in bm.TASKS:
            for name in order:
                system = bm.ui_prompt(prompt).replace(bm.BUDGET, ARMS[name])
                dt, tok, text, fin = call(system, 1024 if is_code else 320, prompt)
                ok = all(k in text for k in keys) and not FOREIGN.search(text)
                a = acc[name]
                a["wall"].append(dt)
                a["tok"].append(tok)
                a["ok"] += ok
                a["n"] += 1
                a["cut"] += fin == "length"
                print(f"r{rd} {label:8s} {name} {dt:6.0f}ms tok={tok:3d} ok={ok}", flush=True)
    print("\n--- BUDGET 30/24/20 ---")
    for name, a in acc.items():
        w = sorted(a["wall"])
        print(f"{name} median={statistics.median(w):.0f}ms mean={statistics.mean(w):.0f}ms "
              f"median_tokens={statistics.median(a['tok']):.0f} max={w[-1]:.0f}ms "
              f"quality={a['ok']}/{a['n']} truncated={a['cut']}")
