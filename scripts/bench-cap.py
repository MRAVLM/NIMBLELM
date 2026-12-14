"""Tail-latency A/B: does a hard output cap cut the mean without hurting answers?

Median is already ~348ms; the mean is ~418ms because a few answers run long
(100+ tokens). This measures chat caps 320 / 128 / 96 on the same six tasks and
reports median, mean, p90, max, quality and how many answers hit the cap.

Usage: python scripts/bench-cap.py [rounds]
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

CAPS = (320, 128, 96)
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
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    acc = {cap: {"wall": [], "tok": [], "ok": 0, "n": 0, "cut": 0} for cap in CAPS}
    for rd in range(rounds):
        order = CAPS if rd % 2 == 0 else tuple(reversed(CAPS))
        for label, prompt, keys, is_code in bm.TASKS:
            for cap in order:
                use = 1024 if is_code else cap
                dt, tok, text, fin = call(bm.ui_prompt(prompt), use, prompt)
                ok = all(k in text for k in keys) and not FOREIGN.search(text)
                a = acc[cap]
                a["wall"].append(dt)
                a["tok"].append(tok)
                a["ok"] += ok
                a["n"] += 1
                a["cut"] += fin == "length"
                print(f"r{rd} {label:8s} cap={cap:<4} {dt:6.0f}ms tok={tok:3d} ok={ok} fin={fin}", flush=True)
    print("\n--- CAP A/B ---")
    for cap, a in acc.items():
        w = sorted(a["wall"])
        p90 = w[int(0.9 * (len(w) - 1))]
        print(f"cap={cap:<4} median={statistics.median(w):.0f}ms mean={statistics.mean(w):.0f}ms "
              f"p90={p90:.0f}ms max={w[-1]:.0f}ms median_tokens={statistics.median(a['tok']):.0f} "
              f"quality={a['ok']}/{a['n']} truncated={a['cut']}")
