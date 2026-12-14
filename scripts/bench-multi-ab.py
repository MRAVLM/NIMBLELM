"""Old shape vs new shape on every installed model, one backend at a time.

Old arm: the long Markdown system prompt, cap 1024, repeat_penalty 1.1
         (the UI before these rounds).
New arm: the shipped UI prompt (24-word budget), cap 320 (code 1024), rp 1.0.

Both arms run interleaved on the same backend, so the ratio is the improvement
for that model. Quality = required keywords plus no foreign script.

Usage: python scripts/bench-multi-ab.py [rounds] [backend ...]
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

FOREIGN = re.compile(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]")
URL = "http://127.0.0.1:8000/v1/chat/completions"


def call(backend, system, cap, prompt, rp):
    body = json.dumps({
        "model": backend,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0.35, "top_p": 0.85, "top_k": 20,
        "max_tokens": cap, "seed": 42, "repeat_penalty": rp}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    choice = d["choices"][0]
    return ((time.perf_counter() - t0) * 1000,
            (d.get("usage") or {}).get("completion_tokens") or 0,
            choice["message"]["content"].strip(),
            choice.get("finish_reason"))


def run(backend, rounds):
    print(f"\n=== {backend} ===", flush=True)
    acc = {"old": {"wall": [], "tok": [], "ok": 0, "n": 0},
           "new": {"wall": [], "tok": [], "ok": 0, "n": 0}}
    for rd in range(rounds):
        arms = ([("old", bm.OLD, 1024, 1.1), ("new", None, 320, 1.0)] if rd % 2 == 0
                else [("new", None, 320, 1.0), ("old", bm.OLD, 1024, 1.1)])
        for label, prompt, keys, is_code in bm.TASKS:
            for arm, system, cap, rp in arms:
                text_system = bm.ui_prompt(prompt) if system is None else system
                dt, tok, text, _fin = call(backend, text_system,
                                          1024 if is_code else cap, prompt, rp)
                ok = all(k in text for k in keys) and not FOREIGN.search(text)
                a = acc[arm]
                a["wall"].append(dt)
                a["tok"].append(tok)
                a["ok"] += ok
                a["n"] += 1
                print(f"r{rd} {label:8s} {arm:3s} {dt:7.0f}ms tok={tok:3d} ok={ok}", flush=True)
    out = {}
    for arm, a in acc.items():
        secs = sum(a["wall"]) / 1000
        out[arm] = (statistics.median(a["wall"]), statistics.mean(a["wall"]),
                    statistics.median(a["tok"]), sum(a["tok"]) / secs, a["ok"], a["n"])
        print(f"{backend:9s} {arm:3s} median={out[arm][0]:.0f}ms mean={out[arm][1]:.0f}ms "
              f"median_tokens={out[arm][2]:.0f} tok/s={out[arm][3]:.1f} "
              f"quality={out[arm][4]}/{out[arm][5]}", flush=True)
    speed = out["old"][0] / out["new"][0]
    print(f"{backend:9s} speedup={speed:.2f}x -> {'PASS' if speed >= 1.9 else 'FAIL'} "
          f"(target 1.90x for 90%)", flush=True)
    return out, speed


if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    backends = sys.argv[2:] or ["optimized", "local", "fast"]
    for backend in backends:
        bm.unload_ollama()
        run(backend, rounds)
