"""Compare KV-cache types on decode speed and quality (same 6 tasks).

Variants on port 8097 (direct server, -bs off for clean timings):
  q8_0/q8_0 (current), q4_0/q8_0, q4_0/q4_0, f16/f16.
Quality = keyword keys + no foreign script. Interleaved per variant.
Usage: python scripts/bench-kv.py
"""
import json
import re
import statistics
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = Path(tempfile.gettempdir()) / "lcuda" / "llama-server.exe"
PORT = 8097
BASE = f"http://127.0.0.1:{PORT}"
BLOB = str(Path.home() / ".ollama" / "models" / "blobs"
           / "sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6")
SYS = ("You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, "
       "numbers or links. Keep code, URLs and names exact. Reply in the user's "
       "language. Give the shortest complete answer: no greeting, no heading or "
       "table unless the task needs one. Markdown only when it helps; fenced code "
       "blocks with a language tag for code.")
TASKS = [
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"]),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"]),
    ("py", "Write a Python function that returns the nth Fibonacci number. Only code.", ["def", "fibonacci"]),
    ("ram", "What does RAM do in a computer? Answer in three short sentences.", ["RAM"]),
    ("sky", "Why is the sky blue? Answer in three short sentences.", ["sky", "blue"]),
    ("os-fa", "سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو.", ["عامل"]),
]
FOREIGN = re.compile(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]")
VARIANTS = {
    "q8_0/q8_0": [],  # built into BASE
    "q4_0/q8_0": ["-ctk", "q4_0"],
    "q4_0/q4_0": ["-ctk", "q4_0", "-ctv", "q4_0"],
    "f16/f16": ["-ctk", "f16", "-ctv", "f16"],
}


def start(extra):
    tpl = ROOT / "scripts" / "chatml-template.jinja"
    cmd = [str(SERVER), "-m", BLOB, "--alias", "qwen2.5-3b",
           "-c", "2048", "-b", "1024", "-ub", "1024", "-np", "1", "-t", "6",
           "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "--kv-offload", "--host", "127.0.0.1", "--port", str(PORT),
           "--jinja", "--chat-template-file", str(tpl), "--cache-idle-slots",
           "--temp", "0.35", "--top-p", "0.85", "--top-k", "20",
           "--repeat-penalty", "1.15", "--threads-batch", "6",
           "--perf", "--poll", "100", "--prio", "2", "--prio-batch", "2", *extra]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            cwd=str(SERVER.parent))
    for _ in range(90):
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    proc.kill()
    raise RuntimeError("server did not start")


def call(prompt):
    body = {"model": "qwen2.5-3b",
            "messages": [{"role": "system", "content": SYS},
                         {"role": "user", "content": prompt}],
            "temperature": 0.35, "top_p": 0.85, "top_k": 20,
            "max_tokens": 320, "seed": 42}
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    wall = (time.perf_counter() - t0) * 1000
    t = d.get("timings") or {}
    return wall, (d.get("usage") or {}).get("completion_tokens") or 0, \
        t.get("predicted_per_second") or 0, d["choices"][0]["message"]["content"].strip()


def run_variant(name, extra):
    proc = start(extra)
    wall, tok, tps, ok = [], [], [], 0
    try:
        call(TASKS[0][1])  # warm-up
        for label, prompt, keys in TASKS:
            w, t, s, txt = call(prompt)
            wall.append(w)
            tok.append(t)
            tps.append(s)
            ok += all(k in txt for k in keys) and not FOREIGN.search(txt)
            print(f"  {name} {label} {w:.0f}ms tok={t} tps={s:.0f}", flush=True)
    finally:
        proc.terminate()
        for _ in range(20):
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        if proc.poll() is None:
            proc.kill()
    return {"median_ms": statistics.median(wall), "median_tok": statistics.median(tok),
            "median_tps": statistics.median(tps), "ok": ok, "n": len(wall)}


if __name__ == "__main__":
    results = {}
    for name, extra in VARIANTS.items():
        print(f"=== {name} ===", flush=True)
        try:
            r = run_variant(name, extra)
        except Exception as exc:
            print(f"{name}: FAILED {exc}", flush=True)
            continue
        results[name] = r
        print(f"=== {name}: {r} ===", flush=True)
    base = results.get("q8_0/q8_0")
    if base:
        for name, r in results.items():
            if name != "q8_0/q8_0":
                print(f"{name} vs q8_0/q8_0: wall {r['median_ms'] / base['median_ms']:.2f}x, "
                      f"tok/s {r['median_tps'] / base['median_tps']:.2f}x, quality {r['ok']}/{r['n']}")
