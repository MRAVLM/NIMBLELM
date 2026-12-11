"""Test draft-simple on GPU properly (previous round left draft on CPU).

Variants (same target weights + sampling, direct server):
  base : no speculation
  d1   : draft on GPU, n-max 2, p-min 0.75 (GGUF draft blob)
  d2   : draft on GPU, n-max 3, p-min 0.75
  d3   : draft on GPU, n-max 3, p-min 0.00 (binary default)
Interleaved rounds; quality = keyword keys. Server port 8097.
Usage: python scripts/bench-draft2.py
"""
import json
import os
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = str(Path(os.environ["TEMP"]) / "lcuda" / "llama-server.exe")
TPL = str(ROOT / "scripts" / "chatml-template.jinja")
_blobdir = Path.home() / ".ollama" / "models" / "blobs"
TARGET = str(
    _blobdir
    / "sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6"
)
DRAFT = str(
    _blobdir
    / "sha256-183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4"
)
PORT = 8097

TASKS = [
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"]),
    ("py", "Write a Python function that returns the nth Fibonacci number. Only code.", ["def"]),
    ("ram", "What does RAM do in a computer? Answer in three short sentences.", ["RAM"]),
    ("os-fa", "سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو.", ["عامل"]),
    ("sky", "Why is the sky blue? Answer in three short sentences.", ["sky"]),
    ("dict", "Define the word 'kernel' in one short sentence.", ["kernel"]),
]
BASE = ["-m", TARGET, "--alias", "qwen2.5-3b", "-c", "2048", "-b", "1024", "-ub", "1024",
        "-np", "1", "-t", "6", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--kv-offload", "--host", "127.0.0.1", "--port", str(PORT),
        "--jinja", "--chat-template-file", TPL, "--cache-idle-slots", "-bs",
        "--temp", "0.8", "--top-p", "0.9", "--top-k", "40", "--repeat-penalty", "1.1",
        "--threads-batch", "6", "--poll", "100", "--prio", "2", "--prio-batch", "2"]
VARIANTS = {
    "base": [],
    "d1": ["-md", DRAFT, "--spec-type", "draft-simple", "--spec-draft-device", "CUDA0",
           "--spec-draft-ngl", "99", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.75"],
    "d2": ["-md", DRAFT, "--spec-type", "draft-simple", "--spec-draft-device", "CUDA0",
           "--spec-draft-ngl", "99", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.75"],
    "d3": ["-md", DRAFT, "--spec-type", "draft-simple", "--spec-draft-device", "CUDA0",
           "--spec-draft-ngl", "99", "--spec-draft-n-max", "3"],
}
SYS = ("You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, "
       "numbers or links. Keep code, URLs and names exact. Reply in the user's "
       "language. Give the shortest complete answer: no greeting, no heading or "
       "table unless the task needs one. Markdown only when it helps; fenced code "
       "blocks with a language tag for code.")


def health():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def start(extra):
    env = dict(os.environ)
    env["GGML_CUDA_FORCE_MMQ"] = "1"
    log_path = Path(os.environ["TEMP"]) / f"benchdraft-{int(time.time())}.log"
    log = log_path.open("w")
    p = subprocess.Popen([SERVER, *BASE, *extra], stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(120):
        if health():
            return p, log
        if p.poll() is not None:
            return p, log
        time.sleep(0.5)
    return p, log


def call(prompt):
    body = json.dumps({
        "model": "qwen2.5-3b",
        "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
        "temperature": 0.35, "top_p": 0.85, "top_k": 20,
        "max_tokens": 320, "seed": 42}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return (time.time() - t0) * 1000, (d.get("usage") or {}).get("completion_tokens") or 0, \
        ch["message"]["content"].strip()


def run_variant(name, extra):
    p, log = start(extra)
    if p.poll() is not None or not health():
        print(f"{name}: SERVER FAILED TO START (rc={p.poll()})", flush=True)
        log.close()
        p.kill()
        return None
    wall, tok, ok = [], [], 0
    try:
        for _ in range(3):  # warm-up
            call(TASKS[0][1])
        for label, prompt, keys in TASKS:
            dt, t, text = call(prompt)
            wall.append(dt)
            tok.append(t)
            ok += all(k in text for k in keys)
            print(f"  {name} {label} {dt:.0f}ms tok={t}", flush=True)
    finally:
        p.terminate()
        for _ in range(20):
            if p.poll() is not None:
                break
            time.sleep(0.5)
        if p.poll() is None:
            p.kill()
        log.close()
    return {"median_ms": statistics.median(wall), "mean_ms": statistics.mean(wall),
            "median_tok": statistics.median(tok), "ok": ok, "n": len(wall)}


if __name__ == "__main__":
    results = {}
    for name, extra in VARIANTS.items():
        print(f"=== {name} ===", flush=True)
        r = run_variant(name, extra)
        results[name] = r
        print(f"=== {name}: {r} ===", flush=True)
    base = results.get("base")
    if base:
        for name, r in results.items():
            if r and name != "base":
                print(f"{name} vs base: median {r['median_ms'] / base['median_ms']:.2f}x, "
                      f"mean {r['mean_ms'] / base['mean_ms']:.2f}x, quality {r['ok']}/{r['n']}")
