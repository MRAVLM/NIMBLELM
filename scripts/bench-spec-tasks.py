"""Speculative modes by TASK type on this machine (same weights/sampling).

GitHub findings (SOTAAZ, DGX Spark notes, dev.to): ngram spec is ~1.0x on
free prose but 2-6x on paste/rewrite/code-copy. So the win is task-based:
measure chat (EN/FA), code, rewrite, and extraction per mode, interleaved,
fresh prompts each round (repeats inflate ngram-mod). Keep a mode only if
it wins on its task AND does not lose on chat.

Usage: python scripts/bench-spec-tasks.py [mode ...]
Modes: none, ngram-simple, ngram-mod, ngram-both, no-host, cpu-strict, threads10
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = Path(tempfile.gettempdir()) / "lcuda" / "llama-server.exe"
PORT = 8097
BASE = f"http://127.0.0.1:{PORT}"

ROUNDS = [
    {"chat-en": "Explain what a cache is in three short sentences.",
     "chat-fa": "کار خانه چیست؟ در سه جمله کوتاه فارسی بگو.",
     "code": "Write a Python function to reverse a string. Only code.",
     "rewrite": "Rewrite friendlier, keep facts: The train leaves platform 4 at 07:30, tickets are non-refundable.",
     "extract": "From this text, list only the dates: Contract signed 2024-03-02, "
     "review on 2025-11-19, ends 2026-01-05. Dates only."},
    {"chat-en": "Why is the sky blue? Answer in three short sentences.",
     "chat-fa": "چرا آسمان آبی است؟ در سه جمله کوتاه فارسی بگو.",
     "code": "Write a Python function to sum a list of numbers. Only code.",
     "rewrite": "Rewrite friendlier, keep facts: The library closes early on Fridays at 18:00 this month.",
     "extract": "From this text, list only the dates: Born 1990-06-14, "
     "moved 2019-09-01, married 2022-02-08. Dates only."},
]
ALLKEYS = [
    {"chat-en": ["cache"], "chat-fa": ["خانه"],
     "code": ["def"], "rewrite": ["07:30"],
     "extract": ["2024-03-02", "2025-11-19"]},
    {"chat-en": ["light"], "chat-fa": ["آسمان"],
     "code": ["def", "sum"], "rewrite": ["18:00"],
     "extract": ["1990-06-14", "2019-09-01"]},
]


FALLBACK = (Path.home() / ".ollama" / "models" / "blobs"
            / "sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6")


def blob():
    out = subprocess.run(["ollama", "show", "--modelfile", "qwen2.5:3b"],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=30).stdout or ""
    for line in out.splitlines():
        if line.startswith("FROM "):
            p = Path(line[5:].strip())
            if p.exists():
                return str(p)
    if FALLBACK.exists():
        return str(FALLBACK)
    raise RuntimeError("blob missing")


def start(extra):
    tpl = ROOT / "scripts" / "chatml-template.jinja"
    cmd = [str(SERVER), "-m", blob(), "--alias", "qwen2.5-3b", "-c", "2048",
           "-b", "1024", "-ub", "1024", "-np", "1", "-t", "6", "-ngl", "99",
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--kv-offload",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--chat-template-file", str(tpl), "--cache-idle-slots", "--perf",
           "--temp", "0.35", "--top-p", "0.85", "--top-k", "20",
           "--repeat-penalty", "1.15", "--threads-batch", "6", "-bs",
           "--poll", "100", "--prio", "2", "--prio-batch", "2", *extra]
    env = dict(os.environ)
    env["GGML_CUDA_FORCE_MMQ"] = "1"
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            cwd=str(SERVER.parent), env=env)
    for _ in range(60):
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(1)
    proc.kill()
    raise RuntimeError("no start: " + " ".join(extra))


def call(prompt, max_tokens=220):
    body = json.dumps({"model": "qwen2.5-3b",
                       "messages": [{"role": "user", "content": prompt}],
                       "stream": False, "temperature": 0.35, "top_p": 0.85,
                       "top_k": 20, "max_tokens": max_tokens, "seed": 7}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return ch["message"]["content"].strip(), (time.time() - t0) * 1000, \
        ch.get("timings") or d.get("timings") or {}


def run_mode(name, extra):
    proc = start(extra)
    try:
        call("Say hi in one short sentence.", 16)
        per_task = {t: {"wall": [], "sp": [], "ok": 0} for t in ROUNDS[0]}
        for ri, tasks in enumerate(ROUNDS):
            for label, prompt in tasks.items():
                text, dt, tim = call(prompt)
                ok = all(k in text for k in ALLKEYS[ri].get(label, []))
                per_task[label]["wall"].append(dt)
                per_task[label]["ok"] += ok
                if tim.get("predicted_per_second"):
                    per_task[label]["sp"].append(tim["predicted_per_second"])
        print(f"\n=== {name} ===")
        for label, r in per_task.items():
            w = statistics.median(r["wall"])
            s = statistics.median(r["sp"]) if r["sp"] else float("nan")
            print(f"  {label:8s} wall_med={w:7.0f}ms decode={s:6.1f} tok/s keys={r['ok']}/2", flush=True)
        return per_task
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


MODES = {
    "none": [],
    "ngram-simple": ["--spec-type", "ngram-simple"],
    "ngram-mod": ["--spec-type", "ngram-mod"],
    "ngram-both": ["--spec-type", "ngram-simple,ngram-mod"],
    "no-host": ["--no-host"],
    "cpu-strict": ["--cpu-strict", "1"],
    "threads10": ["-t", "10", "--threads-batch", "10"],
    "combo": ["--no-host", "--cpu-strict", "1", "-t", "10", "--threads-batch", "10"],
    "combo-nohost": ["--no-host", "-t", "10", "--threads-batch", "10"],
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(MODES)
    results = {}
    for n in names:
        results[n] = run_mode(n, MODES[n])
    print("\n--- TASK wall medians (ms) ---")
    labels = list(ROUNDS[0])
    print("mode          " + "".join(f"{lab:>10s}" for lab in labels))
    for n, per in results.items():
        row = "".join(f"{statistics.median(per[lab]['wall']):10.0f}" for lab in labels)
        print(f"{n:14s}{row}")
