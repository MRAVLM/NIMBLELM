"""Generic server-flag sweep on the same model/prompts/quality check.

Variants change only llama-server flags (no weights, no quant, no sampling):
threads, batch sizes, poll level, priority, KV cache type. A variant wins
only if warm decode is clearly faster AND quality stays equal.
"""
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = Path(tempfile.gettempdir()) / "lcuda" / "llama-server.exe"
PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"
FOREIGN = re.compile(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]")
PROMPTS = [
    ("math", "What is 2 + 3 * 4? Answer with only the number.", ["14"]),
    ("dune", "Who wrote the novel Dune? Answer in one short sentence.", ["Frank Herbert"]),
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"]),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"]),
    ("repeat", "List the numbers from 1 to 20 separated by commas. Only the numbers and commas.", ["1", "20"]),
]


def blob():
    out = subprocess.run(["ollama", "show", "--modelfile", "qwen2.5:3b"],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=30).stdout or ""
    for line in out.splitlines():
        if line.startswith("FROM "):
            return line[5:].strip()
    raise RuntimeError("blob missing")


def build(extra):
    tpl = ROOT / "scripts" / "chatml-template.jinja"
    return [str(SERVER), "-m", blob(), "--alias", "qwen2.5-3b", "-c", "2048",
            "-b", "1024", "-ub", "1024", "-np", "1", "-t", "6", "-ngl", "99",
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--kv-offload",
            "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
            "--chat-template-file", str(tpl), "--cache-idle-slots", "--perf",
            "--temp", "0.35", "--top-p", "0.85", "--top-k", "20",
            "--repeat-penalty", "1.15", "--threads-batch", "6",
            "--poll", "100", "--prio", "2", "--prio-batch", "2", *extra]


def start(extra):
    proc = subprocess.Popen(build(extra), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, cwd=str(SERVER.parent))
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
                       "top_k": 20, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    tim = ch.get("timings") or d.get("timings") or {}
    if not tim:
        usage = d.get("usage") or {}
        tim = {"prompt_tokens": usage.get("prompt_tokens")}
    return ch["message"]["content"].strip(), (time.time() - t0) * 1000, tim


def run(name, extra):
    proc = start(extra)
    try:
        call("Say hi in one short sentence.", 16)
        passed = 0
        for _, prompt, keys in PROMPTS:
            text, _, _ = call(prompt)
            if all(k in text for k in keys) and not FOREIGN.search(text):
                passed += 1
        speeds, prompts_ms = [], []
        for _ in range(3):
            _, _, tim = call(PROMPTS[2][1], 160)
            if tim.get("predicted_per_second"):
                speeds.append(tim["predicted_per_second"])
            if tim.get("prompt_ms") is not None:
                prompts_ms.append(tim["prompt_ms"])
        sp = statistics.median(speeds) if speeds else float("nan")
        pm = statistics.median(prompts_ms) if prompts_ms else float("nan")
        print(f"{name:26s} quality={passed}/5 decode={sp:6.1f} tok/s prompt_ms={pm:6.1f}", flush=True)
        return passed, sp, pm
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    variants = {
        "baseline": [],
        "threads4": ["-t", "4", "--threads-batch", "4"],
        "threads8": ["-t", "8", "--threads-batch", "8"],
        "batch512": ["-b", "512", "-ub", "512"],
        "batch2048": ["-b", "2048", "-ub", "2048"],
        "poll50": ["--poll", "0"],
        "kv-f16": ["-ctk", "f16", "-ctv", "f16"],
        "kv-q4": ["-ctk", "q4_0", "-ctv", "q4_0"],
        "flash-off": ["-fa", "off"],
    }
    only = sys.argv[1:] or list(variants)
    for name in only:
        run(name, variants[name])
