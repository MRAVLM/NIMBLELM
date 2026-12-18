"""A/B one new flag at a time against the production baseline.

Same model weights (Qwen2.5 3B Q4_K_M from Ollama), same sampling,
same fixed prompts. A variant is kept only if decode is clearly faster
(median of 3 warm runs, >=8% better) AND the quality check is unchanged.

New flags come from GitHub work found 2026-12-10:
  -bs   --backend-sampling  (ggml-org/llama.cpp issue #27050, PR #25532)
  -sm none                  (single-GPU split mode, server README)
  GGML_CUDA_GRAPH_OPT=1     (discussion #17621, env var at process start)
  -ctk f16 -ctv f16 at -c 2048  (KV guide: f16 fastest when it fits;
                                 earlier sweep ran at -c 2048 too but with
                                 the old binary defaults; re-measure clean)
  --no-mmap                 (server README: no page cache overhead)

Usage: python scripts/bench-new-flags.py [name ...]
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

PROMPTS = [
    ("math", "What is 2 + 3 * 4? Answer with only the number.", ["14"]),
    ("dune", "Who wrote the novel Dune? Answer in one short sentence.", ["Frank Herbert"]),
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"]),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"]),
    ("repeat", "List the numbers from 1 to 20 separated by commas. Only the numbers and commas.", ["1", "20"]),
]


def blob(name="qwen2.5:3b"):
    out = subprocess.run(["ollama", "show", "--modelfile", name],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=30).stdout or ""
    for line in out.splitlines():
        if line.startswith("FROM "):
            return line[5:].strip()
    raise RuntimeError(f"blob missing: {name}")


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


def start(extra, env_extra=None):
    env = dict(os.environ)
    env["GGML_CUDA_FORCE_MMQ"] = "1"
    if env_extra:
        env.update(env_extra)
    proc = subprocess.Popen(build(extra), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, cwd=str(SERVER.parent), env=env)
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
    return ch["message"]["content"].strip(), (time.time() - t0) * 1000, \
        ch.get("timings") or d.get("timings") or {}


def run(name, extra, env_extra=None):
    proc = start(extra, env_extra)
    try:
        call("Say hi in one short sentence.", 16)
        passed = 0
        for _, prompt, keys in PROMPTS:
            text, _, _ = call(prompt)
            if all(k in text for k in keys):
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
        print(f"{name:22s} quality={passed}/5 decode={sp:6.1f} tok/s prompt_ms={pm:6.1f}", flush=True)
        return passed, sp, pm
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    variants = {
        "baseline": ([], None),
        "backend-sampling": (["-bs"], None),
        "graph-opt": ([], {"GGML_CUDA_GRAPH_OPT": "1"}),
        "split-none": (["-sm", "none"], None),
        "kv-f16": (["-ctk", "f16", "-ctv", "f16"], None),
        "no-mmap": (["--no-mmap"], None),
        "combo": (["-bs", "-sm", "none"], {"GGML_CUDA_GRAPH_OPT": "1"}),
    }
    only = sys.argv[1:] or list(variants)
    for name in only:
        extra, env = variants[name]
        run(name, extra, env)
