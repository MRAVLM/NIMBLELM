"""Interleaved A/B: baseline vs backend-sampling, same prompts.

Runs: base, bs, base, bs, base, bs (6 blocks). Each block = 1 warm call +
3 timed calls. Medians per mode decide. GPU clocks drift between calls,
so alternation spreads that drift evenly across both modes.
Also checks answers are identical-ish (same keywords, greedy-ish check
with fixed seed via temperature 0.35 -- only keywords counted).
"""
import json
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


def blob():
    out = subprocess.run(["ollama", "show", "--modelfile", "qwen2.5:3b"],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=30).stdout or ""
    for line in out.splitlines():
        if line.startswith("FROM "):
            return line[5:].strip()
    raise RuntimeError("blob missing")


def start(extra):
    tpl = ROOT / "scripts" / "chatml-template.jinja"
    cmd = [str(SERVER), "-m", blob(), "--alias", "qwen2.5-3b", "-c", "2048",
           "-b", "1024", "-ub", "1024", "-np", "1", "-t", "6", "-ngl", "99",
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--kv-offload",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--chat-template-file", str(tpl), "--cache-idle-slots", "--perf",
           "--temp", "0.35", "--top-p", "0.85", "--top-k", "20",
           "--repeat-penalty", "1.15", "--threads-batch", "6",
           "--poll", "100", "--prio", "2", "--prio-batch", "2", *extra]
    env = dict(__import__("os").environ)
    env["GGML_CUDA_FORCE_MMQ"] = "1"
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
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


def call(prompt, max_tokens=160, seed=None):
    body = json.dumps({"model": "qwen2.5-3b",
                       "messages": [{"role": "user", "content": prompt}],
                       "stream": False, "temperature": 0.35, "top_p": 0.85,
                       "top_k": 20, "max_tokens": max_tokens,
                       "seed": seed}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    tim = ch.get("timings") or d.get("timings") or {}
    return ch["message"]["content"].strip(), tim


def block(extra):
    proc = start(extra)
    try:
        call("Say hi in one short sentence.", 16)
        speeds, pms, walls, texts = [], [], [], []
        for _bi in range(3):
            t0 = time.time()
            text, tim = call("What is the difference between CPU and GPU? "
                             "Answer in four short sentences.", seed=42)
            walls.append((time.time() - t0) * 1000)
            texts.append(text)
            if tim.get("predicted_per_second"):
                speeds.append(tim["predicted_per_second"])
            if tim.get("prompt_ms") is not None:
                pms.append(tim["prompt_ms"])
        return speeds, pms, walls, texts
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    modes = {"baseline": [], "backend-sampling": ["-bs"]}
    results = {k: {"sp": [], "pm": [], "wall": [], "texts": []} for k in modes}
    order = ["baseline", "backend-sampling"] * 3
    for i, name in enumerate(order):
        sp, pm, wall, texts = block(modes[name])
        results[name]["sp"] += sp
        results[name]["pm"] += pm
        results[name]["wall"] += wall
        results[name]["texts"] += texts
        print(f"block{i} {name:18s} sp={[round(x,1) for x in sp]} "
              f"pm={[round(x,1) for x in pm]} wall={[round(x) for x in wall]}", flush=True)
    print("\n--- MEDIANS (n=9 each) ---")
    for name, r in results.items():
        print(f"{name:18s} decode={statistics.median(r['sp']):6.1f} tok/s  "
              f"prompt_ms={statistics.median(r['pm']):6.1f}  "
              f"wall_ms={statistics.median(r['wall']):7.0f}  "
              f"sp_min={min(r['sp']):.1f} sp_max={max(r['sp']):.1f}  "
              f"wall_min={min(r['wall']):.0f} wall_max={max(r['wall']):.0f}")
        ok = sum(1 for t in r["texts"] if "CPU" in t and "GPU" in t)
        print(f"{'  quality(FB keys)':18s} {ok}/9  sample={r['texts'][0][:70]!r}")
