"""Compare llama-server variants on THIS machine, same model, same prompts.

Usage: python scripts/bench-server-variants.py
Starts the server itself per variant on a spare port, runs warm TTFT +
decode measurements and a fixed answer-quality check, then stops it.
Nothing is left running and no GPU/system setting is touched.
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
PORT = 8097
BASE = f"http://127.0.0.1:{PORT}"

PROMPTS = [
    ("math", "What is 2 + 3 * 4? Answer with only the number.", ["14"]),
    ("dune", "Who wrote the novel Dune? Answer in one short sentence.", ["Frank Herbert"]),
    ("capital-fa", "پایتخت بنگلادش چیست؟ در یک جمله کوتاه فارسی بگو.", ["داکا"]),
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"]),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"]),
    ("repeat", "List the numbers from 1 to 20 separated by commas. Only the numbers and commas.", ["1", "20"]),
]
FOREIGN = re.compile(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]")


def model_blob(name="qwen2.5:3b"):
    out = subprocess.run(["ollama", "show", "--modelfile", name],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=30).stdout or ""
    for line in out.splitlines():
        if line.startswith("FROM "):
            return line[5:].strip()
    raise RuntimeError(f"model blob not found: {name}")


def start(extra):
    tpl = ROOT / "scripts" / "chatml-template.jinja"
    extra = [model_blob("qwen2.5:1.5b-instruct") if a == "{DRAFT}" else a for a in extra]
    cmd = [str(SERVER), "-m", model_blob(), "--alias", "qwen2.5-3b",
           "-c", "2048", "-b", "1024", "-ub", "1024", "-np", "1", "-t", "6",
           "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "--kv-offload", "--host", "127.0.0.1", "--port", str(PORT),
           "--jinja", "--chat-template-file", str(tpl), "--cache-idle-slots",
           "--temp", "0.35", "--top-p", "0.85", "--top-k", "20",
           "--repeat-penalty", "1.15", "--threads-batch", "6",
           "--perf", "--poll", "100", "--prio", "2", "--prio-batch", "2", *extra]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            cwd=str(SERVER.parent))
    for _ in range(60):
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(1)
    proc.kill()
    raise RuntimeError("server did not start: " + " ".join(extra))


def chat(messages, max_tokens=220):
    body = json.dumps({"model": "qwen2.5-3b", "messages": messages,
                       "stream": False, "temperature": 0.35, "top_p": 0.85,
                       "top_k": 20, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    dt = (time.time() - t0) * 1000
    ch = d["choices"][0]
    text = ch["message"]["content"].strip()
    tim = ch.get("timings") or d.get("timings") or {}
    return text, dt, tim


def run_variant(name, extra):
    print(f"\n=== {name}: {' '.join(extra) or '(baseline)'} ===", flush=True)
    proc = start(extra)
    try:
        # warm up (first call loads/caches)
        chat([{"role": "user", "content": "Say hi in one short sentence."}], 16)
        rows = []
        for label, prompt, keys in PROMPTS:
            text, dt, tim = chat([{"role": "user", "content": prompt}])
            qok = all(k in text for k in keys)
            bad = bool(FOREIGN.search(text))
            rows.append((label, dt, tim, qok, bad, text))
            print(f"  {label:12s} {dt:7.0f}ms foreign={'BAD' if bad else 'no'} "
                  f"keys={'ok' if qok else 'MISS'} :: {text[:90]!r}", flush=True)
        # repeat one prompt 3x for a warm TTFT/decode read
        ttfts, tokps = [], []
        for _ in range(3):
            _, _, tim = chat([{"role": "user", "content": PROMPTS[3][1]}], 160)
            if tim.get("prompt_ms") is not None:
                ttfts.append(tim["prompt_ms"])
            if tim.get("predicted_per_second"):
                tokps.append(tim["predicted_per_second"])
        passed = sum(1 for r in rows if r[3] and not r[4])
        print(f"  quality: {passed}/{len(rows)}  "
              f"warm prompt_ms med={statistics.median(ttfts):.1f}  "
              f"decode tok/s med={statistics.median(tokps):.1f}" if ttfts else
              f"  quality: {passed}/{len(rows)}  (no timings)", flush=True)
        return passed, statistics.median(ttfts) if ttfts else None, \
            statistics.median(tokps) if tokps else None
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    variants = [
        ("baseline", []),
        ("draft-1.5b", ["--spec-type", "draft-simple", "-md", "{DRAFT}", "-ngld", "99"]),
        ("draft-1.5b-n3", ["--spec-type", "draft-simple", "-md", "{DRAFT}",
                           "-ngld", "99", "--spec-draft-n-max", "3"]),
        ("draft-1.5b-n8", ["--spec-type", "draft-simple", "-md", "{DRAFT}",
                           "-ngld", "99", "--spec-draft-n-max", "8"]),
        ("ngram-map-k", ["--spec-type", "ngram-map-k"]),
        ("ngram-map-k4v", ["--spec-type", "ngram-map-k4v"]),
        ("ngram-simple", ["--spec-type", "ngram-simple"]),
        ("ngram-cache", ["--spec-type", "ngram-cache"]),
    ]
    only = sys.argv[1:] or None
    results = {}
    for name, extra in variants:
        if only and name not in only:
            continue
        results[name] = run_variant(name, extra)
    print("\n--- SUMMARY ---")
    for name, (passed, pms, tokps) in results.items():
        print(f"{name:16s} quality={passed}/6 prompt_ms={pms} tok/s={tokps}")
