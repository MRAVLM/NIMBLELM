"""Does prompt-cache reuse help repeated system prompts / prefixes?

Same model, same server flags as serve-llamacpp-opt.ps1. Measures:
  A) first call            B) same prompt again (cache hit expected)
  C) same system, new user D) long shared prefix, new tail
Baseline (no --cache-reuse) vs --cache-reuse 64 vs 256.
"""
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = Path(tempfile.gettempdir()) / "lcuda" / "llama-server.exe"
PORT = 8098
BASE = f"http://127.0.0.1:{PORT}"
SYSTEM = ("You are NimbleLM, a helpful assistant. Reply in Persian only, with short "
          "sentences and common words. " * 40)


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
           "--chat-template-file", str(tpl), "--cache-idle-slots",
           "--perf", "--poll", "100", "--prio", "2", "--prio-batch", "2", *extra]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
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
    raise RuntimeError("no start")


def call(msgs):
    body = json.dumps({"model": "qwen2.5-3b", "messages": msgs, "stream": False,
                       "temperature": 0.35, "top_p": 0.85, "top_k": 20,
                       "max_tokens": 120}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    usage = d.get("usage") or {}
    tim = dict(ch.get("timings") or {})
    tim.setdefault("prompt_tokens", usage.get("prompt_tokens"))
    tim.setdefault("cache_n", (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    return (time.time() - t0) * 1000, tim, ch["message"]["content"].strip()


def scenario(proc, label):
    U1 = [{"role": "system", "content": SYSTEM},
          {"role": "user", "content": "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده."}]
    U2 = [{"role": "system", "content": SYSTEM},
          {"role": "user", "content": "فرق حافظه RAM و SSD چیست؟ در سه جمله فارسی بگو."}]
    _, t_first, _ = call(U1)
    ms, t_same, _ = call(U1)
    _, t_newtail, _ = call(U2)
    def fmt(t):
        return f"prompt={t.get('prompt_n')}tok/{t.get('prompt_ms',0):.1f}ms cache={t.get('cache_n')}"
    line = (f"{label:22s} first[{fmt(t_first)}] same[{fmt(t_same)}] "
            f"newtail[{fmt(t_newtail)}] wall_same={ms:.0f}ms")
    print(line, flush=True)
    return t_first, t_same, t_newtail


if __name__ == "__main__":
    for name, extra in [("baseline", []), ("cache-reuse64", ["--cache-reuse", "64"]),
                        ("cache-reuse256", ["--cache-reuse", "256"])]:
        proc = start(extra)
        try:
            scenario(proc, name)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
