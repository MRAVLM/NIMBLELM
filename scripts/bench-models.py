"""One benchmark for speed, quality and the other installed models.

Phase 1 (+80% check, interleaved A/B, same model and same server):
  old = the long Markdown UI system prompt + 1024-token cap + repeat_penalty 1.1
  new = the exact UI system prompt from ui/dist/index.html + 320-token cap
        (code 1024) + repeat_penalty 1.0
  Target: new median <= old median / 1.8 (the +80% goal), equal quality.

Phase 2 (same new shape, every backend that is really installed):
  optimized = Qwen2.5 3B on the direct llama-server (port 8091)
  local     = Qwen2.5 3B on Ollama (port 11434)
  fast      = Qwen2.5 1.5B on Ollama

Gateway must run on 8000. Usage: python scripts/bench-models.py [rounds] [ab|models|all]
"""
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

OLD = (
    "You are NimbleLM, a helpful assistant. Be accurate. If a fact is missing "
    "or uncertain, say so. Never invent facts, names, numbers, links or "
    "sources. Keep code, URLs and names exactly as written. Always answer "
    "in Markdown, like ChatGPT. Start with a short heading (##) when the "
    "answer has more than one part. Use short paragraphs, **bold** for key "
    "terms, bullet or numbered lists for steps, a Markdown table for "
    "comparisons, and fenced code blocks with a language tag for code. "
    "The user wrote in English. Reply in English only."
)
# The exact strings the UI builds in ui/dist/index.html (inflatePromptAndSend).
ACCURATE = (
    "Be accurate; if unsure say so; never invent facts, names, numbers or links. "
    "Keep code, URLs and names exact. "
    "Answer clearly and directly. Markdown only when it helps: plain short sentences first."
)
BUDGET = (
    "Use at most two short sentences or 30 words. No preamble, no closing line, "
    "no heading. For code, output only the code fence with a language tag."
)
PERSIAN_STYLE = (
    "Persian style: write natural, correct, simple Persian in short sentences with "
    "common words. Correct punctuation. If a word is not certain, write the English "
    "word instead of inventing one. Never mix characters from other scripts (no "
    "Chinese, Cyrillic, or stray Arabic) inside a Persian sentence. Keep code, "
    "identifiers, names and English technical terms exactly as written. Start with "
    "the answer, not with a greeting."
)
RTL = re.compile(r"[\u0600-\u06ff]")


def ui_prompt(prompt: str) -> str:
    """Build the same system text the chat UI sends for this user message."""
    if RTL.search(prompt):
        head = ("You are NimbleLM. The user wrote in a right-to-left language (Persian "
                "or Arabic). Reply in the same language only. For Persian, use natural "
                "Persian. Do not switch to English.")
        return "\n\n".join([head, ACCURATE, BUDGET, PERSIAN_STYLE])
    head = ("You are NimbleLM. Reply in the same language as the user's last message. "
            "Do not switch languages.")
    return "\n\n".join([head, ACCURATE, BUDGET])
TASKS = [
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"], False),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"], False),
    ("py", "Write a Python function that returns the nth Fibonacci number. Only code.", ["def", "fibonacci"], True),
    ("ram", "What does RAM do in a computer? Answer in three short sentences.", ["RAM"], False),
    ("sky", "Why is the sky blue? Answer in three short sentences.", ["sky", "blue"], False),
    ("os-fa", "سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو.", ["عامل"], False),
]
FOREIGN = re.compile(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]")
URL = "http://127.0.0.1:8000/v1/chat/completions"


def call(backend, system, cap, prompt, rp):
    body = json.dumps({
        "model": backend,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0.35, "top_p": 0.85, "top_k": 20,
        "max_tokens": cap, "seed": 42, "repeat_penalty": rp}).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return (time.perf_counter() - t0) * 1000, 0, f"HTTP {e.code}: {e.read()[:200]!r}"
    ch = d["choices"][0]
    usage = d.get("usage") or {}
    return ((time.perf_counter() - t0) * 1000,
            usage.get("completion_tokens") or 0,
            ch["message"]["content"].strip())


def ok_text(text, keys):
    return all(k in text for k in keys) and not FOREIGN.search(text)


def new_arm():
    unload_ollama()
    acc = {"old": {"wall": [], "tok": [], "ok": 0, "n": 0},
           "new": {"wall": [], "tok": [], "ok": 0, "n": 0}}
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for rd in range(rounds):
        arms = ([("old", OLD, 1024, 1.1), ("new", None, 320, 1.0)] if rd % 2 == 0
                else [("new", None, 320, 1.0), ("old", OLD, 1024, 1.1)])
        for label, prompt, keys, is_code in TASKS:
            for arm, system, cap, rp in arms:
                c = 1024 if is_code else cap
                if system is None:
                    system = ui_prompt(prompt)
                dt, tok, text = call("optimized", system, c, prompt, rp)
                ok = ok_text(text, keys)
                a = acc[arm]
                a["wall"].append(dt)
                a["tok"].append(tok or (len(text) / 4))
                a["ok"] += ok
                a["n"] += 1
                print(f"r{rd} {label:8s} {arm:3s} {dt:7.0f}ms out={tok:3d} ok={ok}", flush=True)
    print("\n--- PHASE 1: +80% check (optimized backend, 6 tasks) ---", flush=True)
    for arm, a in acc.items():
        print(f"{arm:3s} median={statistics.median(a['wall']):.0f}ms "
              f"mean={statistics.mean(a['wall']):.0f}ms "
              f"median_tokens={statistics.median(a['tok']):.0f} "
              f"quality={a['ok']}/{a['n']}", flush=True)
    om = statistics.median(acc["old"]["wall"])
    nm = statistics.median(acc["new"]["wall"])
    print(f"median speedup {om / nm:.2f}x; target 1.80x -> "
          f"{'MET' if nm <= om / 1.8 else 'NOT MET'}", flush=True)
    return om, nm, acc["old"]["ok"], acc["old"]["n"], acc["new"]["ok"], acc["new"]["n"]

def unload_ollama() -> None:
    """Unload Ollama models so they do not take VRAM from the llama-server."""
    for model in ("qwen2.5:3b", "qwen2.5:1.5b-instruct"):
        body = json.dumps({"model": model, "keep_alive": 0}).encode()
        req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60):
                pass
        except Exception as exc:  # unloading is best effort
            print(f"unload {model} skipped: {exc}", flush=True)
    time.sleep(2)


def per_model(backends, rounds=2):
    print("\n--- PHASE 2: every installed model, same 6 tasks, new shape ---", flush=True)
    out = {}
    for backend in backends:
        unload_ollama()
        wall, tok, ok, n = [], [], 0, 0
        for rd in range(rounds):
            for label, prompt, keys, is_code in TASKS:
                dt, t, text = call(backend, ui_prompt(prompt), 1024 if is_code else 320, prompt, 1.0)
                good = ok_text(text, keys)
                wall.append(dt)
                tok.append(t or (len(text) / 4))
                ok += good
                n += 1
                print(f"{backend:9s} r{rd} {label:8s} {dt:7.0f}ms out={t:3d} ok={good}", flush=True)
        out[backend] = (statistics.median(wall), statistics.mean(wall),
                        statistics.median(tok), ok, n)
        print(f"{backend:9s} median={statistics.median(wall):.0f}ms "
              f"mean={statistics.mean(wall):.0f}ms "
              f"median_tokens={statistics.median(tok):.0f} quality={ok}/{n}", flush=True)
    return out


if __name__ == "__main__":
    mode = sys.argv[2] if len(sys.argv) > 2 else "all"
    if mode in ("ab", "all"):
        new_arm()
    if mode in ("models", "all"):
        per_model(["optimized", "local", "fast"])
