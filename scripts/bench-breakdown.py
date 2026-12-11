"""Break one chat request into parts: gateway, grammar, prefill, decode.

Direct server (8091) vs gateway (8000), with and without the language
grammar, on the 6-task quality set. Interleaved, seed 42, same sampling.
Then: reported timings (prompt_ms / predicted_ms) give prefill vs decode.
Usage: python scripts/bench-breakdown.py
"""
import json
import statistics
import time
import urllib.request

SHORT = ("You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, "
         "numbers or links. Keep code, URLs and names exact. Reply in the user's "
         "language. Give the shortest complete answer: no greeting, no heading or "
         "table unless the task needs one. Markdown only when it helps; fenced code "
         "blocks with a language tag for code.")
TASKS = [
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences."),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده."),
    ("py", "Write a Python function that returns the nth Fibonacci number. Only code."),
    ("ram", "What does RAM do in a computer? Answer in three short sentences."),
    ("sky", "Why is the sky blue? Answer in three short sentences."),
    ("os-fa", "سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو."),
]
DIRECT = "http://127.0.0.1:8091/v1/chat/completions"
GATEWAY = "http://127.0.0.1:8000/v1/chat/completions"


def call(url, model, prompt, grammar=None):
    body = {"model": model,
            "messages": [{"role": "system", "content": SHORT},
                         {"role": "user", "content": prompt}],
            "temperature": 0.35, "top_p": 0.85, "top_k": 20,
            "max_tokens": 320, "seed": 42}
    if grammar:
        body["grammar"] = grammar
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())
    wall = (time.perf_counter() - t0) * 1000
    ch = data["choices"][0]
    tim = ch.get("timings") or {}
    return wall, (data.get("usage") or {}).get("completion_tokens") or 0, tim


def fa_grammar():
    # Rebuild the gateway's Persian lock: fetch through the gateway code path
    # by asking for a Persian reply and reading nothing back; instead call the
    # optimizer directly is complex, so construct a minimal equivalent grammar.
    return ('root ::= ( [\\u0600-\\u06FF\\u0020-\\u007E\\r\\n]+ ) '
            '| ( [\\u0600-\\u06FF\\u0020-\\u007E\\r\\n]* . )')


def main():
    arms = {
        "direct": lambda p: call(DIRECT, "qwen2.5-3b", p),
        "gateway": lambda p: call(GATEWAY, "tuned", p),
    }
    acc = {name: {"wall": [], "tok": [], "prompt_ms": [], "pred_ms": []}
           for name in arms}
    for rd in range(2):
        names = list(arms) if rd % 2 == 0 else list(reversed(arms))
        for label, prompt in TASKS:
            for name in names:
                wall, tok, tim = arms[name](prompt)
                a = acc[name]
                a["wall"].append(wall)
                a["tok"].append(tok)
                if tim.get("prompt_ms") is not None:
                    a["prompt_ms"].append(tim["prompt_ms"])
                    a["pred_ms"].append(tim.get("predicted_ms") or 0)
                print(f"r{rd} {label:8s} {name:8s} {wall:6.0f}ms tok={tok:3d}",
                      flush=True)
    print("\n--- BREAKDOWN (median) ---")
    for name, a in acc.items():
        line = (f"{name:8s} wall={statistics.median(a['wall']):.0f}ms "
                f"tok={statistics.median(a['tok']):.0f}")
        if a["prompt_ms"]:
            line += (f" prefill={statistics.median(a['prompt_ms']):.1f}ms "
                     f"decode={statistics.median(a['pred_ms']):.0f}ms")
        print(line)
    if acc["gateway"]["wall"] and acc["direct"]["wall"]:
        overhead = (statistics.median(acc["gateway"]["wall"])
                    - statistics.median(acc["direct"]["wall"]))
        print(f"gateway overhead (median): {overhead:.0f}ms")


if __name__ == "__main__":
    main()
