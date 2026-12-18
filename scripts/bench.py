"""One benchmark tool for every latency and quality check in this project.

Every command sends the same six tasks, through the gateway on port 8000 unless
it says otherwise, and reports median / mean / median tokens / tok/s / quality.
Quality means: the required keywords are present and no foreign-script glyph
leaked into the answer.

Commands
  ab      [rounds]                 old UI shape vs shipped shape (default 8 rounds)
  multi   [rounds] [backend ...]   the same arms for each installed model
  models  [rounds] [backend ...]   shipped shape only, one line per model
  budget  [rounds] [arm ...]       answer budgets 30 / 24 / 20 words
  cap     [rounds]                 output caps 320 / 128 / 96
  prompt  [rounds]                 three response-shaping texts
  temp    [rounds]                 temperature 0.35 vs 0.2
  server  <portA> <portB> [rounds] direct llama-server A/B, no gateway

Examples
  python scripts/bench.py ab
  python scripts/bench.py multi 8 local fast
  python scripts/bench.py server 8091 8092 3

Notes
  - The old arm is the UI before these rounds: long Markdown prompt, cap 1024,
    repeat_penalty 1.1.
  - The new arm uses CHAT_CAP (128), the same chat cap the UI ships.
  - Ollama models are unloaded (keep_alive 0) before a block, so they never take
    VRAM from the llama-server mid-run. A finally block loads the 1.5B fast
    model back with its 24h keep-alive, so a run or Ctrl+C leaves it warm.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request

GATEWAY = "http://127.0.0.1:8000/v1/chat/completions"
# Must match the shipped chat cap in ui/dist/index.html. Code asks still get 1024.
CHAT_CAP = 128
FOREIGN = re.compile(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]")
RTL = re.compile(r"[\u0600-\u06ff]")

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

# The exact strings the UI builds in ui/dist/index.html.
ACCURATE = (
    "Be accurate; if unsure say so; never invent facts, names, numbers or links. "
    "Keep code, URLs and names exact. "
    "Answer clearly and directly. Markdown only when it helps: plain short sentences first."
)
BUDGET = (
    "Use at most two short sentences or 24 words. No preamble, no closing line, "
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

# (label, prompt, required keywords, is_code)
TASKS = [
    ("cpu-en", "What is the difference between CPU and GPU? Answer in four short sentences.", ["CPU", "GPU"], False),
    ("cpu-fa", "تفاوت CPU و GPU را در چهار جمله کوتاه فارسی توضیح بده.", ["CPU", "GPU"], False),
    ("py", "Write a Python function that returns the nth Fibonacci number. Only code.", ["def", "fibonacci"], True),
    ("ram", "What does RAM do in a computer? Answer in three short sentences.", ["RAM"], False),
    ("sky", "Why is the sky blue? Answer in three short sentences.", ["sky", "blue"], False),
    ("os-fa", "سیستم عامل چیست؟ در سه جمله کوتاه فارسی بگو.", ["عامل"], False),
]


def ui_prompt(text: str, budget: str = BUDGET) -> str:
    """Build the same system text the chat UI sends for this user message."""
    if RTL.search(text):
        head = ("You are NimbleLM. The user wrote in a right-to-left language (Persian "
                "or Arabic). Reply in the same language only. For Persian, use natural "
                "Persian. Do not switch to English.")
        return "\n\n".join([head, ACCURATE, budget, PERSIAN_STYLE])
    head = ("You are NimbleLM. Reply in the same language as the user's last message. "
            "Do not switch languages.")
    return "\n\n".join([head, ACCURATE, budget])


def call(target: str, model: str, system: str, cap: int, prompt: str, rp: float,
         temperature: float = 0.35) -> tuple[float, int, str, str]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": temperature, "top_p": 0.85, "top_k": 20,
        "max_tokens": cap, "seed": 42, "repeat_penalty": rp}).encode()
    request = urllib.request.Request(target, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        data = json.loads(response.read())
    choice = data["choices"][0]
    return ((time.perf_counter() - started) * 1000,
            (data.get("usage") or {}).get("completion_tokens") or 0,
            choice["message"]["content"].strip(),
            choice.get("finish_reason") or "")


def good(text: str, keys: list[str]) -> bool:
    return all(k in text for k in keys) and not FOREIGN.search(text)


FAST_MODEL = "qwen2.5:1.5b-instruct"
FAST_KEEP_ALIVE = "24h"
# Must match configs/gateway-local.yaml for the fast backend, or Ollama reloads
# the model on the next request with a different context size.
FAST_OPTIONS = {"num_ctx": 8192, "num_batch": 512, "num_thread": 6}
_UNLOADED_OLLAMA = False


def unload_ollama() -> None:
    """Unload Ollama models so they do not take VRAM from the llama-server."""
    global _UNLOADED_OLLAMA
    _UNLOADED_OLLAMA = True
    for model in ("qwen2.5:3b", FAST_MODEL):
        body = json.dumps({"model": model, "keep_alive": 0}).encode()
        request = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=60):
                pass
        except OSError as exc:  # unloading is best effort
            print(f"unload {model} skipped: {exc}", flush=True)
    time.sleep(2)


def restore_fast_model() -> None:
    """Load the fast model back after a bench run, even on Ctrl+C."""
    if not _UNLOADED_OLLAMA:
        return
    body = json.dumps({
        "model": FAST_MODEL,
        "messages": [],
        "keep_alive": FAST_KEEP_ALIVE,
        "options": FAST_OPTIONS,
    }).encode()
    request = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60):
            pass
    except OSError as exc:  # restore is best effort
        print(f"restore {FAST_MODEL} skipped: {exc}", flush=True)


class Arm:
    def __init__(self) -> None:
        self.wall: list[float] = []
        self.tok: list[int] = []
        self.ok = 0
        self.n = 0
        self.cut = 0

    def add(self, wall: float, tok: int, ok: bool, finish: str) -> None:
        self.wall.append(wall)
        self.tok.append(tok)
        self.ok += ok
        self.n += 1
        self.cut += finish == "length"

    def line(self, name: str) -> str:
        ordered = sorted(self.wall)
        secs = sum(ordered) / 1000
        p90 = ordered[int(0.9 * (len(ordered) - 1))]
        return (f"{name:10s} median={statistics.median(ordered):.0f}ms "
                f"mean={statistics.mean(ordered):.0f}ms p90={p90:.0f}ms "
                f"median_tokens={statistics.median(self.tok):.0f} "
                f"tok/s={sum(self.tok) / secs:.1f} quality={self.ok}/{self.n} cut={self.cut}")


def run_arms(arms: dict[str, tuple[object, int, float]], rounds: int, model: str = "optimized",
             temperature: float = 0.35, target: str = GATEWAY) -> dict[str, Arm]:
    """Interleave arms over the six tasks and print every sample.

    An arm's system value may be a string or a callable that builds the text
    from the user prompt, so per-language prompts stay correct.
    """
    acc = {name: Arm() for name in arms}
    order = list(arms)
    for rd in range(rounds):
        sequence = order if rd % 2 == 0 else list(reversed(order))
        for label, prompt, keys, is_code in TASKS:
            for name in sequence:
                system, cap, rp = arms[name]
                text_system = system(prompt) if callable(system) else system
                use = 1024 if is_code else cap
                wall, tok, text, finish = call(target, model, text_system, use, prompt, rp, temperature)
                ok = good(text, keys)
                acc[name].add(wall, tok, ok, finish)
                print(f"r{rd} {label:8s} {name:10s} {wall:7.0f}ms tok={tok:3d} ok={ok}", flush=True)
    print()
    for name, arm in acc.items():
        print(arm.line(name))
    return acc


def old_new_arms() -> dict[str, tuple[object, int, float]]:
    return {"old": (OLD, 1024, 1.1), "new": (ui_prompt, CHAT_CAP, 1.0)}


def cmd_ab(args: argparse.Namespace) -> None:
    unload_ollama()
    arms = run_arms(old_new_arms(), args.rounds)
    old = statistics.median(arms["old"].wall)
    new = statistics.median(arms["new"].wall)
    print(f"\nmedian speedup {old / new:.2f}x (target 1.80x) -> "
          f"{'MET' if old / new >= 1.8 else 'NOT MET'}")


def cmd_multi(args: argparse.Namespace) -> None:
    for backend in args.backends:
        unload_ollama()
        print(f"\n=== {backend} ===")
        arms = run_arms({"old": (OLD, 1024, 1.1), "new": (ui_prompt, CHAT_CAP, 1.0)},
                        args.rounds, model=backend)
        old = statistics.median(arms["old"].wall)
        new = statistics.median(arms["new"].wall)
        print(f"{backend:10s} speedup={old / new:.2f}x -> "
              f"{'PASS' if old / new >= 1.9 else 'FAIL'} (90% needs 1.90x)")


def cmd_models(args: argparse.Namespace) -> None:
    for backend in args.backends:
        unload_ollama()
        print(f"\n=== {backend} ===")
        run_arms({"new": (ui_prompt, CHAT_CAP, 1.0)}, args.rounds, model=backend)


def cmd_budget(args: argparse.Namespace) -> None:
    variants = {
        "B30": BUDGET.replace("24 words", "30 words"),
        "B24": BUDGET,
        "B20": BUDGET.replace("24 words", "20 words"),
        "B16": BUDGET.replace("Use at most two short sentences or 24 words.",
                              "Use one short sentence or at most 16 words."),
        "B12": BUDGET.replace("Use at most two short sentences or 24 words.",
                              "Use at most 12 words."),
    }
    arms = {name: (lambda text, budget=variants[name]: ui_prompt(text, budget), CHAT_CAP, 1.0)
            for name in args.arms if name in variants}
    unload_ollama()
    run_arms(arms, args.rounds)


def cmd_cap(args: argparse.Namespace) -> None:
    unload_ollama()
    run_arms({f"cap{cap}": (ui_prompt, cap, 1.0) for cap in (320, 128, 96)}, args.rounds)


def cmd_prompt(args: argparse.Namespace) -> None:
    single = (
        "You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, "
        "numbers or links. Keep code, URLs and names exact. Reply in the user's "
        "language. Give the shortest complete answer: no greeting, no heading or "
        "table unless the task needs one. Markdown only when it helps; fenced code "
        "blocks with a language tag for code."
    )
    tight = (
        "You are NimbleLM. Be accurate and brief. Reply in the user's language. "
        "At most 40 words. No preamble. Code asks: only the code block, no text."
    )
    unload_ollama()
    run_arms({"single": (single, CHAT_CAP, 1.0), "tight": (tight, CHAT_CAP, 1.0)}, args.rounds)


def cmd_temp(args: argparse.Namespace) -> None:
    unload_ollama()
    warm = {f"t{temp}": (ui_prompt, CHAT_CAP, 1.0) for temp in (0.35, 0.2)}
    acc = {name: Arm() for name in warm}
    for rd in range(args.rounds):
        sequence = list(warm) if rd % 2 == 0 else list(reversed(list(warm)))
        for label, prompt, keys, is_code in TASKS:
            for name in sequence:
                temp = float(name[1:])
                wall, tok, text, finish = call(GATEWAY, "optimized", ui_prompt(prompt),
                                               1024 if is_code else CHAT_CAP, prompt, 1.0, temp)
                acc[name].add(wall, tok, good(text, keys), finish)
                print(f"r{rd} {label:8s} {name:10s} {wall:7.0f}ms tok={tok:3d}", flush=True)
    print()
    for name, arm in acc.items():
        print(arm.line(name))


def cmd_server(args: argparse.Namespace) -> None:
    acc = {port: Arm() for port in (args.port_a, args.port_b)}
    for rd in range(args.rounds):
        sequence = (args.port_a, args.port_b) if rd % 2 == 0 else (args.port_b, args.port_a)
        for label, prompt, keys, is_code in TASKS:
            for port in sequence:
                target = f"http://127.0.0.1:{port}/v1/chat/completions"
                wall, tok, text, finish = call(target, "qwen2.5-3b", ui_prompt(prompt),
                                               1024 if is_code else CHAT_CAP, prompt, 1.0)
                acc[port].add(wall, tok, good(text, keys), finish)
                print(f"r{rd} {label:8s} :{port} {wall:7.0f}ms tok={tok:3d}", flush=True)
    print()
    for port, arm in acc.items():
        print(arm.line(f":{port}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Latency and quality benchmarks for NimbleLM.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ab", help="old UI shape vs shipped shape")
    p.add_argument("rounds", nargs="?", type=int, default=8)
    p.set_defaults(func=cmd_ab)

    p = sub.add_parser("multi", help="old vs new for each installed model")
    p.add_argument("rounds", nargs="?", type=int, default=4)
    p.add_argument("backends", nargs="*", default=["optimized", "local", "fast"])
    p.set_defaults(func=cmd_multi)

    p = sub.add_parser("models", help="shipped shape only, one line per model")
    p.add_argument("rounds", nargs="?", type=int, default=2)
    p.add_argument("backends", nargs="*", default=["optimized", "local", "fast"])
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("budget", help="answer budget 30 / 24 / 20 / 16 / 12 words")
    p.add_argument("rounds", nargs="?", type=int, default=4)
    p.add_argument("arms", nargs="*", default=["B30", "B24", "B20"])
    # Tighter budgets stop at the same place: the model floors near 30 tokens.
    p.set_defaults(func=cmd_budget)

    p = sub.add_parser("cap", help="output caps 320 / 128 / 96")
    p.add_argument("rounds", nargs="?", type=int, default=3)
    p.set_defaults(func=cmd_cap)

    p = sub.add_parser("prompt", help="three response-shaping texts")
    p.add_argument("rounds", nargs="?", type=int, default=3)
    p.set_defaults(func=cmd_prompt)

    p = sub.add_parser("temp", help="temperature 0.35 vs 0.2")
    p.add_argument("rounds", nargs="?", type=int, default=4)
    p.set_defaults(func=cmd_temp)

    p = sub.add_parser("server", help="direct llama-server A/B")
    p.add_argument("port_a")
    p.add_argument("port_b")
    p.add_argument("rounds", nargs="?", type=int, default=3)
    p.set_defaults(func=cmd_server)

    args = parser.parse_args()
    try:
        args.func(args)
    finally:
        restore_fast_model()


if __name__ == "__main__":
    main()
