"""Print full answers from every backend so a human can read the real output.

Benchmarks count keywords; this shows the text itself. It uses the shipped UI
system prompt, so what you read is what a user gets.

Usage: python scripts/show-answers.py [backend ...]
"""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"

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

PROMPTS = [
    "What does RAM do in a computer?",
    "تفاوت SSD و HDD را توضیح بده.",
    "Write a Python function that returns the nth Fibonacci number. Only code.",
    "سیستم عامل چیست؟",
    "Why is the sky blue?",
]


def ui_prompt(text: str) -> str:
    if any("\u0600" <= ch <= "\u06ff" for ch in text):
        head = ("You are NimbleLM. The user wrote in a right-to-left language (Persian "
                "or Arabic). Reply in the same language only. For Persian, use natural "
                "Persian. Do not switch to English.")
        return "\n\n".join([head, ACCURATE, BUDGET, PERSIAN_STYLE])
    head = ("You are NimbleLM. Reply in the same language as the user's last message. "
            "Do not switch languages.")
    return "\n\n".join([head, ACCURATE, BUDGET])


def ask(backend: str, prompt: str) -> None:
    body = json.dumps({
        "model": backend,
        "messages": [{"role": "system", "content": ui_prompt(prompt)},
                     {"role": "user", "content": prompt}],
        "temperature": 0.35, "top_p": 0.85, "top_k": 20,
        "max_tokens": 1024 if "function" in prompt else 320,
        "seed": 42, "repeat_penalty": 1.0}).encode()
    request = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    data = json.loads(urllib.request.urlopen(request, timeout=300).read())
    elapsed = (time.perf_counter() - started) * 1000
    choice = data["choices"][0]
    print(f"  [{elapsed:.0f}ms · {data['usage']['completion_tokens']} tok · "
          f"finish={choice['finish_reason']}]")
    print("  " + choice["message"]["content"].strip().replace("\n", "\n  "))


if __name__ == "__main__":
    backends = sys.argv[1:] or ["optimized", "local", "fast"]
    for backend in backends:
        print(f"\n########## {backend} ##########")
        for prompt in PROMPTS:
            print(f"\n> {prompt}")
            ask(backend, prompt)
