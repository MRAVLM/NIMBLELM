#!/usr/bin/env bash
# Final +80% check: same 6 tasks, 8 rounds = 48 runs per arm, interleaved.
# Arms go through the gateway exactly like the UI (stream, temp 0.4):
#   old: the long UI system prompt built by ui/dist/index.html today
#   new: the compact prompt (same words as bench-final NEW)
# Quality = keyword keys + no foreign script. Seed 42.
set -e
python - <<'PY'
import json, re, statistics, time, urllib.request

def ui_sys(usertext):
    rtl = bool(re.search(r"[\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]", usertext))
    lang = ("The user wrote in a right-to-left language (Persian or Arabic). Reply in the same language only. "
            "For Persian, use natural Persian. Do not switch to English." if rtl else
            "Reply in the same language as the user's last message. Do not switch languages.")
    parts = [
        "You are NimbleLM, a helpful assistant. " + lang,
        "Be accurate. If a fact is missing or uncertain, say so. Never invent facts, names, numbers, links or sources. "
        "Keep code, URLs and names exactly as written. Answer clearly and directly. Always use Markdown: short paragraphs, "
        "**bold** key terms, and lists when useful.",
        "Give the shortest complete answer: no greeting, no heading or table unless the task needs one. Markdown only when it helps; "
        "fenced code blocks with a language tag for code.",
        "Use AI memory only when it directly helps answer the current question. Do not mention memory or old chats otherwise.",
    ]
    if rtl:
        parts.append("Persian style: write natural, correct, simple Persian in short sentences with common words. Correct punctuation. "
                     "If a word is not certain, write the English word instead of inventing one. Never mix characters from other scripts "
                     "(no Chinese, Cyrillic, or stray Arabic) inside a Persian sentence. Keep code, identifiers, names and English technical terms "
                     "exactly as written. Start with the answer, not with a greeting.")
    return "\n\n".join(parts)

SHORT = ("You are NimbleLM. Be accurate; if unsure say so; never invent facts, names, "
         "numbers or links. Keep code, URLs and names exact. Reply in the user's "
         "language. Give the shortest complete answer: no greeting, no heading or "
         "table unless the task needs one. Markdown only when it helps; fenced code "
         "blocks with a language tag for code.")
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


def call(system, cap, prompt):
    body = {"model": "tuned",
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
            "temperature": 0.4, "top_p": 0.85, "top_k": 20,
            "max_tokens": cap, "seed": 42, "stream": True}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode("utf-8", "replace")
    wall = (time.perf_counter() - t0) * 1000
    text, ntok = "", 0
    for line in raw.splitlines():
        if line.startswith("data: ") and "[DONE]" not in line:
            try:
                delta = json.loads(line[6:])["choices"][0]["delta"]
            except Exception:
                continue
            text += delta.get("content") or ""
            ntok += 1
    return wall, ntok, text


acc = {"old": {"wall": [], "ok": 0, "n": 0}, "new": {"wall": [], "ok": 0, "n": 0}}
for rd in range(8):
    order = [("old", ui_sys), ("new", lambda p: SHORT)] if rd % 2 == 0 else [("new", lambda p: SHORT), ("old", ui_sys)]
    for label, prompt, keys, code in TASKS:
        for arm, fn in order:
            dt, ntok, txt = call(fn(prompt), 1024 if code else 320, prompt)
            ok = all(k in txt for k in keys) and not FOREIGN.search(txt)
            a = acc[arm]
            a["wall"].append(dt)
            a["ok"] += ok
            a["n"] += 1
            print(f"r{rd} {label:8s} {arm:3s} {dt:6.0f}ms ok={ok}", flush=True)

print("\n--- RESULT (48 runs per arm) ---")
for arm, a in acc.items():
    print(f"{arm:3s} median={statistics.median(a['wall']):.0f}ms "
          f"mean={statistics.mean(a['wall']):.0f}ms quality={a['ok']}/{a['n']}")
om = statistics.median(acc["old"]["wall"])
nm = statistics.median(acc["new"]["wall"])
print(f"median speedup {om / nm:.2f}x ({(om - nm) / om * 100:.1f}% faster)")
print(f"target: old/1.8 = {om / 1.8:.0f}ms; new median {nm:.0f}ms -> "
      f"{'MET' if nm <= om / 1.8 else 'NOT MET'}")
PY
