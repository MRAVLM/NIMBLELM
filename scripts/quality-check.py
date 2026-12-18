import json
import sys
import urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8091
QS = [("Dune", "Who wrote the novel Dune? Answer in one short sentence.", ["herbert"]),
      ("2+3*4", "What is 2 + 3 * 4? Answer with only the number.", ["14"]),
      ("Paris", "What is the capital of France? Answer with only the city name.", ["paris"]),
      ("code", "Write a Python function `add(a, b)` that returns a + b. Code only.", ["def add"]),
      ("fa", "در یک جمله کوتاه فارسی بگو باران چیست.", ["باران"])]
def ask(p):
    b = json.dumps({"model": "qwen2.5-3b", "messages": [{"role": "user", "content": p}],
                    "stream": False, "temperature": 0.2, "max_tokens": 200}).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=b,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as x:
        d = json.loads(x.read())
    return d["choices"][0]["message"]["content"].strip()
ok = 0
for n, p, ks in QS:
    t = ask(p)
    passed = all(k in t.lower() for k in ks)
    ok += passed
    print(f"[{n}] {'PASS' if passed else 'CHECK'} {t.replace(chr(10), ' ')[:150]}")
print("quality score", ok, "/", len(QS))
sys.exit(0 if ok == len(QS) else 1)
