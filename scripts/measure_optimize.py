"""Measure optimization helpers and write a report."""

from __future__ import annotations

import json
import time
from pathlib import Path

from nimblelm.hardware import detect
from nimblelm.optim import argmax, dot, has_numpy, has_rust, norm, scale, softmax
from nimblelm.optimize import optimize


def time_fn(fn, *args, iters=2000):
    # warmup
    for _ in range(50):
        fn(*args)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    return (time.perf_counter() - t0) / iters * 1e6  # microseconds per call


def main():
    hw = detect()
    vec = [float(i) * 0.01 for i in range(1024)]
    vec2 = [float(i) * 0.02 for i in range(1024)]

    import random

    random.seed(0)
    vals = [random.random() for _ in range(1024)]

    results = {
        "rust_available": has_rust(),
        "numpy_available": has_numpy(),
        "hardware": hw.to_dict(),
        "primitives_us_per_call_n1024": {
            "softmax": round(time_fn(softmax, vals), 2),
            "dot": round(time_fn(dot, vec, vec2), 2),
            "norm": round(time_fn(norm, vec), 2),
            "scale": round(time_fn(scale, vec, 0.5), 2),
            "argmax": round(time_fn(argmax, vals), 2),
        },
        "optimize_config": optimize("qwen3-1.7b", hw).to_dict(),
    }

    # correctness checks
    s = softmax(vals)
    results["softmax_sum"] = round(sum(s), 6)
    results["dot_value"] = round(dot(vec, vec2), 6)
    results["argmax_value"] = argmax(vals)

    out = Path("docs/optimization-measurements.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
