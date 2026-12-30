"""Measure optimization helpers and write a report."""

from __future__ import annotations

import json
import time
from pathlib import Path

from nimblelm.hardware import detect
from nimblelm.optimize import optimize


def main():
    hw = detect()

    results = {
        "hardware": hw.to_dict(),
        "optimize_config": optimize("qwen3-1.7b", hw).to_dict(),
    }

    out = Path("docs/optimization-measurements.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
