"""Command-line interface for NimbleLM."""

from __future__ import annotations

import argparse
import json
import sys

from .hardware import detect, estimate_fit
from .model_registry import list_models, recommend
from .optimize import optimize, to_llama_cpp_flags
from .persian import char_stats, normalize


def cmd_hardware(args) -> int:
    hw = detect()
    print(json.dumps(hw.to_dict(), indent=2, ensure_ascii=False))
    rec = recommend(hw)
    print("\nRecommended:", json.dumps(rec, indent=2, ensure_ascii=False))
    return 0


def cmd_models(args) -> int:
    if args.action == "list":
        for m in list_models():
            print(
                f"{m.id:20s} {m.params_b:6.3f}B ctx={m.context:6d} "
                f"persian={m.persian:8s} {m.license}"
            )
        return 0
    if args.action == "recommend":
        hw = detect()
        print(json.dumps(recommend(hw), indent=2, ensure_ascii=False))
        return 0
    return 1


def cmd_normalize(args) -> int:
    text = sys.stdin.read() if args.text is None else args.text
    out = normalize(text)
    print(out)
    if args.stats:
        print(json.dumps(char_stats(out), ensure_ascii=False), file=sys.stderr)
    return 0


def cmd_fit(args) -> int:
    hw = detect()
    est = estimate_fit(hw, args.params, args.bits, args.ctx)
    print(json.dumps(est, indent=2))
    return 0


def cmd_optimize(args) -> int:
    hw = detect()
    cfg = optimize(args.model, hw)
    print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
    print("\nllama.cpp flags:")
    print(" ".join(to_llama_cpp_flags(cfg)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nimblelm", description="NimbleLM CLI")
    sub = p.add_subparsers(dest="command", required=True)

    h = sub.add_parser("hardware", help="Detect hardware and recommend a model")
    h.set_defaults(func=cmd_hardware)

    m = sub.add_parser("models", help="List/recommend models")
    m.add_argument("action", choices=["list", "recommend"])
    m.set_defaults(func=cmd_models)

    n = sub.add_parser("normalize", help="Normalize Persian/Arabic text")
    n.add_argument("text", nargs="?")
    n.add_argument("--stats", action="store_true")
    n.set_defaults(func=cmd_normalize)

    f = sub.add_parser("fit", help="Estimate memory fit for a model size")
    f.add_argument("--params", type=float, required=True, help="Params in billions")
    f.add_argument("--bits", type=int, default=4)
    f.add_argument("--ctx", type=int, default=2048)
    f.set_defaults(func=cmd_fit)

    o = sub.add_parser("optimize", help="Run optimization flow for a model")
    o.add_argument("model")
    o.set_defaults(func=cmd_optimize)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
