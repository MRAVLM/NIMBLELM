"""Command-line interface for NimbleLM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .hardware import detect, estimate_fit
from .inference import ModelProfile, installed_models, plan_inference
from .model_registry import list_models, recommend
from .optimize import optimize, to_llama_cpp_flags, to_ollama_options
from .persian import char_stats, normalize
from .quality_gate import compare_reports


def cmd_hardware(args) -> int:
    hw = detect()
    print(json.dumps(hw.to_dict(), indent=2, ensure_ascii=False))
    rec = recommend(hw)
    print("\nRecommended:", json.dumps(rec, indent=2, ensure_ascii=False))
    return 0


def cmd_models(args) -> int:
    if args.action == "local":
        models = [model.to_dict() for model in installed_models(args.ollama_url)]
        print(json.dumps(models, indent=2, ensure_ascii=False))
        return 0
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
    print("\nOllama options:")
    print(json.dumps(to_ollama_options(cfg), indent=2))
    return 0


def cmd_plan(args) -> int:
    try:
        if args.gguf:
            model = ModelProfile.from_gguf(args.gguf)
        else:
            models = installed_models(args.ollama_url)
            matches = [m for m in models if m.model_id == args.model] if args.model else models
            if len(matches) != 1:
                raise ValueError("Choose --model from 'models local', or specify --gguf. No model will be downloaded.")
            model = matches[0]
        if args.memory_gib is None:
            if args.target != "desktop":
                raise ValueError("Mobile plans need --memory-gib: the phone's app budget, not desktop RAM.")
            hw = detect()
            budget = (hw.vram_available_gb or hw.ram_available_gb) * 0.85
        else:
            budget = args.memory_gib
        context = args.context
        kv_type = args.kv_type
        slots = args.slots
        if getattr(args, "compact", False):
            context = min(context, 2048)
            kv_type = "q8_0"
            slots = 1
        if getattr(args, "minimal", False):
            context = min(context, 1024)
            kv_type = "q8_0"
            slots = 1
        plan = plan_inference(
            model, memory_gib=budget, context=context, slots=slots, target=args.target,
            kv_type=kv_type, threads=args.threads, vision=args.vision,
            draft_model=getattr(args, "draft_model", None), draft_tokens=getattr(args, "draft_tokens", 0),
        )
    except (OSError, ValueError) as exc:
        print(f"Inference plan failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 2 if plan["status"] == "blocked" else 0


def cmd_verify(args) -> int:
    try:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
        result = compare_reports(reference, candidate)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Invalid inference report: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "smoke_gate_passed" else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nimblelm", description="NimbleLM CLI")
    sub = p.add_subparsers(dest="command", required=True)

    h = sub.add_parser("hardware", help="Detect hardware and recommend a model")
    h.set_defaults(func=cmd_hardware)

    m = sub.add_parser("models", help="List/recommend models")
    m.add_argument("action", choices=["list", "recommend", "local"])
    m.add_argument("--ollama-url", default="http://127.0.0.1:11434")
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

    plan = sub.add_parser("plan", help="Plan existing weights from real metadata; never downloads or compresses")
    source = plan.add_mutually_exclusive_group()
    source.add_argument("--model", help="Installed Ollama model id (defaults to the sole installed model)")
    source.add_argument("--gguf", type=Path, help="Existing local GGUF file")
    plan.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    plan.add_argument("--target", choices=["desktop", "android", "ios"], default="desktop")
    plan.add_argument("--memory-gib", type=float, help="Usable application budget, NOT total phone RAM")
    plan.add_argument("--context", type=int, default=8192, help="Required tokens PER SLOT; not shortened automatically")
    plan.add_argument("--slots", type=int, default=1)
    plan.add_argument("--threads", type=int, default=4)
    plan.add_argument("--kv-type", choices=["f16", "q8_0"], default="f16")
    plan.add_argument("--vision", action="store_true")
    plan.add_argument("--compact", action="store_true", help="Use a smaller context, q8_0 KV and one slot to reduce resource use")
    plan.add_argument("--minimal", action="store_true", help="Use the smallest context, q8_0 KV and one slot")
    plan.add_argument("--draft-model", help="Optional smaller draft model for speculative decoding")
    plan.add_argument("--draft-tokens", type=int, default=4, help="Guessed tokens per speculative step")
    plan.set_defaults(func=cmd_plan)

    verify = sub.add_parser("verify-inference", help="Reject invalid/unmatched benchmarks or quality regressions")
    verify.add_argument("reference", type=Path)
    verify.add_argument("candidate", type=Path)
    verify.set_defaults(func=cmd_verify)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
