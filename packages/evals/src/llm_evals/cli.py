"""CLI for llm-evals."""

import argparse


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="llm-evals")
    p.add_argument("--version", action="store_true")
    args = p.parse_args(argv)
    if args.version:
        print("0.1.0")
    return 0
