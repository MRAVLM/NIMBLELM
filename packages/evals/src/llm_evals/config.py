"""Eval config."""

from dataclasses import dataclass


@dataclass
class EvalConfig:
    base_url: str = "http://127.0.0.1:8080"
    model: str = "default"
    seed: int = 42
