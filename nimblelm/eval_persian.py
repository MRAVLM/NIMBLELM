"""Persian evaluation helpers for NimbleLM.

Provides a small, originally-authored evaluation set and simple scorers.
No fabricated benchmark numbers are reported; scores come from running this.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .persian import normalize


@dataclass
class EvalItem:
    id: str
    task: str  # qa | translation | normalization | instruction
    prompt: str
    reference: str
    lang: str = "fa"


# Original, small eval set (expand with licensed data).
PERSIAN_EVAL: list[EvalItem] = [
    EvalItem("fa-qa-1", "qa", "پایتخت ایران کدام شهر است؟", "تهران"),
    EvalItem("fa-qa-2", "qa", "زبان رسمی ایران چیست؟", "فارسی"),
    EvalItem("fa-norm-1", "normalization", "متن: «كتاب» را نرمال کن.", "کتاب"),
    EvalItem("fa-inst-1", "instruction", "جمله «سلام دنیا» را به انگلیسی ترجمه کن.", "Hello world"),
]


def exact_match(pred: str, ref: str) -> bool:
    return normalize(pred).lower() == normalize(ref).lower()


def contains(pred: str, ref: str) -> bool:
    return normalize(ref).lower() in normalize(pred).lower()


def run_eval(predict_fn: Callable[[str], str], items: list[EvalItem] | None = None) -> dict:
    items = items or PERSIAN_EVAL
    results = []
    correct = 0
    for it in items:
        pred = predict_fn(it.prompt)
        ok = exact_match(pred, it.reference) or contains(pred, it.reference)
        if ok:
            correct += 1
        results.append(
            {"id": it.id, "prompt": it.prompt, "pred": pred, "ref": it.reference, "ok": ok}
        )
    return {
        "n": len(items),
        "correct": correct,
        "accuracy": (correct / len(items)) if items else 0.0,
        "results": results,
    }
