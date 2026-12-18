"""Synthetic prompts with a unique first line, so no two requests share a prefix."""

from __future__ import annotations

import random
import uuid


def synthetic_document(words: int, seed: int = 0) -> str:
    """Return a deterministic word sequence for a given seed."""
    rng = random.Random(seed)
    vocab = [
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        "and",
        "then",
        "some",
        "more",
        "words",
    ]
    return " ".join(rng.choice(vocab) for _ in range(words))


def build_messages(
    prompt_words: int, index: int = 0, prompts: list[str] | None = None
) -> list[dict[str, str]]:
    """Build one user message. The first line is unique per call; the rest is stable.

    When ``prompts`` is given, its texts are used in turn instead of the
    synthetic document, so a benchmark can use realistic questions.
    """
    if prompts:
        return [{"role": "user", "content": prompts[index % len(prompts)]}]
    marker = f"Request {uuid.uuid4().hex[:8]}"
    if prompt_words < 100:
        content = f"{marker}\nReply with exactly one word: hello{index}"
    else:
        document = synthetic_document(prompt_words, seed=index)
        content = f"{marker}\n{document}\n\nSummarize the text above in one sentence."
    return [{"role": "user", "content": content}]
