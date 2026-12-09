from __future__ import annotations

import random


def synthetic_document(words: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    vocab = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "and", "then", "some", "more", "words"]
    return " ".join(rng.choice(vocab) for _ in range(words))


def build_messages(prompt_words: int, index: int = 0) -> list[dict[str, str]]:
    if prompt_words < 100:
        content = f"Reply with exactly one word: hello{index}"
    else:
        doc = synthetic_document(prompt_words, seed=index)
        content = f"{doc}\n\nSummarize the text above in one sentence."
    return [{"role": "user", "content": content}]
