# NimbleLM — Model Comparison Report (Phase 1, draft)

Status: research in progress. Numbers must be measured; none are fabricated here.

## Candidate families

| Family | Sizes | License | Multilingual | Quantization | Notes |
|---|---|---|---|---|---|
| Qwen3 | 0.6B, 1.7B, 4B, 8B, 14B, 32B | Apache-2.0 | Strong EN/ZH; Persian weak-to-moderate | GGUF Q2..Q8, KV quant | Strong reasoning; good GGUF ecosystem |
| SmolLM2 | 135M, 360M, 1.7B | Apache-2.0 | EN-focused; Persian none | GGUF, bitsandbytes | Excellent tiny English; Persian needs FT |
| (others) | TBD | TBD | TBD | TBD | Evaluate Gemma, Phi, Llama small as needed |

## Evaluation criteria
1. Actual parameter count & architecture (GQA, RoPE, etc.)
2. Persian: comprehension, generation, grammar, QA, summarization, translation, mixed RTL/LTR.
3. English: general quality, instruction following.
4. Context length & memory at target quant.
5. License compatibility for redistribution of derived artifacts.
6. CPU inference tok/s on i5-12400; GPU memory on RTX 4060 8GB.
7. Tokenizer resources & training data availability for LoRA/QLoRA.

## Decision process
- Run perplexity + task evals on a fixed, licensed eval set.
- Measure memory fit with `nimblelm hardware` / `estimate_fit`.
- Prefer Apache-2.0 / permissive licenses.
- Final selection documented in an ADR (docs/adr/).

## Current recommendation (provisional)
- Micro: SmolLM2-360M (EN) + Persian FT later, or Qwen3-0.6B if Persian baseline needed.
- Small: Qwen3-1.7B (best quality/size; Persian via instruction tuning).
- Base: Qwen3-4B (needs 8GB VRAM at Q4; CPU fallback at Q4 with reduced ctx).

This is provisional and must be validated by measurements.
