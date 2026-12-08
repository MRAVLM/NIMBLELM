# NimbleLM — First Measurable MVP

## MVP goal
A working offline text-generation system on CPU that:
1. Detects hardware and recommends a model + quant + ctx.
2. Loads a small GGUF model via llama.cpp.
3. Generates text with streaming, temperature/top-p/top-k, stop sequences.
4. Reports TTFT, tok/s, peak RAM.
5. Normalizes Persian text and runs a tiny Persian eval.
6. Exposes OpenAI-compatible /v1/chat/completions.

## Acceptance criteria
- `nimblelm hardware` prints profile + recommendation.
- `nimblelm models list` works.
- A GGUF model can be run via llama.cpp and benchmarked with llm-bench.
- Persian normalization tests pass.
- At least one integration test against a real llama.cpp server in CI.

## Out of scope for MVP
Speculative decoding, continuous batching, custom kernels, training, UI polish, GPU-specific tuning (CPU-first).
