# NimbleLM — Optimization Flow

A measured, article-derived optimization pipeline (see `nimblelm/optimize.py`).

## Steps (in order)
1. **Weights first**: post-training quantization (Q4_K_M default; Q2_K if tight).
2. **Paged KV cache**: enable early to prevent OOM and improve batching.
3. **Profile peak memory**: RSS + VRAM (`torch.cuda.max_memory_allocated`).
4. **Thread tuning**: physical cores (avoid hyperthreads) for memory-bound decode.
5. **Physical batch (-ub)**: default 512; halving costs prompt throughput.
6. **KV quantization**: q8_0/fp8 only when context exceeds capacity (accuracy risk).
7. **Chunked prefill + prefix cache**: for long/repeated prompts.
8. **Speculative decoding**: only if measured acceptance >= 0.7; avoid on recurrent models.
9. **KV compression + eviction** (window + sink tokens) for long context.

## References
- vLLM Arm CPU blog (2026): paged attention, W4A8, 6.2x throughput.
- Intel llama.cpp study (2026): thread/batch tuning, Q4_K_M fastest for 3B/4B.
- AWS batch inference guide: maximize KV cache memory, chunked prefill.
- Springer on-device LLM survey (2026): quantize weights first, KV only if needed.
- Telnyx inference optimization: bottleneck-driven selection.
- GKE best practices: FP8 KV cache, prefix caching.
