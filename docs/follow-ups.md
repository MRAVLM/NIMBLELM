# NimbleLM — Follow-ups & Brainstorm

## Performance
- Port Persian normalization to Rust for end-to-end speedup (currently Python).
- [x] Use PyO3 instead of ctypes to remove call overhead (measure 10-100x).
- [x] Add SIMD (AVX2/NEON) intrinsics to Rust kernels (runtime dispatch, scalar fallback).
- Batch tokenization with Rayon (Rust) for multi-request.
- Implement paged KV cache in Rust with block tables.
- Add prefix cache (radix tree) for repeated system prompts.
- Continuous batching scheduler in Rust/Python.
- Speculative decoding with a small draft model; measure acceptance.
- Kernel fusion for RMSNorm + residual in Rust.

## Quality
- LoRA/QLoRA fine-tuning on Persian instruction data.
- Persian eval suite expansion (licensed data, translation, summarization).
- Quantization-aware training for INT4 if PTQ degrades.

## Product
- Model manager (download/verify GGUF, checksums).
- Lightweight web UI (chat + metrics) without Electron.
- Hardware auto-config on first run.
- Offline bundle installer.

## Measurement
- Run llm-bench against a real llama.cpp backend on RTX 4060.
- Publish raw results with hardware metadata.
- Regression gate in CI for quality.

## Known gaps
- `packages/evals/tests` targets an API that the package does not implement yet (the modules are stubs), so it cannot collect. It is out of the default `testpaths`; run it by hand with `pytest packages/evals` after the API exists.
