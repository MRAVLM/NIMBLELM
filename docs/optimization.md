# Optimization

Measured results on this machine (RTX 4060 8 GB, Qwen2.5 3B, `persian` backend):

- Long prompt, 3 runs, `num_batch=256`: TTFT p50 0.1085 s, mean total 0.2339 s.
- Long prompt, 3 runs, `num_batch=512`: TTFT p50 0.0793 s, mean total 0.1699 s.
- Short prompt, 3 runs, `num_batch=256`: TTFT p50 0.0745 s, decode 85.39 tokens/s.
- Cache: miss 0.1008 s, hit 0.0111 s (ratio 9.08) on the short-prompt run.

The raw benchmark JSON files are generated locally and are not tracked in git:
- `docs/optimization-results.json` (default output of `scripts/bench_gateway.py`)
- `docs/optimization-batch-256.json`
- `docs/optimization-batch-512.json`

Regenerate them with the benchmark scripts; these paths are in `.gitignore`.

The fit estimator now accepts real architecture fields: layers, KV heads, and head dim.
KV bytes = 2 * layers * kv_heads * head_dim * ctx * bytes_per_value.

Rust core:
- Source exists in `rust/nimblelm-core`.
- The extension is not built on this machine. Do not run long builds by default.
- Python falls back to NumPy, then pure Python.

Speculative decoding:
- Draft selection lives in `configs/speculative.yaml`.
- Enable only after a local benchmark shows a real gain.
