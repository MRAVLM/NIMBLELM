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

Rust core (`rust/nimblelm-core`, PyO3 extension `nimblelm_core`):
- Numeric primitives: `softmax`, `dot`, `norm`, `scale`, `argmax`.
- Text hot paths: `persian_normalize`, `persian_has_persian`, `persian_char_stats`
  (used by `nimblelm/persian.py`) and `clean_generated_text`, `has_rtl`,
  `detect_scripts` (used by the gateway and the prompt optimizer).
- Gateway SSE hot path: `relay_process` splits upstream SSE lines, parses and
  rewrites each JSON chunk (model name, reasoning field, optional cleaning),
  drops unrequested usage chunks and builds the outgoing `data: ...` frames in
  one native call per upstream read (`llm_gateway/app.py::_relay`). This covers
  every OpenAI-style backend (llama.cpp, Vulkan, MLX, OpenAI-compatible and
  Ollama `/v1`).
- Native Ollama `/api/chat` hot path: `ollama_relay_process` translates NDJSON
  lines (content, thinking, tool calls, usage) into the same OpenAI-style SSE
  frames in Rust. Every engine's stream now uses the Rust relay when the
  extension is built; the Python adapters stay as the fallback.
- Python keeps every reference implementation as the fallback, so the code
  runs without the extension (plain checkout, CI).
- Build with `scripts/build_rust.sh` (maturin) or, for a local cargo build,
  copy the resulting `nimblelm_core` DLL/SO next to Python as `nimblelm_core.pyd`
  or `nimblelm_core.so`. The extension is not built by default in this checkout.

Measured on this machine (2026-12-19, Python 3.14, extension built from the
Rust core, same process A/B against the Python reference):

- `clean_generated_text`, 160 mixed-script chars: Python 3.51 µs, Rust 1.11 µs (3.15×).
- SSE relay, 64 tokens (parse, normalize, re-encode): Python 325.34 µs, Rust 91.09 µs (3.57×).
- Reproduce with `python scripts/bench_rust_core.py`.
- Parity tests in `services/gateway/tests/test_rust_core.py` compare the Rust
  output with the Python reference across every chunk split point (skipped when
  the extension is not built).

Speculative decoding:
- Draft selection lives in `configs/speculative.yaml`.
- Enable only after a local benchmark shows a real gain.
