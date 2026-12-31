# Blood port

Blood 0.0.22 port lives in `blood/` and follows the layout of
[Heman10x-NGU/silero.blood](https://github.com/Heman10x-NGU/silero.blood):
a pure-Blood package with `caps: []`, no C, no FFI and no Python.

## Current scope

`blood/nimblelm` currently ports:

- `text.blood` from `rust/nimblelm-core/src/text.rs`:
  `normalize_persian` (no NFC; precomposed Persian matches the Rust core),
  `has_persian`, `char_stats`, `has_rtl`, `clean_generated_text`,
  `detect_scripts`.
- `optimize.blood` from `nimblelm/optimize.py` and
  `nimblelm/hardware.py::estimate_fit`:
  `params_from_id`, `estimate_fit`, `optimize`, `to_llama_cpp_flags`, `to_ollama_options`.

Tests: 10 Blood tests pass (`text` + `optimize`).

## Run

```console
$ export PATH="/path/to/blood-0.0.22:$PATH"
$ cd blood
$ blood check
$ blood lint
$ blood test --engine vm      # native engine needs Clang 16+
```

`blood test --engine vm` was used here because Clang is not installed in this container.

## Not yet ported

The rest of the inference stack is still Python/Rust:

- GGUF header parsing and `plan_inference`
- hardware detection (OS, subprocess, GPU probes)
- model registry, quality gate, benchmarks
- gateway SSE relay (`relay.rs`) and Python gateway services

Each port needs a parity check against the existing reference before it replaces
the Rust/Python path.
