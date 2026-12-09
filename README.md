# NimbleLM

Small-model ecosystem for low-resource hardware (Persian + English).

Built on a foundation of local-llm-platform patterns. No from-scratch foundation
training; evaluates open weights (Qwen3, SmolLM2) and documents selection.

## Goals

- Minimize memory footprint
- Maximize tokens/second
- Minimize time-to-first-token (TTFT)
- Acceptable quality for target use cases
- Fully offline operation
- Simple deployment
- Reproducible benchmarks

## Features

- Hardware detection (CPU/GPU, VRAM, RAM)
- Model selection with VRAM-fit scoring
- Optimization config generation for llama.cpp
- Persian text normalization and RTL support
- OpenAI-compatible inference server proxy
- Benchmarking with llm-bench
- Evaluation with llm-evals

## Quick start

```bash
# Detect hardware
nimblelm hardware

# List models
nimblelm models list

# Normalize Persian text
nimblelm normalize "سلام دنیا"

# Generate optimization config
nimblelm optimize qwen3-1.7b
```

## Structure

```
nimblelm/          # Core package
packages/
  llm-bench/       # Benchmarking tool
  evals/           # Evaluation framework
services/
  gateway/         # OpenAI-compatible gateway
configs/           # Configuration files
docs/              # Documentation
scripts/           # Utility scripts
```

## License

Apache 2.0
