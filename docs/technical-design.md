# NimbleLM — Technical Design Document (Phase 1)

## 1. Vision
NimbleLM is a compact, capable, multilingual (Persian + English) text-generation
ecosystem engineered for low-resource hardware: 4–8 GB RAM, CPU-only or small GPUs.
Goal: best practical quality-to-resource ratio, offline-capable, reproducible.

## 2. Non-goals (this phase)
- No from-scratch pretraining.
- No claim of custom-trained weights.
- No custom GPU kernels before profiling.

## 3. Architecture (modular)
```
nimblelm/
  core/: tokenizer, inference, generation, sampling, memory_manager
  optimization/: quantization, attention, kv_cache, batching, speculative_decoding, kernels
  runtime/: backends (llama.cpp, torch), cpu, cuda, hardware_detection
  training/: datasets, preprocessing, lora, qlora, evaluation
  benchmarks/: latency, throughput, memory, quality
  api/, cli/, ui/, tests/, docs/, scripts/
```
Python for research/orchestration/eval; C++ (via llama.cpp) for hot inference path;
Rust only if profiling justifies.

## 4. Backend strategy
Primary backend: llama.cpp (GGUF) for CPU + GPU (CUDA/Metal/Vulkan).
Secondary: PyTorch for development/eval. ONNX only if architecture support practical.
All backends expose a unified interface: load, tokenize, generate(stream), sample, monitor.

## 5. Model strategy
Evaluate open-weight candidates (Qwen3 small, SmolLM2, others) on: params, arch,
Persian/English, context, license, quant support, CPU/GPU perf. Select by measured
results. NimbleLM ships engineering identity (config, packaging, variants, eval),
not fabricated weights.

## 6. Variants
- Micro: 0.1–0.5B, CPU-first, very low memory.
- Small: 0.5–1.5B, Persian+English, CPU/GPU.
- Base: 1–3B, better reasoning, longer context.

## 7. Optimization pipeline
Quantization (FP32/FP16/BF16/INT8/INT4/GGUF), memory (KV cache, paged, mmap,
offload), attention (FlashAttn where supported), inference (batching, speculative,
prefix cache), kernels (profile first).

## 8. Hardware adaptation
Auto-detect CPU/RAM/VRAM/GPU/disk/backends; estimate memory before loading;
recommend variant + quant + ctx; refuse unsafe loads with explanation.

## 9. Persian/English
Normalization (Arabic->Persian chars, ZWNJ, punctuation, digits), RTL handling,
mixed text, dedicated eval set with licensed/original data, no fabricated scores.

## 10. Benchmarking
TTFT, TPOT, latency p50/p95/p99, tok/s, req/s, goodput; peak RAM/VRAM; loading time;
CPU/GPU util. Reproducible with hardware/software/config/seeds.

## 11. Risks
See docs/risks.md. Key: model licensing, Persian quality of small bases, memory
estimation accuracy, over-engineering, platform differences.
