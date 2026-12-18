**Hardware:** Intel64 Family 6 Model 151 Stepping 5, GenuineIntel · 15.7 GB RAM · NVIDIA GeForce RTX 4060 · Windows

Created: 2026-12-10T11:33:55.947265+00:00
Tool version: 0.0.0

## Engines

- **llama-tuned8091**: Tuned direct CUDA 8091 - locked clocks, fa, ctx2048 (`qwen2.5-3b`)

## Results

| Engine | Scenario | Conc | TTFT p50 (ms) | TPOT p50 (ms) | Decode TPS p50 | VRAM MiB | GPU W | Errors |
|---|---|---|---|---|---|---|---|---|
| Tuned direct CUDA 8091 - locked clocks, fa, ctx2048 | chat | 1 | 26 | 11 | 88.6 | 5,245 | - | 0/6 |
| Tuned direct CUDA 8091 - locked clocks, fa, ctx2048 | decode | 1 | 35 | 11 | 87.6 | 5,224 | - | 0/6 |
| Tuned direct CUDA 8091 - locked clocks, fa, ctx2048 | chat2 | 2 | 1628 | 11 | 88.5 | 5,224 | - | 0/6 |
| Tuned direct CUDA 8091 - locked clocks, fa, ctx2048 | prefill | 1 | 108 | 11 | 87.8 | 5,224 | - | 0/4 |
