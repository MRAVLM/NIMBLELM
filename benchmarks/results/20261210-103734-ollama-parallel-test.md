**Hardware:** Intel64 Family 6 Model 151 Stepping 5, GenuineIntel · 15.7 GB RAM · NVIDIA GeForce RTX 4060 · Windows

Created: 2026-12-10T10:36:53.662262+00:00
Tool version: 0.0.0

## Engines

- **ollama-parallel**: Ollama with 2 slots (`qwen2.5:3b`)

## Results

| Engine | Scenario | Conc | TTFT p50 (ms) | TPOT p50 (ms) | Decode TPS p50 | VRAM MiB | GPU W | Errors |
|---|---|---|---|---|---|---|---|---|
| Ollama with 2 slots | chat | 1 | 43 | 11 | 93.9 | 6,938 | - | 0/6 |
| Ollama with 2 slots | decode | 1 | 53 | 11 | 93.9 | 6,937 | - | 0/6 |
| Ollama with 2 slots | chat2 | 2 | 69 | 12 | 85.2 | 6,932 | - | 0/6 |
| Ollama with 2 slots | prefill | 1 | 126 | 11 | 94.4 | 6,932 | - | 0/4 |
