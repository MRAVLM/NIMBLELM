# NimbleLM — Technical Risks & Limitations

1. **Persian quality of small bases**: Small English-focused models may have weak Persian. Mitigation: evaluate Qwen3 Persian; plan LoRA/QLoRA on Persian data; document limitations honestly.
2. **Memory estimation inaccuracy**: Heuristic KV cache estimates may be off. Mitigation: measure real peak RSS/VRAM; add safety margin; refuse unsafe loads.
3. **Licensing**: Must respect base model + dataset licenses; do not redistribute restricted weights. Mitigation: license audit doc; prefer Apache-2.0.
4. **Over-engineering**: Master prompt is huge. Mitigation: incremental phases; functional MVP first; measure before optimizing.
5. **Platform differences**: Windows/Linux/macOS. Mitigation: test CPU-only path on Linux; keep backends swappable; avoid OS-specific assumptions in core.
6. **No GPU in dev env**: This dev container has no NVIDIA driver. GPU paths tested by user on RTX 4060; code must degrade gracefully.
7. **Dependency weight**: Avoid heavy deps; prefer stdlib + torch only where needed; llama.cpp as external binary.
8. **Benchmark honesty**: Never invent numbers; commit raw results with hardware metadata.
