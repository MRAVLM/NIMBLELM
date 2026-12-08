# GPU Validation Status

## Environment
- This dev container has no NVIDIA GPU (nvidia-smi cannot talk to a driver).
- `/dev/nvidiactl` exists but no kernel module/driver is loaded.

## What is validated
- GPU code paths (`_gpu`, `_backends`, `estimate_fit`, model selection, optimize) are exercised
  via mocked torch.cuda in `tests/test_gpu_real_path.py` and `tests/test_gpu_validate.py`.
- The mocked profile represents an RTX 4060 8GB (7.5 GB usable) and verifies VRAM-fit selection,
  ctx/quant/thread tuning, and flash-attn flags.

## What is NOT validated (requires real hardware)
- Actual tok/s, TTFT, VRAM usage on RTX 4060.
- llama.cpp backend end-to-end (binary not installed in this container).
- Real driver/CUDA compatibility.

## How to validate on real hardware
1. Install llama.cpp with CUDA support.
2. Run `nimblelm optimize --model qwen3-1.7b` and `nimblelm hardware`.
3. Run llm-bench against the backend; record results in `docs/optimization-measurements.json`.
4. Compare with CPU-only profile.
