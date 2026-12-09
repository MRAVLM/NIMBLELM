#!/usr/bin/env bash
# Run on a machine with an NVIDIA RTX 4060 + CUDA. Not runnable in this dev container.
set -euo pipefail

MODEL="${MODEL:-models/qwen3-1.7b-q4_k_m.gguf}"
PORT="${PORT:-8080}"
LLAMA_BIN="${LLAMA_BIN:-./build/bin/llama-server}"

echo "==> optimize config"
python -m nimblelm.cli optimize --model qwen3-1.7b

echo "==> starting llama-server"
"$LLAMA_BIN" -m "$MODEL" --port "$PORT" --flash-attn on -ngl 999 &
SERVER_PID=$!
trap 'kill $SERVER_PID' EXIT
sleep 5

echo "==> probe"
PYTHONPATH=packages/llm-bench/src python -m llm_bench probe -c configs/bench-cuda.yaml

echo "==> run"
PYTHONPATH=packages/llm-bench/src python -m llm_bench run \
  -c configs/bench-cuda.yaml --tag rtx4060 --output-dir benchmarks/results

echo "==> done; inspect benchmarks/results/*.json and record tok/s, TTFT, VRAM into docs/optimization-measurements.json"