#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-models}"
mkdir -p "$MODEL_DIR"

echo "Fetching models..."
# Qwen3 0.6B
if [ ! -f "$MODEL_DIR/qwen3-0.6b-q4_k_m.gguf" ]; then
    echo "Downloading Qwen3 0.6B..."
    # wget -O "$MODEL_DIR/qwen3-0.6b-q4_k_m.gguf" https://huggingface.co/...
fi

echo "Done."
