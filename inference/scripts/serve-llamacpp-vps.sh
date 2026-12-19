#!/usr/bin/env bash
# Serve a GGUF model with llama-server on a CPU-only server or VPS.
# Binds loopback by default; put the gateway (or nginx) in front of it.
# Every setting can be overridden through the environment:
#   LLAMACPP_MODEL=/srv/models/qwen2.5-3b-instruct-q4_k_m.gguf \
#     inference/scripts/serve-llamacpp-vps.sh
# If LLAMACPP_MODEL is empty, the script downloads the default GGUF with `hf`
# on the first run (needs huggingface_hub).
set -euo pipefail

ALIAS="${LLAMACPP_ALIAS:-qwen2.5-3b}"
HOST="${LLAMACPP_HOST:-127.0.0.1}"
PORT="${LLAMACPP_PORT:-8080}"
MODEL_PATH="${LLAMACPP_MODEL:-}"
HF_REPO="${LLAMACPP_HF_REPO:-Qwen/Qwen2.5-3B-Instruct-GGUF}"
HF_FILE="${LLAMACPP_HF_FILE:-qwen2.5-3b-instruct-q4_k_m.gguf}"

# Physical cores, not hyperthreads: SMT siblings share one core's execution
# units and slow down memory-bound token decode.
physical_cores() {
  if command -v lscpu >/dev/null 2>&1; then
    local n
    n="$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l | tr -d ' ')"
    if [ "${n:-0}" -gt 0 ]; then
      echo "$n"
      return
    fi
  fi
  nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2
}

THREADS="${LLAMACPP_THREADS:-$(physical_cores)}"
# Total KV budget shared by all slots: 8192 / 2 slots = 4096 per request,
# which matches context_tokens in configs/gateway-vps.yaml.
CTX="${LLAMACPP_CTX:-8192}"
PARALLEL="${LLAMACPP_PARALLEL:-2}" # slots; keep configs/gateway-vps.yaml max_concurrency equal
BATCH="${LLAMACPP_BATCH:-1024}"
UBATCH="${LLAMACPP_UBATCH:-512}"
NGL="${LLAMACPP_NGL:-0}"           # GPU layers; 0 means CPU only
FLASH="${LLAMACPP_FLASH_ATTN:-auto}"
KV="${LLAMACPP_KV_TYPE:-f16}"      # f16 keeps quality; q8_0 is lossy and only for low RAM
CACHE_RAM="${LLAMACPP_CACHE_RAM:-256}" # MiB for the prompt cache; the 8192 default is too much on a small VPS

if [ -z "$MODEL_PATH" ]; then
  if ! command -v hf >/dev/null 2>&1; then
    echo "LLAMACPP_MODEL is empty and 'hf' is not installed (pip install huggingface_hub)" >&2
    exit 1
  fi
  MODEL_PATH="$(hf download "$HF_REPO" "$HF_FILE" --quiet)"
fi
if [ ! -f "$MODEL_PATH" ]; then
  echo "model file not found: $MODEL_PATH" >&2
  exit 1
fi

ARGS=(
  --model "$MODEL_PATH"
  --alias "$ALIAS"
  --host "$HOST" --port "$PORT"
  --n-gpu-layers "$NGL"
  --threads "$THREADS" --threads-batch "$THREADS"
  --ctx-size "$CTX" --parallel "$PARALLEL"
  --batch-size "$BATCH" --ubatch-size "$UBATCH"
  --flash-attn "$FLASH"
  --cache-type-k "$KV" --cache-type-v "$KV"
  --cache-ram "$CACHE_RAM"
  --jinja --metrics --no-webui
  --prio 0 --poll 50
)
if [ "${LLAMACPP_MLOCK:-0}" = "1" ]; then
  # Keep weights in RAM (needs LimitMEMLOCK and enough free memory).
  ARGS+=(--load-mode "mmap+mlock")
fi

exec llama-server "${ARGS[@]}" "$@"
