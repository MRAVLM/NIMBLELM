# Serve heavy model (Qwen3 4B) with llama.cpp
param(
    [string]$Model = "models/qwen3-4b-q4_k_m.gguf",
    [int]$Port = 8080
)

$env:LLAMA_BIN = "./build/bin/llama-server"
& $env:LLAMA_BIN -m $Model --port $Port --flash-attn on -ngl 999
