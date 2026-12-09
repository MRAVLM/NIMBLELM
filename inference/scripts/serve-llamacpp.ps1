# Serve with llama.cpp on Windows
param(
    [string]$Model = "models/qwen3-1.7b-q4_k_m.gguf",
    [int]$Port = 8080
)

$env:LLAMA_BIN = "./build/bin/llama-server.exe"
& $env:LLAMA_BIN -m $Model --port $Port --flash-attn on -ngl 999
