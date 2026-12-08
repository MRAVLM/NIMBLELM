# Serve Qwen3.5-35B-A3B MoE across 10 GB CUDA VRAM + system DDR4/DDR5 RAM
# using llama.cpp's dynamic GPU expert cache (--cpu-moe --moe-cache-mib).
param(
    [string]$ModelPath = $(if ($env:LLAMACPP_MOE_MODEL) { $env:LLAMACPP_MOE_MODEL } elseif (Test-Path "models/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf") { "models/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf" } else { "D:/llm-models/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf" }),
    [string]$Alias = $(if ($env:LLAMACPP_ALIAS) { $env:LLAMACPP_ALIAS } else { "qwen3.5-35b-a3b" }),
    [string]$BindHost = $(if ($env:LLAMACPP_HOST) { $env:LLAMACPP_HOST } else { "127.0.0.1" }),
    [int]$Port = $(if ($env:LLAMACPP_PORT) { [int]$env:LLAMACPP_PORT } else { 8083 }),
    [int]$MoeCacheMib = $(if ($env:LLAMACPP_MOE_CACHE_MIB) { [int]$env:LLAMACPP_MOE_CACHE_MIB } else { 4800 }),
    [int]$Threads = $(if ($env:LLAMACPP_THREADS) { [int]$env:LLAMACPP_THREADS } else { 10 }),
    [int]$ThreadsBatch = $(if ($env:LLAMACPP_THREADS_BATCH) { [int]$env:LLAMACPP_THREADS_BATCH } else { 12 }),
    [int]$Parallel = $(if ($env:LLAMACPP_PARALLEL) { [int]$env:LLAMACPP_PARALLEL } else { 4 }),
    [int]$Ctx = $(if ($env:LLAMACPP_CTX) { [int]$env:LLAMACPP_CTX } else { 32768 }),
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Stop"

$ServerExe = if ($env:LLAMA_SERVER_BIN) {
    $env:LLAMA_SERVER_BIN
} elseif (Test-Path "$env:USERPROFILE\.local\llamacpp-cuda\llama-server.exe") {
    "$env:USERPROFILE\.local\llamacpp-cuda\llama-server.exe"
} else {
    "llama-server"
}

& $ServerExe `
    --model $ModelPath `
    --alias $Alias `
    --host $BindHost `
    --port $Port `
    --n-gpu-layers 99 `
    --cpu-moe `
    --moe-cache-mib $MoeCacheMib `
    --load-mode none `
    --threads $Threads `
    --threads-batch $ThreadsBatch `
    --flash-attn on `
    --cache-type-k q8_0 `
    --cache-type-v q8_0 `
    --ctx-size $Ctx `
    --parallel $Parallel `
    --metrics `
    @ExtraArgs
