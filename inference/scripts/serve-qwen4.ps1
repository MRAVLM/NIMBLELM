# Serve Qwen4-35B-A3B (35B MoE + 20B Engram + 2B MTP = 57B total, 3B active, 1M native context)
# on 10 GB CUDA VRAM + 48 GB RAM via llama.cpp (b13024+).
# By default on 48 GB RAM, locks all 29.8 GiB into RAM (--load-mode none --lazy-mode off)
# and enables 1-token built-in MTP (--spec-type draft-mtp --spec-draft-n-max 1) for ~60 tok/s.
# Pass -NvmeLazy on <=32 GB RAM machines or when co-hosting another 35B model in RAM.
param(
    [string]$ModelPath = $(if ($env:LLAMACPP_QWEN4_MODEL) { $env:LLAMACPP_QWEN4_MODEL } else { "models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" }),
    [string]$Alias = $(if ($env:LLAMACPP_ALIAS) { $env:LLAMACPP_ALIAS } else { "qwen4-35b-a3b" }),
    [string]$BindHost = $(if ($env:LLAMACPP_HOST) { $env:LLAMACPP_HOST } else { "127.0.0.1" }),
    [int]$Port = $(if ($env:LLAMACPP_PORT) { [int]$env:LLAMACPP_PORT } else { 8084 }),
    [int]$MoeCacheMib = $(if ($env:LLAMACPP_MOE_CACHE_MIB) { [int]$env:LLAMACPP_MOE_CACHE_MIB } else { 4800 }),
    [int]$Threads = $(if ($env:LLAMACPP_THREADS) { [int]$env:LLAMACPP_THREADS } else { 10 }),
    [int]$ThreadsBatch = $(if ($env:LLAMACPP_THREADS_BATCH) { [int]$env:LLAMACPP_THREADS_BATCH } else { 12 }),
    [int]$Parallel = $(if ($env:LLAMACPP_PARALLEL) { [int]$env:LLAMACPP_PARALLEL } else { 4 }),
    [int]$Ctx = $(if ($env:LLAMACPP_CTX) { [int]$env:LLAMACPP_CTX } else { 65536 }),
    [int]$MtpDraftMax = $(if ($env:LLAMACPP_MTP_DRAFT_MAX) { [int]$env:LLAMACPP_MTP_DRAFT_MAX } else { 1 }),
    [switch]$NvmeLazy,
    [switch]$DisableMtp,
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

$LoadArgs = if ($NvmeLazy) {
    @("--load-mode", "mmap", "--lazy-mode", "on")
} else {
    @("--load-mode", "none", "--lazy-mode", "off")
}

$MtpArgs = if ($DisableMtp -or $MtpDraftMax -le 0) {
    @()
} else {
    @("--spec-type", "draft-mtp", "--spec-draft-n-max", "$MtpDraftMax")
}

$MoeCacheArgs = if ($MoeCacheMib -gt 0) {
    @("--moe-cache-mib", "$MoeCacheMib")
} else {
    @()
}

& $ServerExe `
    --model $ModelPath `
    --alias $Alias `
    --host $BindHost `
    --port $Port `
    --n-gpu-layers 99 `
    --cpu-moe `
    @MoeCacheArgs `
    @LoadArgs `
    -ot "per_layer_token_embd=CPU" `
    --threads $Threads `
    --threads-batch $ThreadsBatch `
    --flash-attn on `
    --cache-type-k q8_0 `
    --cache-type-v q8_0 `
    --ctx-size $Ctx `
    --parallel $Parallel `
    --kv-unified `
    --jinja `
    --metrics `
    @MtpArgs `
    @ExtraArgs
