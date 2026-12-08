# Run the Ollama server on Windows with matched settings (8k ctx per slot, FlashAttention, f16 KV).
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Stop"

if (-not $env:OLLAMA_HOST) { $env:OLLAMA_HOST = "127.0.0.1:11434" }
if (-not $env:OLLAMA_NUM_PARALLEL) { $env:OLLAMA_NUM_PARALLEL = "4" }
if (-not $env:OLLAMA_CONTEXT_LENGTH) { $env:OLLAMA_CONTEXT_LENGTH = "8192" }
if (-not $env:OLLAMA_FLASH_ATTENTION) { $env:OLLAMA_FLASH_ATTENTION = "1" }
if (-not $env:OLLAMA_KV_CACHE_TYPE) { $env:OLLAMA_KV_CACHE_TYPE = "f16" }
if (-not $env:OLLAMA_KEEP_ALIVE) { $env:OLLAMA_KEEP_ALIVE = "30m" }
if (-not $env:OLLAMA_MODELS -and (Test-Path "D:\\")) { $env:OLLAMA_MODELS = "D:\\ollama-models" }

$OllamaExe = if ($env:OLLAMA_BIN) {
    $env:OLLAMA_BIN
} elseif (Test-Path "$env:USERPROFILE\.local\ollama\ollama.exe") {
    "$env:USERPROFILE\.local\ollama\ollama.exe"
} elseif (Test-Path "D:\\llm-tools\\ollama\\ollama.exe") {
    "D:\\llm-tools\\ollama\\ollama.exe"
} else {
    "ollama"
}

& $OllamaExe serve @ExtraArgs
