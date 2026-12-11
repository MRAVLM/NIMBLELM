# Start the tuned llama-server that NimbleLM uses in optimized mode.
#
# Direct CUDA path: copies Ollama's llama-server + CUDA DLLs into %TEMP%\lcuda so the
# backend finds ggml-cuda.dll next to the exe (PATH alone is not enough on this build).
# Same Qwen2.5 3B Q4_K_M weights and same sampling -- only server flags change.
#
# WINNING SETTINGS for chat TTFT < 20 ms (measured 2026-12-10, warm consecutive
# chat, same Qwen2.5 3B Q4_K_M weights and same sampling as the 31 ms baseline):
#   -ngl 99            all layers on GPU
#   -fa on             flash attention
#   -ctk/-ctv q8_0     8-bit KV cache (quality verified unchanged, 5/5)
#   -c 2048 -np 1      1 slot x 2048 ctx  <-- the big win: warm median 17.6 ms
#                      (2 slots back to ~28 ms, ctx 4096 back to ~19 ms)
#   minimal ChatML     --chat-template-file chatml-template.jinja (same ChatML
#   template           tokens as the model template, no Jinja engine overhead)
#   no speculation     spec-type none: ngram spec slowed first-token path here
#                      (measured 2026-12-10, see scripts/bench-server-variants.py:
#                      ngram-map-k 94 tok/s, ngram-cache 79 tok/s vs 104 baseline
#                      on freeform chat; quality equal, speed worse). Prompt
#                      cache IS on (--cache-idle-slots + default cache-prompt):
#                      a repeated system prompt reused 923 cached tokens.
#                      --cache-reuse added nothing extra here, so it stays off.
#                      threads/batch/poll/KV-type sweeps (scripts/bench-server-
#                      flags.py) were all within noise of this baseline, and
#                      q4 KV cache dropped quality to 3/5, so none are used.
#   -bs backend        measured 2026-12-10 by scripts/bench-ab.py (interleaved
#   sampling           A/B, 9 runs each, same prompt/seed): decode 96.3 vs 84.0
#                      tok/s median (+15%), total wall time 773 vs 838 ms, and
#                      the seeded answer text was identical between modes
#                      (quality keywords 9/9 in both). First-token prompt time
#                      rises (31.5 vs 12.3 ms) but total answer time falls.
#                      Source: ggml-org/llama.cpp PR #25532 / issue #27050.
#                      GGML_CUDA_GRAPH_OPT=1, -sm none, KV f16 and --no-mmap
#                      were also measured (scripts/bench-new-flags.py): no
#                      gain on this build, so they stay off.
#   --cache-idle-slots prompt prefix cache kept between requests
#   GPU clock lock     NONE. This script changes no GPU or system settings at
#                      all (no clock lock, no power limit). Only the server
#                      process runs; stop it and nothing remains changed.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/serve-llamacpp-opt.ps1
#
# State rule (user law): this script changes NO GPU/system settings. It only
# starts the server process. Ctrl+C / close stops it; clocks and power stay at
# factory defaults the whole time. Staged DLLs in %TEMP%\lcuda are Temp files.

param(
    [int]$Port = 8091,
    [int]$Slots = 1,
    [int]$Ctx = 2048,
    [string]$Model = "qwen2.5:3b",
    [int]$Threads = 6
)

$ErrorActionPreference = "Stop"

$root = Join-Path $env:LOCALAPPDATA "Programs\Ollama\lib\ollama"
$serverSrc = Join-Path $root "llama-server.exe"
$cuda13 = Join-Path $root "cuda_v13"
$cuda12 = Join-Path $root "cuda_v12"
if (-not (Test-Path $serverSrc)) {
    throw "llama-server.exe was not found next to Ollama: $serverSrc"
}

# Stage exe + all DLLs in one folder so ggml-cuda.dll is found.
$dir = Join-Path $env:TEMP "lcuda"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
Copy-Item (Join-Path $root "llama-server.exe") $dir -Force
Copy-Item (Join-Path $root "ggml*.dll") $dir -Force
Copy-Item (Join-Path $root "libllama*.dll") $dir -Force
Copy-Item (Join-Path $root "libmtmd.dll") $dir -Force -ErrorAction SilentlyContinue
Copy-Item (Join-Path $root "libc++.dll") $dir -Force -ErrorAction SilentlyContinue
Copy-Item (Join-Path $root "libwinpthread-1.dll") $dir -Force -ErrorAction SilentlyContinue
Copy-Item (Join-Path $root "libomp.dll") $dir -Force -ErrorAction SilentlyContinue
Copy-Item (Join-Path $root "libunwind.dll") $dir -Force -ErrorAction SilentlyContinue
if (Test-Path $cuda13) { Copy-Item (Join-Path $cuda13 "ggml-cuda.dll") $dir -Force; Copy-Item (Join-Path $cuda13 "*.dll") $dir -Force }
if (Test-Path $cuda12) { Copy-Item (Join-Path $cuda12 "*.dll") $dir -Force }
$server = Join-Path $dir "llama-server.exe"

$ErrorActionPreference = "Continue"
$line = (ollama show --modelfile $Model 2>$null | Select-String '^FROM ' | Select-Object -First 1).ToString()
$ErrorActionPreference = "Stop"
if ($line) { $blob = $line.Substring(5).Trim() }
else {
    # Ollama manifest can be unreadable after a machine restart; fall back to
    # the known Qwen2.5 3B blob on disk so the tuned server needs no download.
    $blob = Join-Path $env:USERPROFILE ".ollama\models\blobs\sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6"
    if (-not (Test-Path $blob)) { throw "Model $Model not found and fallback blob missing" }
    Write-Host "Ollama manifest unreadable; using on-disk blob: $blob"
}

$env:PATH = "$dir;$env:PATH"
$env:GGML_CUDA_FORCE_MMQ = "1"
Write-Host "Serving $Model on http://127.0.0.1:$Port with $Slots slots, ctx=$Ctx (direct CUDA)"
Write-Host "Weights: $blob"
Write-Host "No GPU/system settings are changed. Ctrl+C stops the server."

# No GPU settings are touched: no clock lock, no power limit, nothing to undo.
# The server below is the only process this script starts.
$tpl = Join-Path $PSScriptRoot "chatml-template.jinja"
if (-not (Test-Path $tpl)) { throw "Minimal ChatML template not found: $tpl" }

# Sampling matches the Ollama defaults for Qwen2.5, so answers read the same
# in normal mode and optimized mode.
try {
    & $server -m $blob --alias qwen2.5-3b -c $Ctx -b 1024 -ub 1024 -np $Slots -t $Threads `
        -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --kv-offload `
        --host 127.0.0.1 --port $Port --jinja --chat-template-file $tpl `
        --cache-idle-slots -bs `
        --temp 0.8 --top-p 0.9 --top-k 40 --repeat-penalty 1.1 `
        --threads-batch $Threads --poll 100 --prio 2 --prio-batch 2
}
finally {
    # Nothing to restore: no clocks, power limits, or system settings were ever
    # changed. Staged DLLs in %TEMP%\lcuda are harmless Temp files.
    Write-Host "Server stopped. GPU/system state untouched (factory defaults kept)."
}
