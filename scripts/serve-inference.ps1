# Model-agnostic, offline llama.cpp launcher using existing Ollama GGUF weights.
# Does not change GPU clocks, power settings, model files or Ollama configuration.
# Context is PER SLOT; keep the model's embedded template and f16 KV by default.
param(
    [string]$Model = "",
    [string]$ModelPath = "",
    [string]$ProjectorPath = "",
    [string]$ServerPath = "",
    [int]$Port = 8091,
    [int]$Slots = 1,
    [int]$ContextPerSlot = 4096,
    [int]$Batch = 1024,
    [int]$MicroBatch = 1024,
    [int]$Threads = 6,
    [ValidateSet("f16", "q8_0")][string]$CacheType = "f16",
    [switch]$Vision,
    [switch]$BackendSampling
)
$ErrorActionPreference = "Stop"
if ($Port -lt 1 -or $Port -gt 65535 -or $Slots -lt 1 -or $ContextPerSlot -lt 512 -or
    $Batch -lt 1 -or $MicroBatch -lt 1 -or $MicroBatch -gt $Batch -or $Threads -lt 1) {
    throw "Invalid port, slot, context, batch or thread setting"
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use. No existing server will be stopped."
}
if (-not $ModelPath) {
    if (-not $Model) {
        $installed = @((Invoke-RestMethod "http://127.0.0.1:11434/api/tags").models)
        if ($installed.Count -ne 1) { throw "Specify -Model from the installed Ollama models (no automatic download)." }
        $Model = $installed[0].name
    }
    $body = @{ model = $Model } | ConvertTo-Json
    $show = Invoke-RestMethod "http://127.0.0.1:11434/api/show" -Method Post -Body $body -ContentType "application/json"
    if ($show.details.format -ne "gguf") { throw "Direct llama.cpp needs GGUF weights, not $($show.details.format)." }
    $paths = @([regex]::Matches($show.modelfile, '(?m)^FROM\s+(.+?)\r?$') | ForEach-Object { $_.Groups[1].Value.Trim().Trim('"') })
    if ($paths.Count -lt 1) { throw "Ollama did not expose a local weight path for $Model" }
    $ModelPath = $paths[0]
    if ($Vision -and -not $ProjectorPath -and $paths.Count -gt 1) { $ProjectorPath = $paths[1] }
}
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) { throw "Weight file not found: $ModelPath" }
if ($Vision -and (-not $ProjectorPath -or -not (Test-Path -LiteralPath $ProjectorPath -PathType Leaf))) {
    throw "Vision requires the existing matching projector file (-ProjectorPath)."
}
if (-not $Model) { $Model = [System.IO.Path]::GetFileNameWithoutExtension($ModelPath) }
if (-not $ServerPath) { $ServerPath = Join-Path $env:LOCALAPPDATA "Programs\Ollama\lib\ollama\llama-server.exe" }
if (-not (Test-Path -LiteralPath $ServerPath -PathType Leaf)) { throw "llama-server not found; specify -ServerPath." }
$source = Split-Path -Parent $ServerPath
$stage = Join-Path $env:LOCALAPPDATA "Temp\opencode\nimblelm-cuda-$Port"
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item -LiteralPath $ServerPath -Destination (Join-Path $stage "llama-server.exe") -Force
Get-ChildItem -LiteralPath $source -Filter "*.dll" | Copy-Item -Destination $stage -Force
$cuda = @("cuda_v13", "cuda_v12") | ForEach-Object { Join-Path $source $_ } | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if ($cuda) { Get-ChildItem -LiteralPath $cuda -Filter "*.dll" | Copy-Item -Destination $stage -Force }
$server = Join-Path $stage "llama-server.exe"
$arguments = @("-m", $ModelPath, "--alias", $Model, "--host", "127.0.0.1", "--port", "$Port",
    "-c", "$($ContextPerSlot * $Slots)", "-np", "$Slots", "-b", "$Batch", "-ub", "$MicroBatch",
    "-t", "$Threads", "--threads-batch", "$Threads", "-ngl", "auto", "-fa", "on",
    "-ctk", $CacheType, "-ctv", $CacheType, "--jinja", "--offline", "--poll", "100", "--prio", "2",
    "--cache-ram", "256", "--cache-idle-slots", "--ctx-checkpoints", "4", "--metrics",
    "--cors-origins", "localhost", "--no-context-shift")
if ($Vision) { $arguments += @("--mmproj", $ProjectorPath) }
if ($BackendSampling) { $arguments += "--backend-sampling" }
if ($CacheType -ne "f16") { Write-Warning "q8_0 KV is lossy. Compare quality to f16 before promoting this configuration." }
Write-Host "Model: $Model | slots: $Slots | context PER SLOT: $ContextPerSlot | KV: $CacheType | vision: $Vision"
Write-Host "Embedded model template is kept. Engine defaults may differ from Ollama's Modelfile."
Write-Host "For A/B tests, explicitly match sampling, thinking mode and context in both arms."
Write-Host "No GPU/system changes. Ctrl+C stops this server."
$oldPath = $env:PATH
try {
    $env:PATH = "$stage;$oldPath"
    & $server @arguments
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE" }
}
finally { $env:PATH = $oldPath }
