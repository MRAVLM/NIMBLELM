# Benchmark CUDA, Vulkan and Ollama engines in isolation on Windows:
# start one server, measure it with llm-bench, stop it cleanly so VRAM is freed,
# then merge all runs into a combined Markdown report.
param(
    [string]$Config = "configs/bench-cuda.yaml",
    [string[]]$Engines = @("llamacpp-cuda", "llamacpp-vulkan", "ollama-cuda"),
    [string]$OutputDir = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$BenchArgs = @()
)

$ErrorActionPreference = "Stop"
$Engines = @($Engines | ForEach-Object { $_ -split "," } | Where-Object { $_ })
Set-Location (Resolve-Path "$PSScriptRoot\..\..")

if (-not $OutputDir) {
    $stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss")
    $OutputDir = "benchmarks/results/$stamp-rtx3080"
}
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$LogDir = Join-Path $env:TEMP ("llm-bench-logs-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Test-EngineUp([int]$Port) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/v1/models" -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

foreach ($engine in $Engines) {
    $proc = $null
    try {
        switch -Wildcard ($engine) {
            "llamacpp-cuda" {
                $port = 8080
                $proc = Start-Process -FilePath "powershell.exe" -ArgumentList @(
                    "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", "inference/scripts/serve-llamacpp.ps1",
                    "-Backend", "cuda", "-Port", "8080", "-Parallel", "4", "-Ctx", "32768"
                ) -RedirectStandardOutput "$LogDir\$engine.out.log" -RedirectStandardError "$LogDir\$engine.err.log" -PassThru -WindowStyle Hidden
            }
            "llamacpp-vulkan" {
                $port = 8081
                $proc = Start-Process -FilePath "powershell.exe" -ArgumentList @(
                    "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", "inference/scripts/serve-llamacpp.ps1",
                    "-Backend", "vulkan", "-Port", "8081", "-Parallel", "4", "-Ctx", "32768"
                ) -RedirectStandardOutput "$LogDir\$engine.out.log" -RedirectStandardError "$LogDir\$engine.err.log" -PassThru -WindowStyle Hidden
            }
            "ollama*" {
                $port = 11434
                if (-not (Test-EngineUp $port)) {
                    $proc = Start-Process -FilePath "powershell.exe" -ArgumentList @(
                        "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-File", "inference/scripts/serve-ollama.ps1"
                    ) -RedirectStandardOutput "$LogDir\$engine.out.log" -RedirectStandardError "$LogDir\$engine.err.log" -PassThru -WindowStyle Hidden
                }
            }
            default {
                throw "Unknown engine preset: $engine"
            }
        }

        Write-Host "==> Waiting for $engine on :$port ..."
        for ($i = 0; $i -lt 180; $i++) {
            if (Test-EngineUp $port) { break }
            if ($proc -and $proc.HasExited) { break }
            Start-Sleep -Seconds 1
        }
        if (-not (Test-EngineUp $port)) {
            Write-Warning "!! $engine failed to become ready on :$port"
            if (Test-Path "$LogDir\$engine.err.log") { Get-Content "$LogDir\$engine.err.log" -Tail 25 | Write-Warning }
            continue
        }

        uv run llm-bench run -c $Config --engine $engine --output-dir $OutputDir --tag $engine @BenchArgs
    } finally {
        if ($proc -and -not $proc.HasExited) {
            & taskkill /F /T /PID $proc.Id 2>$null | Out-Null
            Start-Sleep -Seconds 2
        }
    }
}

$jsons = Get-ChildItem -Path $OutputDir -Filter "*.json" | Sort-Object Name | ForEach-Object { $_.FullName }
if (-not $jsons) {
    throw "No benchmark JSON files were produced in $OutputDir"
}
uv run llm-bench report @jsons --format markdown --output "$OutputDir/READ