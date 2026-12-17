# One-click Release performance benchmark for QwenZImage.NET.
#
# Builds tools/PerformanceBenchmark in Release, then runs the full 24-case
# benchmark against the real CUDA native library with the configured weights.
# Results (PNGs, report.md, report.json, run.log) are written to -Out.
#
# Usage (from any directory):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run-performance-benchmark.ps1
#   ... -Only qwen21-turbo-512-cold,zimage-bf16-512-warm   # subset, for a quick check
#   ... -SkipRun                                           # build + path checks only
#
# The script temporarily hides global.json when the pinned SDK is not
# installed, and restores it before exiting.

[CmdletBinding()]
param(
    [string]$Native = 'artifacts/native/Windows-AMD64-cuda/QwenZImageNative.dll',
    [string]$Config = 'QwenZImage.config.json',
    [string]$Out = 'artifacts/performance-benchmark/latest',
    [string[]]$Only = @(),
    [int]$TimeoutMinutes = 25,
    [switch]$SkipRun,
    [switch]$NoBuild
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Resolve-FromRoot([string]$path) {
    if ([System.IO.Path]::IsPathRooted($path)) { return $path }
    return [System.IO.Path]::GetFullPath((Join-Path $root $path))
}

$nativePath = Resolve-FromRoot $Native
$configPath = Resolve-FromRoot $Config
$outPath = Resolve-FromRoot $Out

if (-not (Test-Path -LiteralPath $nativePath)) {
    Write-Host "[error] native CUDA library not found: $nativePath" -ForegroundColor Red
    Write-Host "        Build it with scripts\build-native-cuda.bat 89 or pass -Native <path>."
    exit 2
}
if (-not (Test-Path -LiteralPath $configPath)) {
    Write-Host "[error] config file not found: $configPath" -ForegroundColor Red
    exit 2
}

# ---- global.json workaround: the repo pins an exact SDK that may not be installed.
$globalJson = Join-Path $root 'global.json'
$globalJsonBak = Join-Path $root 'global.json.benchmark-bak'
$movedGlobal = $false

try {
    if (Test-Path -LiteralPath $globalJson) {
        $pinned = $null
        try {
            $pinned = (Get-Content -LiteralPath $globalJson -Raw | ConvertFrom-Json).sdk.version
        } catch { }
        $sdks = @(& dotnet --list-sdks 2>$null)
        $hasPinned = $false
        if ($pinned) {
            $hasPinned = [bool]($sdks | Where-Object { $_ -match ("^\s*" + [regex]::Escape($pinned) + "\s") })
        }
        if (-not $hasPinned) {
            if (Test-Path -LiteralPath $globalJsonBak) { Remove-Item -LiteralPath $globalJsonBak -Force }
            Move-Item -LiteralPath $globalJson -Destination $globalJsonBak -Force
            $movedGlobal = $true
            Write-Host "[info] pinned SDK $pinned is not installed; global.json temporarily disabled."
        }
    }

    $project = Join-Path $root 'tools/PerformanceBenchmark/QwenZImage.PerformanceBenchmark.csproj'
    $dll = Join-Path $root 'tools/PerformanceBenchmark/bin/Release/net10.0/QwenZImage.PerformanceBenchmark.dll'

    if (-not $NoBuild) {
        Write-Host "[info] building performance benchmark (Release)..."
        & dotnet build $project -c Release --nologo -v quiet
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[error] build failed (exit $LASTEXITCODE)" -ForegroundColor Red
            exit $LASTEXITCODE
        }
    }
    if (-not (Test-Path -LiteralPath $dll)) {
        Write-Host "[error] benchmark binary not found: $dll" -ForegroundColor Red
        exit 2
    }

    Write-Host "[info] benchmark : $dll"
    Write-Host "[info] native    : $nativePath"
    Write-Host "[info] config    : $configPath"
    Write-Host "[info] output    : $outPath"
    if ($SkipRun) {
        Write-Host "[info] -SkipRun set; build and path checks passed."
        exit 0
    }

    if (Test-Path -LiteralPath $outPath) {
        Remove-Item -LiteralPath $outPath -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $outPath | Out-Null
    $logPath = Join-Path $outPath 'run.log'

    $argList = @(
        $dll,
        '--native', $nativePath,
        '--config', $configPath,
        '--out', $outPath,
        '--timeout-minutes', "$TimeoutMinutes"
    )
    foreach ($id in $Only) {
        if ($id -and $id.Trim()) {
            $argList += @('--only', $id.Trim())
        }
    }

    Write-Host "[info] starting benchmark (this takes roughly 18-22 minutes on an RTX 4090)..."
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    # Native tools write progress to stderr; keep those lines as plain text so
    # the run neither aborts nor fills the log with PowerShell error records.
    $previousErrorAction = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & dotnet @argList 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.ToString() } else { $_ }
        } | Tee-Object -FilePath $logPath
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    $sw.Stop()

    Write-Host ""
    Write-Host ("[info] finished in {0:N1} min, exit code {1}" -f ($sw.Elapsed.TotalMinutes), $code)
    $reportJson = Join-Path $outPath 'report.json'
    if (Test-Path -LiteralPath $reportJson) {
        try {
            $summary = (Get-Content -LiteralPath $reportJson -Raw -Encoding UTF8 | ConvertFrom-Json).summary
            Write-Host ("[summary] cases={0} passed={1} failed={2} total_wall={3}s" -f `
                $summary.cases, $summary.passed, $summary.failed, $summary.total_wall_seconds)
        } catch { }
    }
    Write-Host "[info] results are in: $outPath"
    exit $code
}
finally {
    if ($movedGlobal -and (Test-Path -LiteralPath $globalJsonBak) -and -not (Test-Path -LiteralPath $globalJson)) {
        Move-Item -LiteralPath $globalJsonBak -Destination $globalJson -Force
    }
}
