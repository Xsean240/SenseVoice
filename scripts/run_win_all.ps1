# One-click reproduction for Windows B (NVIDIA GPU): GPU backends, batch bucketing,
# streaming pipeline and micro-CER backfill (Member B).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/run_win_all.ps1 -Smoke
#   powershell -ExecutionPolicy Bypass -File scripts/run_win_all.ps1 `
#       -Manifest D:\coa-speech\local_data\aishell1\data_aishell\manifest.jsonl
param(
    [switch]$Smoke,
    [string]$Manifest = "",
    [string]$LogsDir = "",
    [string]$HypDir = "",
    [string]$OutDir = "",
    [string]$Python = "",
    [int]$Warmup = -1,
    [int]$Repeats = -1
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$ParentDir = Split-Path -Parent $RepoRoot

if (-not $Python) {
    $venvPython = Join-Path $ParentDir ".venv-win\Scripts\python.exe"
    if (Test-Path $venvPython) { $Python = $venvPython } else { $Python = "python" }
}
if (-not $Manifest) {
    $Manifest = Join-Path $ParentDir "local_data\aishell1\data_aishell\manifest.jsonl"
}
if (-not (Test-Path $Manifest)) {
    throw "Manifest not found: $Manifest (run exp/prepare_data.py first)"
}
$Manifest = (Resolve-Path $Manifest).Path
$DataDir = Split-Path -Parent $Manifest

if ($Smoke) {
    if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "outputs_smoke_repro" }
    if (-not $LogsDir) { $LogsDir = $OutDir }
    if (-not $HypDir) { $HypDir = Join-Path $OutDir "hyps" }
    $LongManifest = Join-Path $OutDir "long\manifest.jsonl"
} else {
    if (-not $LogsDir) { $LogsDir = Join-Path $ParentDir "coa-speech-docs\logs" }
    if (-not $HypDir) { $HypDir = Join-Path $RepoRoot "outputs_hyps" }
    $LongManifest = Join-Path $DataDir "long\manifest.jsonl"
}
if ($Warmup -lt 0) { if ($Smoke) { $Warmup = 1 } else { $Warmup = 5 } }
if ($Repeats -lt 0) { if ($Smoke) { $Repeats = 1 } else { $Repeats = 3 } }
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
New-Item -ItemType Directory -Force -Path $HypDir | Out-Null
$env:PYTHONUTF8 = "1"

$Suffix = ""
if ($Smoke) {
    $Suffix = "-smoke"
    $smokeManifest = Join-Path $DataDir "smoke_manifest.jsonl"
    $lines = Get-Content -Path $Manifest -TotalCount 8 -Encoding UTF8
    [System.IO.File]::WriteAllLines($smokeManifest, $lines, (New-Object System.Text.UTF8Encoding($false)))
    $Manifest = $smokeManifest
    Write-Host "Smoke manifest: $Manifest ($($lines.Count) utts)"
}

function Invoke-Step {
    param([string]$Name, [string[]]$StepArgs)
    Write-Host "=== $Name ==="
    & $Python @StepArgs
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Name (exit $LASTEXITCODE)" }
}
function LogPath([string]$Config) { return (Join-Path $LogsDir ("win-b_" + $Config + ".json")) }
function HypPath([string]$Config) { return (Join-Path $HypDir ("win-b_" + $Config)) }

$cerJobs = @()

# 1. GPU single-utterance benchmarks (PyTorch fp32 / fp16 / bf16, ORT CUDA)
foreach ($dtype in @("fp32", "fp16", "bf16")) {
    $cfg = "gpu-pt-$dtype$Suffix"
    Invoke-Step -Name $cfg -StepArgs @(
        "exp/bench_gpu.py", "--backend", "pt", "--dtype", $dtype,
        "--manifest", $Manifest, "--warmup", "$Warmup", "--repeats", "$Repeats",
        "--config-name", $cfg, "--output", (LogPath $cfg), "--hyp-dir", (HypPath $cfg)
    )
    $cerJobs += @{ cfg = $cfg; manifest = $Manifest }
}
$cfg = "gpu-ort-cuda$Suffix"
Invoke-Step -Name $cfg -StepArgs @(
    "exp/bench_gpu.py", "--backend", "ort",
    "--manifest", $Manifest, "--warmup", "$Warmup", "--repeats", "$Repeats",
    "--config-name", $cfg, "--output", (LogPath $cfg), "--hyp-dir", (HypPath $cfg)
)
$cerJobs += @{ cfg = $cfg; manifest = $Manifest }

# 2. Batch bucketing (random vs bucket)
$batchSizes = @(1, 4, 8, 16)
if ($Smoke) { $batchSizes = @(4) }
foreach ($order in @("random", "bucket")) {
    foreach ($bs in $batchSizes) {
        $cfg = "batch-${order}_bs$bs$Suffix"
        Invoke-Step -Name $cfg -StepArgs @(
            "exp/bench_batch.py", "--order", $order, "--batch-size", "$bs",
            "--manifest", $Manifest, "--warmup", "$Warmup", "--repeats", "$Repeats",
            "--config-name", $cfg, "--output", (LogPath $cfg), "--hyp-dir", (HypPath $cfg)
        )
        $cerJobs += @{ cfg = $cfg; manifest = $Manifest }
    }
}

# 3. Streaming chunked inference (short/long audio x serial/pipeline x fixed/VAD)
foreach ($src in @("short", "long")) {
    foreach ($mode in @("serial", "pipeline")) {
        foreach ($chunking in @("fixed", "vad")) {
            if ($Smoke -and $src -eq "short" -and $mode -eq "serial" -and $chunking -eq "vad") { continue }
            if ($Smoke -and $src -eq "long" -and -not ($mode -eq "pipeline" -and $chunking -eq "fixed")) { continue }
            $cfg = "stream-$src-$mode-$chunking$Suffix"
            $stepArgs = @(
                "exp/bench_stream.py", "--source", $src, "--mode", $mode, "--chunking", $chunking,
                "--manifest", $Manifest, "--warmup", "$Warmup", "--repeats", "$Repeats",
                "--config-name", $cfg, "--output", (LogPath $cfg), "--hyp-dir", (HypPath $cfg)
            )
            if ($src -eq "long") { $stepArgs += @("--long-manifest", $LongManifest) }
            Invoke-Step -Name $cfg -StepArgs $stepArgs
            $cerManifest = $Manifest
            if ($src -eq "long") { $cerManifest = $LongManifest }
            $cerJobs += @{ cfg = $cfg; manifest = $cerManifest }
        }
    }
}

# 4. Backfill real micro-CER for every log
foreach ($job in $cerJobs) {
    Write-Host "=== cer $($job.cfg) ==="
    & $Python exp/eval_cer.py --manifest $job.manifest --hyp-dir (HypPath $job.cfg) --update-json (LogPath $job.cfg)
    if ($LASTEXITCODE -ne 0) { throw "CER backfill failed: $($job.cfg)" }
}

Write-Host ""
Write-Host "=== Summary ==="
foreach ($job in $cerJobs) {
    $data = Get-Content -Path (LogPath $job.cfg) -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Host ("{0,-38} rtf={1} cer={2}" -f $data.config, $data.rtf, $data.cer)
}
Write-Host "Done. Logs written to $LogsDir"
