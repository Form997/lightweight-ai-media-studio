[CmdletBinding()]
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8765,
    [switch]$NoBrowser
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$env:OFFLINE_MODE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = $RepoRoot

$venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (!(Test-Path $venvPy)) {
    Write-Error "Missing .venv Python at $venvPy. Run scripts\bootstrap.ps1 first."
    exit 1
}

$cliArgs = @("-m", "studio.cli", "serve", "--host", $BindHost, "--port", "$Port")
if ($NoBrowser) {
    $cliArgs += "--no-open"
}

Write-Host "Starting Lightweight Multimodal Studio offline server on http://${BindHost}:${Port}/ ..."
& $venvPy @cliArgs
exit $LASTEXITCODE
