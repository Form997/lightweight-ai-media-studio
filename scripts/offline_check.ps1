[CmdletBinding()]
param()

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

$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $pyVer = & $venvPy -c "import sys; assert sys.version_info[:2] == (3, 11); print(sys.version.split()[0])"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Python 3.11 check failed."
        exit 1
    }
    Write-Host "Verified .venv Python: $pyVer"

    & $venvPy -m studio.cli verify-offline
    $selfExit = $LASTEXITCODE
    if ($selfExit -ne 0) {
        Write-Error "Offline self-check failed with exit code $selfExit"
        exit $selfExit
    }
} finally {
    $ErrorActionPreference = $prevPref
}

Write-Host "Offline check PASSED."
exit 0
