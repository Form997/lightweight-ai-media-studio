[CmdletBinding()]
param(
    [switch]$OfflineOnly,
    [switch]$SkipVenv,
    [switch]$DownloadFullFfmpeg,
    [string]$PythonTargetDir = "$env:LOCALAPPDATA\Programs\Python\Python311"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$env:PIP_NO_CACHE_DIR = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

function Invoke-NativeChecked {
    param(
        [Parameter(Mandatory=$true)][string]$FilePath,
        [Parameter(Mandatory=$true)][string[]]$Arguments,
        [string]$Description = "Command"
    )
    Write-Host ">> $Description : $FilePath $($Arguments -join ' ')"
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $FilePath @Arguments
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    if ($code -ne 0) {
        throw "$Description failed with exit code $code"
    }
}

function Test-RealPython311 {
    param([string]$ExePath)
    if ([string]::IsNullOrWhiteSpace($ExePath)) { return $false }
    if (!(Test-Path $ExePath)) { return $false }
    if ($ExePath -match "WindowsApps") { return $false }
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $ExePath -c "import sys, venv; assert sys.version_info[:2] == (3, 11)" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

# 1. Ensure standard directory tree
$dirs = @(
    "vendor\installers",
    "vendor\wheels",
    "bin",
    "weights\active",
    "weights\versions",
    "backups",
    "workspace\projects",
    "data\verified_raw",
    "data\processed"
)
foreach ($d in $dirs) {
    $full = Join-Path $RepoRoot $d
    if (!(Test-Path $full)) {
        New-Item -ItemType Directory -Force -Path $full | Out-Null
    }
}

# 2. Locate or install real Python 3.11 (bypassing broken winget / WindowsApps alias)
$py311 = $null
$candidates = @(
    (Join-Path $PythonTargetDir "python.exe"),
    "C:\Python311\python.exe"
)
$cmdPy = Get-Command python -ErrorAction SilentlyContinue
if ($cmdPy -and $cmdPy.Source) {
    $candidates += $cmdPy.Source
}
$cmdPy311 = Get-Command python3.11 -ErrorAction SilentlyContinue
if ($cmdPy311 -and $cmdPy311.Source) {
    $candidates += $cmdPy311.Source
}

foreach ($cand in $candidates) {
    if (Test-RealPython311 $cand) {
        $py311 = $cand
        break
    }
}

if (-not $py311) {
    $installerPath = Join-Path $RepoRoot "vendor\installers\python-3.11.9-amd64.exe"
    $installerUrl = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
    if (!(Test-Path $installerPath)) {
        if ($OfflineOnly) {
            throw "Python 3.11 not found and -OfflineOnly specified without cached installer at $installerPath"
        }
        Write-Host "Downloading Python 3.11.9 installer from $installerUrl ..."
        $wc = New-Object System.Net.WebClient
        $wc.Headers.Add("User-Agent", "LightweightMultimodalStudio/1.0")
        $wc.DownloadFile($installerUrl, $installerPath)
    }

    $fileInfo = Get-Item $installerPath
    if ($fileInfo.Length -lt 20MB) {
        throw "Downloaded Python installer size ($($fileInfo.Length) bytes) is unexpectedly small."
    }

    $sig = Get-AuthenticodeSignature $installerPath
    if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "Python Software Foundation") {
        throw "Authenticode verification failed for $installerPath (Status=$($sig.Status), Subject=$($sig.SignerCertificate.Subject))"
    }
    Write-Host "Authenticode verified: $($sig.SignerCertificate.Subject)"

    $installArgs = @(
        "/quiet",
        "InstallAllUsers=0",
        "PrependPath=0",
        "Include_test=0",
        "Include_doc=0",
        "Include_tcltk=0",
        "Include_launcher=0",
        "`"TargetDir=$PythonTargetDir`""
    )
    Write-Host "Installing Python 3.11.9 silently to $PythonTargetDir ..."
    $proc = Start-Process -FilePath $installerPath -ArgumentList ($installArgs -join " ") -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "Python 3.11.9 installer exited with code $($proc.ExitCode)"
    }

    $installedPy = Join-Path $PythonTargetDir "python.exe"
    if (!(Test-RealPython311 $installedPy)) {
        throw "Python 3.11 verification failed after installation at $installedPy"
    }
    $py311 = $installedPy
}
Write-Host "Using Python 3.11: $py311"

# 3. Create .venv & cache wheels in vendor/wheels/
if (-not $SkipVenv) {
    $venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (!(Test-Path $venvPy)) {
        Invoke-NativeChecked -FilePath $py311 -Arguments @("-m", "venv", ".venv") -Description "Create .venv"
    }
    if (!(Test-Path $venvPy)) {
        throw "Virtual environment python not found at $venvPy"
    }

    $wheelDir = Join-Path $RepoRoot "vendor\wheels"
    if (-not $OfflineOnly) {
        Invoke-NativeChecked -FilePath $venvPy -Arguments @(
            "-m", "pip", "download", "--only-binary=:all:", "--no-cache-dir",
            "--dest", $wheelDir, "pip", "wheel"
        ) -Description "Download pip/wheel"

        # CPU-only PyTorch from isolated PyTorch CPU index (prevents CUDA wheel from PyPI)
        Invoke-NativeChecked -FilePath $venvPy -Arguments @(
            "-m", "pip", "download", "--only-binary=:all:", "--no-cache-dir",
            "--index-url", "https://download.pytorch.org/whl/cpu",
            "--dest", $wheelDir, "torch>=2.5,<2.10"
        ) -Description "Download CPU-only PyTorch wheel"

        # PyPI binary wheels (numpy <2.5 for cp311 compatibility)
        Invoke-NativeChecked -FilePath $venvPy -Arguments @(
            "-m", "pip", "download", "--only-binary=:all:", "--no-cache-dir",
            "--dest", $wheelDir,
            "numpy>=1.26,<2.5", "pillow>=10.0", "imageio-ffmpeg>=0.5", "pytest>=8.0"
        ) -Description "Download PyPI binary wheels"
    }

    # Install strictly offline from vendor/wheels/
    Invoke-NativeChecked -FilePath $venvPy -Arguments @(
        "-m", "pip", "install", "--no-index", "--find-links", $wheelDir,
        "--no-cache-dir", "--only-binary=:all:",
        "torch", "numpy", "pillow", "imageio-ffmpeg", "pytest"
    ) -Description "Install dependencies offline from vendor/wheels"

    # 4. Provision static ffmpeg.exe into bin/ffmpeg.exe
    $ffSrc = & $venvPy -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
    $ffDst = Join-Path $RepoRoot "bin\ffmpeg.exe"
    if ($ffSrc -and (Test-Path $ffSrc)) {
        $needCopy = $true
        if (Test-Path $ffDst) {
            if ((Get-Item $ffDst).Length -eq (Get-Item $ffSrc).Length) {
                $needCopy = $false
            }
        }
        if ($needCopy) {
            Copy-Item -Path $ffSrc -Destination $ffDst -Force
            Write-Host "Copied static ffmpeg.exe -> $ffDst"
        }
    } else {
        Write-Warning "imageio_ffmpeg binary not found; pure-Python WAV/PNG/GIF/AVI fallback remains available."
    }

    if ($DownloadFullFfmpeg -and (-not $OfflineOnly)) {
        $ffZip = Join-Path $RepoRoot "vendor\installers\ffmpeg-release-essentials.zip"
        $ffUrl = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
        Write-Host "Downloading full FFmpeg essentials from $ffUrl ..."
        $wc = New-Object System.Net.WebClient
        $wc.Headers.Add("User-Agent", "LightweightMultimodalStudio/1.0")
        $wc.DownloadFile($ffUrl, $ffZip)
        $extractDir = Join-Path $RepoRoot "vendor\installers\_ffmpeg_extract"
        if (Test-Path $extractDir) { Remove-Item -Recurse -Force $extractDir }
        Expand-Archive -Path $ffZip -DestinationPath $extractDir -Force
        Get-ChildItem -Path $extractDir -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1 | ForEach-Object {
            Copy-Item $_.FullName (Join-Path $RepoRoot "bin\ffmpeg.exe") -Force
        }
        Get-ChildItem -Path $extractDir -Recurse -Filter "ffprobe.exe" | Select-Object -First 1 | ForEach-Object {
            Copy-Item $_.FullName (Join-Path $RepoRoot "bin\ffprobe.exe") -Force
        }
        Remove-Item -Recurse -Force $extractDir
    }

    if (Test-Path $ffDst) {
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $verLine = & $ffDst -version 2>$null | Select-Object -First 1
            Write-Host "FFmpeg ready: $verLine"
        } finally {
            $ErrorActionPreference = $prevPref
        }
    } else {
        Write-Warning "bin/ffmpeg.exe not present. Pure-Python stdlib wave + Pillow fallback is enabled."
    }

    # 5. Post-bootstrap verification
    Invoke-NativeChecked -FilePath $venvPy -Arguments @(
        "-c",
        "import torch, numpy, PIL, imageio_ffmpeg; torch.set_num_threads(2); assert not torch.cuda.is_available(); print('OK', torch.__version__, numpy.__version__, PIL.__version__, 'threads=' + str(torch.get_num_threads()))"
    ) -Description "Post-bootstrap Python/Torch verification"
}

Write-Host "Bootstrap complete."
