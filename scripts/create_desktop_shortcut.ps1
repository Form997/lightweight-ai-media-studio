[CmdletBinding()]
param(
    [string]$ShortcutName = "Lightweight AI Studio"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LauncherPath = Join-Path $RepoRoot "scripts\launch_app.vbs"
$DesktopPath = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $DesktopPath "$ShortcutName.lnk"

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = "wscript.exe"
$Shortcut.Arguments = "`"$LauncherPath`""
$Shortcut.WorkingDirectory = $RepoRoot
$Shortcut.Description = "Lightweight Multimodal Studio (Offline AI App)"
$Shortcut.IconLocation = "$env:SystemRoot\System32\shell32.dll,238"
$Shortcut.Save()

Write-Host "Created Desktop App shortcut: $ShortcutPath"
