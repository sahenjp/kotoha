[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'kotoha'),
    [switch]$RemoveUserData
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run uninstall.ps1 from an elevated PowerShell prompt.'
}

$dll = Join-Path $InstallDir 'kotoha_tsf.dll'
if (Test-Path -LiteralPath $dll -PathType Leaf) {
    & regsvr32.exe /u /s $dll
    if ($LASTEXITCODE -ne 0) { throw "regsvr32 unregister failed with exit code $LASTEXITCODE" }
}

if (Test-Path -LiteralPath $InstallDir -PathType Container) {
    # The default installation directory also holds history and personal files.
    $payload = @('kotoha_tsf.dll', 'kotoha_ffi.dll', 'kotoha-cli.exe', 'kotoha-settings.exe',
                 'uninstall.ps1', 'llama.dll', 'ggml.dll', 'mozc.kdict')
    Get-ChildItem -LiteralPath $InstallDir -File |
        Where-Object { $_.Name -in $payload -or $_.Name -like 'ggml-*.dll' } |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }
    if (-not (Get-ChildItem -LiteralPath $InstallDir -Force)) {
        [IO.Directory]::Delete($InstallDir)
    }
}
if ($RemoveUserData) {
    foreach ($name in 'history.db', 'history.db-wal', 'history.db-shm', 'history.db-journal') {
        $path = Join-Path (Join-Path $env:LOCALAPPDATA 'kotoha') $name
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            Remove-Item -LiteralPath $path -Force
        }
    }
    Remove-Item -Recurse -Force (Join-Path $env:APPDATA 'kotoha') -ErrorAction SilentlyContinue
}

Write-Host 'Kotoha was unregistered and removed. User configuration was preserved unless -RemoveUserData was specified.'
