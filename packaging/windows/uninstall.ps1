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
if (Test-Path $dll) {
    & regsvr32.exe /u /s $dll
    if ($LASTEXITCODE -ne 0) { throw "regsvr32 unregister failed with exit code $LASTEXITCODE" }
}

foreach ($name in 'KOTOHA_CONFIG_PATH', 'KOTOHA_DICT_PATH', 'KOTOHA_HISTORY_DB') {
    $value = [Environment]::GetEnvironmentVariable($name, 'User')
    if ($value -and ($value.StartsWith($env:APPDATA, [StringComparison]::OrdinalIgnoreCase) -or
                     $value.StartsWith($InstallDir, [StringComparison]::OrdinalIgnoreCase))) {
        [Environment]::SetEnvironmentVariable($name, $null, 'User')
    }
}

if (Test-Path $InstallDir) {
    Remove-Item -Recurse -Force $InstallDir
}
if ($RemoveUserData) {
    Remove-Item -Recurse -Force (Join-Path $env:APPDATA 'kotoha') -ErrorAction SilentlyContinue
}

Write-Host 'Kotoha was unregistered and removed. User configuration was preserved unless -RemoveUserData was specified.'
