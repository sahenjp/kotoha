[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'kotoha')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run install.ps1 from an elevated PowerShell prompt. TSF registration writes system-wide COM registration.'
}

$SourceDir = Split-Path -Parent $MyInvocation.MyCommand.Path
New-Item -ItemType Directory -Force $InstallDir | Out-Null
foreach ($file in @('kotoha_tsf.dll', 'kotoha_ffi.dll', 'kotoha-cli.exe')) {
    $source = Join-Path $SourceDir $file
    if (-not (Test-Path $source)) { throw "missing payload file: $source" }
}
Get-ChildItem $SourceDir -Filter '*.dll' | Copy-Item -Destination $InstallDir -Force
Copy-Item (Join-Path $SourceDir 'kotoha-cli.exe') $InstallDir -Force
$settings = Join-Path $SourceDir 'kotoha-settings.exe'
if (Test-Path $settings) { Copy-Item $settings $InstallDir -Force }

$configDir = Join-Path $env:APPDATA 'kotoha'
$configPath = Join-Path $configDir 'config.json'
New-Item -ItemType Directory -Force $configDir | Out-Null
$configWasCreated = $false
if (-not (Test-Path $configPath)) {
    $example = Join-Path $SourceDir 'config.json.example'
    if (Test-Path $example) {
        Copy-Item $example $configPath
    } else {
        '{}' | Set-Content -Encoding UTF8 $configPath
    }
    $configWasCreated = $true
}

$dictPath = Join-Path $InstallDir 'mozc.kdict'
$defaultInstallDir = [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA 'kotoha'))
$resolvedInstallDir = [IO.Path]::GetFullPath($InstallDir)
if ($configWasCreated -and
    -not $resolvedInstallDir.Equals($defaultInstallDir, [StringComparison]::OrdinalIgnoreCase)) {
    $configObject = Get-Content -Raw $configPath | ConvertFrom-Json
    if ($configObject.PSObject.Properties['dict_path']) {
        $configObject.dict_path = $dictPath
    } else {
        $configObject | Add-Member -NotePropertyName dict_path -NotePropertyValue $dictPath
    }
    $configObject | ConvertTo-Json -Depth 16 | Set-Content -Encoding UTF8 $configPath
}

$dll = Join-Path $InstallDir 'kotoha_tsf.dll'
& regsvr32.exe /s $dll
if ($LASTEXITCODE -ne 0) { throw "regsvr32 failed with exit code $LASTEXITCODE" }

Write-Host "Kotoha was installed to $InstallDir."
Write-Host 'Sign out and sign in again (or restart the applications you use) so they pick up the new input method.'
Write-Host "Compile or copy a dictionary to $dictPath, then edit $configPath if you use a neural GGUF model."
