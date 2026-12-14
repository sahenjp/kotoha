[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'kotoha'),
    [string]$ModelPath,
    [switch]$NoModel,
    [switch]$Lite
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

foreach ($pattern in @('*.gguf', 'mozc.kdict')) {
    Get-ChildItem -LiteralPath $SourceDir -Filter $pattern -File | Where-Object { $_.DirectoryName -ne [IO.Path]::GetFullPath($InstallDir).TrimEnd('\') } | Copy-Item -Destination $InstallDir -Force
}
if ($ModelPath) {
    if (Test-Path -LiteralPath $ModelPath -PathType Container) {
        Get-ChildItem -LiteralPath $ModelPath -Filter '*.gguf' -File | Copy-Item -Destination $InstallDir -Force
    } elseif ((Test-Path -LiteralPath $ModelPath -PathType Leaf) -and $ModelPath.EndsWith('.gguf', [StringComparison]::OrdinalIgnoreCase)) {
        Copy-Item -LiteralPath $ModelPath -Destination $InstallDir -Force
    } else { throw "ModelPath must be a GGUF file or directory: $ModelPath" }
}


function Get-ReleaseFile([string]$Name) {
    $destination = Join-Path $InstallDir $Name
    $partial = "$destination.part"
    try {
        Invoke-WebRequest -Uri "https://github.com/sahenjp/kotoha/releases/latest/download/$Name" -OutFile $partial
        Move-Item -LiteralPath $partial -Destination $destination -Force
    } catch {
        Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
        Write-Warning "Download failed for ${Name}: $_"
    }
}
if (-not (Test-Path -LiteralPath (Join-Path $InstallDir 'mozc.kdict') -PathType Leaf)) {
    Get-ReleaseFile 'mozc.kdict'
}
if (-not $NoModel -and -not $ModelPath -and @(Get-ChildItem -LiteralPath $InstallDir -Filter '*.gguf' -File).Count -eq 0) {
    if ($Lite) { Get-ReleaseFile 'kotoha-ultra-90m-v1-Q4_K_M.gguf' }
    else { Get-ReleaseFile 'kotoha-ultra-90m-v1-Q8_0.gguf' }
}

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
    $installedModel = @('kotoha-ultra-90m-v1-Q8_0.gguf', 'kotoha-ultra-90m-v1-Q4_K_M.gguf', 'kotoha-ultra-310m-v1-s3-Q8_0.gguf', 'kotoha-standard.gguf', 'kotoha-lite.gguf') | ForEach-Object {
        $candidate = Join-Path $InstallDir $_
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $candidate }
    } | Select-Object -First 1
    if (-not $installedModel) { $installedModel = Get-ChildItem -LiteralPath $InstallDir -Filter '*.gguf' -File | Sort-Object Name | Select-Object -First 1 -ExpandProperty FullName }
    if ($installedModel) {
        if ($configObject.PSObject.Properties['model_path']) { $configObject.model_path = $installedModel }
        else { $configObject | Add-Member -NotePropertyName model_path -NotePropertyValue $installedModel }
    }
    $configObject | ConvertTo-Json -Depth 16 | Set-Content -Encoding UTF8 $configPath
}

$dll = Join-Path $InstallDir 'kotoha_tsf.dll'
& regsvr32.exe /s $dll
if ($LASTEXITCODE -ne 0) { throw "regsvr32 failed with exit code $LASTEXITCODE" }

Write-Host "Kotoha was installed to $InstallDir."
Write-Host 'Sign out and sign in again (or restart the applications you use) so they pick up the new input method.'
Write-Host "Compile or copy a dictionary to $dictPath, if no dictionary was included."
