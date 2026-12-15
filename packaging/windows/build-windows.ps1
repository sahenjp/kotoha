[CmdletBinding()]
param(
    [switch]$WithNeural,
    [switch]$NoNeural,
    [switch]$Installer,
    [string]$ModelPath,
    [string]$LlamaIncludeDir = $env:LLAMA_INCLUDE_DIR,
    [string]$LlamaLibDir = $env:LLAMA_LIB_DIR,
    [string]$Configuration = 'Release'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($WithNeural -and $NoNeural) {
    throw 'Choose either -WithNeural or -NoNeural, not both.'
}
if (-not $WithNeural) {
    $NoNeural = $true
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Resolve-Path (Join-Path $ScriptDir '..\..')
$BuildRoot = Join-Path $ScriptDir '.build'
$TsfBuild = Join-Path $BuildRoot 'tsf'
$Dist = Join-Path $Root 'dist\kotoha-windows-x64'

if ($WithNeural) {
    if ([string]::IsNullOrWhiteSpace($LlamaIncludeDir) -or [string]::IsNullOrWhiteSpace($LlamaLibDir)) {
        throw '-WithNeural requires LLAMA_INCLUDE_DIR and LLAMA_LIB_DIR (or the matching parameters).'
    }
    if (-not (Test-Path (Join-Path $LlamaIncludeDir 'llama.h'))) {
        throw "llama.h was not found in $LlamaIncludeDir"
    }
    if (-not (Test-Path $LlamaLibDir)) {
        throw "LLAMA_LIB_DIR does not exist: $LlamaLibDir"
    }
    $env:LLAMA_INCLUDE_DIR = $LlamaIncludeDir
    $env:LLAMA_LIB_DIR = $LlamaLibDir
    $cargoFeatureArgs = @()
} else {
    $cargoFeatureArgs = @('--no-default-features')
}

Write-Host 'Building kotoha_ffi.dll and kotoha-cli.exe...'
& cargo build --release --locked --manifest-path (Join-Path $Root 'Cargo.toml') `
    -p kotoha-ffi -p kotoha-cli @cargoFeatureArgs
if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }

Write-Host 'Building kotoha-settings.exe...'
& cargo build --release --locked --manifest-path (Join-Path $Root 'Cargo.toml') -p kotoha-settings
if ($LASTEXITCODE -ne 0) { throw "kotoha-settings build failed with exit code $LASTEXITCODE" }

$targetRelease = Join-Path $Root 'target\release'
$ffiDll = Join-Path $targetRelease 'kotoha_ffi.dll'
$cliExe = Join-Path $targetRelease 'kotoha-cli.exe'
$settingsExe = Join-Path $targetRelease 'kotoha-settings.exe'
foreach ($required in @($ffiDll, $cliExe, $settingsExe)) {
    if (-not (Test-Path $required)) {
        throw "expected Rust build output is missing: $required"
    }
}

Write-Host 'Building kotoha_tsf.dll with CMake/MSVC...'
Remove-Item -Recurse -Force $TsfBuild -ErrorAction SilentlyContinue
& cmake -S (Join-Path $Root 'frontends\windows-tsf') -B $TsfBuild -A x64 `
    "-DKOTOHA_FFI_LIB_DIR=$targetRelease" `
    "-DCMAKE_BUILD_TYPE=$Configuration"
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed with exit code $LASTEXITCODE" }
& cmake --build $TsfBuild --config $Configuration --parallel
if ($LASTEXITCODE -ne 0) { throw "cmake build failed with exit code $LASTEXITCODE" }

$tsfDll = Join-Path $TsfBuild "$Configuration\kotoha_tsf.dll"
if (-not (Test-Path $tsfDll)) {
    $tsfDll = Join-Path $TsfBuild 'kotoha_tsf.dll'
}
if (-not (Test-Path $tsfDll)) {
    throw 'kotoha_tsf.dll was not produced'
}

Write-Host "Staging portable distribution in $Dist ..."
Remove-Item -Recurse -Force $Dist -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $Dist | Out-Null
Copy-Item $tsfDll $Dist
Copy-Item $ffiDll $Dist
Copy-Item $cliExe $Dist
Copy-Item $settingsExe $Dist
if ($WithNeural) {
    foreach ($runtimeDll in @('llama.dll', 'ggml.dll', 'ggml-base.dll')) {
        $runtimePath = Join-Path $LlamaLibDir $runtimeDll
        if (Test-Path $runtimePath) {
            Copy-Item $runtimePath $Dist
        }
    }
    Get-ChildItem -LiteralPath $LlamaLibDir -Filter 'ggml-*.dll' -File |
        Where-Object { $_.Name -notin @('ggml.dll', 'ggml-base.dll') } |
        Copy-Item -Destination $Dist -Force
}
Copy-Item (Join-Path $ScriptDir 'install.bat') $Dist
Copy-Item (Join-Path $ScriptDir 'install.ps1') $Dist
Copy-Item (Join-Path $ScriptDir 'uninstall.ps1') $Dist
Copy-Item (Join-Path $ScriptDir 'config.json.example') (Join-Path $Dist 'config.json.example')
Copy-Item (Join-Path $ScriptDir 'INSTALL_WINDOWS.md') (Join-Path $Dist 'INSTALL_WINDOWS.md')

$dict = Join-Path $Root 'data\mozc.kdict'
if (Test-Path -LiteralPath $dict -PathType Leaf) { Copy-Item $dict $Dist }
if ($ModelPath) {
    if (Test-Path -LiteralPath $ModelPath -PathType Container) {
        Get-ChildItem -LiteralPath $ModelPath -Filter '*.gguf' -File | Copy-Item -Destination $Dist -Force
    } elseif ((Test-Path -LiteralPath $ModelPath -PathType Leaf) -and $ModelPath.EndsWith('.gguf', [StringComparison]::OrdinalIgnoreCase)) {
        Copy-Item -LiteralPath $ModelPath -Destination $Dist -Force
    } else { throw "ModelPath must be a GGUF file or directory: $ModelPath" }
} else {
    foreach ($dir in @((Join-Path $Root 'data\models'), (Join-Path $Root 'data'))) {
        if (Test-Path -LiteralPath $dir -PathType Container) {
            Get-ChildItem -LiteralPath $dir -Filter 'kotoha-*.gguf' -File | Copy-Item -Destination $Dist -Force
        }
    }
}

if ($Installer) {
    $command = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    $compiler = if ($command) { $command.Source } else {
        Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'
    }
    if (-not (Test-Path $compiler)) { throw 'Install Inno Setup 6 to build the installer.' }
    & $compiler (Join-Path $ScriptDir 'kotoha.iss')
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed with exit code $LASTEXITCODE" }
}
Write-Host "Done: $Dist"
