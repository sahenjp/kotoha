[CmdletBinding()]
param(
    [switch]$WithNeural,
    [switch]$NoNeural,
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
$Overlay = Join-Path $BuildRoot 'rust-overlay'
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
}

Write-Host 'Preparing an isolated Windows Rust build overlay...'
New-Item -ItemType Directory -Force $Overlay | Out-Null
Remove-Item -Recurse -Force (Join-Path $Overlay 'crates') -ErrorAction SilentlyContinue
Copy-Item (Join-Path $Root 'Cargo.toml') $Overlay -Force
Copy-Item (Join-Path $Root 'Cargo.lock') $Overlay -Force
Copy-Item (Join-Path $Root 'crates') (Join-Path $Overlay 'crates') -Recurse

# The committed build scripts are Linux-first. The overlay (never the source
# checkout) receives the small Windows portability patches needed for CI.
$ffiBuild = Join-Path $Overlay 'crates\kotoha-ffi\build.rs'
@'
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libkotoha_ffi.so");
    }
}
'@ | Set-Content -Encoding UTF8 $ffiBuild

$neuralBuild = Join-Path $Overlay 'crates\kotoha-neural\build.rs'
if ($NoNeural) {
    Copy-Item (Join-Path $ScriptDir 'llama_shim_stub.cpp') `
        (Join-Path $Overlay 'crates\kotoha-neural\csrc\llama_shim_stub.cpp')
    @'
fn main() {
    println!("cargo:rerun-if-changed=csrc/llama_shim.h");
    println!("cargo:rerun-if-changed=csrc/llama_shim_stub.cpp");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("csrc/llama_shim_stub.cpp")
        .compile("kotoha_llama_shim");
}
'@ | Set-Content -Encoding UTF8 $neuralBuild
    $cargoFeatureArgs = @('--no-default-features')
} else {
    $escapedInclude = $LlamaIncludeDir.Replace('\', '/')
    $escapedLib = $LlamaLibDir.Replace('\', '/')
    @"
fn main() {
    println!("cargo:rerun-if-changed=csrc/llama_shim.h");
    println!("cargo:rerun-if-changed=csrc/llama_shim.cpp");
    println!("cargo:rerun-if-env-changed=LLAMA_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=LLAMA_LIB_DIR");
    let include = std::env::var("LLAMA_INCLUDE_DIR").unwrap_or_else(|_| "$escapedInclude".into());
    let lib = std::env::var("LLAMA_LIB_DIR").unwrap_or_else(|_| "$escapedLib".into());
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(include)
        .file("csrc/llama_shim.cpp")
        .compile("kotoha_llama_shim");
    println!("cargo:rustc-link-search=native={}", lib);
    println!("cargo:rustc-link-lib=llama");
    println!("cargo:rustc-link-lib=ggml");
    println!("cargo:rustc-link-lib=ggml-base");
}
"@ | Set-Content -Encoding UTF8 $neuralBuild
    $cargoFeatureArgs = @()
}

$env:LLAMA_INCLUDE_DIR = $LlamaIncludeDir
$env:LLAMA_LIB_DIR = $LlamaLibDir

Write-Host 'Building kotoha_ffi.dll and kotoha-cli.exe...'
$overlayManifest = Join-Path $Overlay 'Cargo.toml'
$cargoArgs = @('build', '--release', '--manifest-path', $overlayManifest,
               '-p', 'kotoha-ffi', '-p', 'kotoha-cli') + $cargoFeatureArgs
& cargo @cargoArgs
if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }

$settingsExe = Join-Path $Overlay 'target\release\kotoha-settings.exe'
if (Test-Path (Join-Path $Root 'crates\kotoha-settings\Cargo.toml')) {
    Write-Host 'Building kotoha-settings.exe...'
    & cargo build --release --manifest-path $overlayManifest -p kotoha-settings @cargoFeatureArgs
    if ($LASTEXITCODE -ne 0) { throw "kotoha-settings build failed with exit code $LASTEXITCODE" }
}

$targetRelease = Join-Path $Overlay 'target\release'
$ffiDll = Join-Path $targetRelease 'kotoha_ffi.dll'
$cliExe = Join-Path $targetRelease 'kotoha-cli.exe'
foreach ($required in @($ffiDll, $cliExe)) {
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
if ($WithNeural) {
    foreach ($runtimeDll in @('llama.dll', 'ggml.dll', 'ggml-base.dll')) {
        $runtimePath = Join-Path $LlamaLibDir $runtimeDll
        if (Test-Path $runtimePath) {
            Copy-Item $runtimePath $Dist
        }
    }
}
if (-not (Test-Path $settingsExe)) {
    $cmakeSettingsExe = Join-Path $TsfBuild "$Configuration\kotoha-settings.exe"
    if (-not (Test-Path $cmakeSettingsExe)) {
        $cmakeSettingsExe = Join-Path $TsfBuild 'kotoha-settings.exe'
    }
    if (Test-Path $cmakeSettingsExe) {
        $settingsExe = $cmakeSettingsExe
    }
}
if (Test-Path $settingsExe) {
    Copy-Item $settingsExe $Dist
} else {
    throw 'kotoha-settings.exe was not produced'
}
Copy-Item (Join-Path $ScriptDir 'install.ps1') $Dist
Copy-Item (Join-Path $ScriptDir 'uninstall.ps1') $Dist
Copy-Item (Join-Path $ScriptDir 'config.json.example') (Join-Path $Dist 'config.json.example')

Write-Host "Done: $Dist"
