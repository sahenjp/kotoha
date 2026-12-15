# Kotoha for Windows

Kotoha for Windows is a native Text Services Framework (TSF) Japanese input method. The frontend is a small Win32/C++ DLL that uses the Kotoha Rust engine through `kotoha_ffi.dll`; it does not use Electron, WebView2, or a .NET runtime.

## Requirements

- Windows 10 or Windows 11, 64-bit
- Visual Studio 2022 Build Tools with the C++ workload and Windows SDK
- Rust stable with the `x86_64-pc-windows-msvc` target
- CMake 3.24 or newer
- Administrator rights for installation, because TSF registration is system-wide

## Build

The default build is the lightweight pure Rust-Mozc configuration. It does not need llama.cpp and cannot load a neural model:

```powershell
pwsh packaging\windows\build-windows.ps1 -NoNeural
```

The script creates:

```text
dist\kotoha-windows-x64\
  kotoha_tsf.dll
  kotoha_ffi.dll
  kotoha-cli.exe
  kotoha-settings.exe
  install.bat
  install.ps1
  uninstall.ps1
  config.json.example
  INSTALL_WINDOWS.md
```

`kotoha-settings.exe` is the native settings application. It edits `%APPDATA%\kotoha\config.json`, shows whether configured dictionaries and GGUF models were found, includes an interactive romaji conversion sandbox, and can run a headless sanity check with `kotoha-settings.exe --check`. Saving is atomic; the TSF frontend reloads live settings within about half a second, while neural model, GPU layer, and thread settings apply after restarting the IME process or signing in again.

### Neural verifier build

Build or obtain llama.cpp for Windows first. Then pass its include and library directories:

```powershell
$env:LLAMA_INCLUDE_DIR = 'C:\path\to\llama.cpp\include'
$env:LLAMA_LIB_DIR = 'C:\path\to\llama.cpp\build\bin\Release'
pwsh packaging\windows\build-windows.ps1 -WithNeural
```

The library directory must contain the Windows `llama`, `ggml`, and `ggml-base` link libraries. The build script copies those runtime DLLs and any optional `ggml-*.dll` backend libraries it finds; any other runtime dependencies must be copied next to `kotoha_ffi.dll` in the final install directory.

## Install

Open an elevated PowerShell prompt in the portable folder and run:

```powershell
.\install.ps1
```

The installer copies the DLLs, CLI, and uninstall script to `%LOCALAPPDATA%\kotoha`, creates `%APPDATA%\kotoha\config.json` when it does not exist, records the dictionary and model paths there when `-InstallDir` is not the default root, and registers `kotoha_tsf.dll` with `regsvr32`. It writes configuration as UTF-8 without a byte-order mark, and no per-user `KOTOHA_CONFIG_PATH` or `KOTOHA_DICT_PATH` variables are required because the standard Windows install and configuration roots are discovered directly. Sign out and sign in again, or restart the applications in which you want to use Kotoha.

Then open Windows Settings → Time & language → Language & region → Japanese → Keyboards and add **Kotoha**. Depending on the Windows version, newly registered TSF profiles can also appear automatically after sign-in.

## Dictionary and model

Kotoha needs a compiled `mozc.kdict`. Compile one with `kotoha-cli.exe` or copy an existing dictionary to:

```text
%LOCALAPPDATA%\kotoha\mozc.kdict
```

For a neural build, choose one of these optional models.

- **Standard** (`kotoha-ultra-90m-v1-Q8_0.gguf`, ~99 MB) is the default download.
- **Lightweight** (`kotoha-ultra-90m-v1-Q4_K_M.gguf`, ~62 MB) is designed for CPU use.
- **High accuracy** (`kotoha-ultra-310m-v1-s3-Q8_0.gguf`, ~333 MB) prioritizes conversion accuracy.

`install.ps1` uses bundled models when available. If no model is installed,
use `-Lite` to download the lightweight model or `-NoModel` to skip the model
download. Use `-ModelPath PATH` to supply a GGUF file or directory.
The installer downloads a missing `mozc.kdict` from the latest release.

The shipped configuration leaves `dict_path` as `null` so the standard install root is discovered automatically. The dictionary path can be changed in `%APPDATA%\kotoha\config.json` with `kotoha-settings.exe` or `kotoha-cli.exe config set dict_path <path>`. For a `-WithNeural` build, set `enable_neural` to `true`. Leave `model_path` as `null` to discover an installed model automatically, or set it to the full path of a GGUF file. Set `enable_neural` to `false` for lattice-only conversion. Scriptable configuration examples:

```powershell
.\kotoha-cli.exe config show
.\kotoha-cli.exe config set enable_neural false
.\kotoha-cli.exe config set max_candidates 7
```

## Use

Kotoha follows the Mozc-style keymap:

- printable keys compose Japanese text
- `Space` or `Henkan` converts and cycles candidates
- `Shift+Space` cycles backward while selecting and types a fullwidth space in direct mode
- `1`–`9` select candidates on the current page; clicking a candidate works too
- `Up`/`Down` cycle candidates; `PageUp`/`PageDown` move by pages
- `Left`/`Right` move the preedit caret while typing and move segments while selecting
- `Shift+Left`/`Shift+Right` resize segments
- `F6`–`F10` select hiragana, katakana, half-width kana, full-width alphanumeric, and half-width alphanumeric forms
- `Enter` commits, `Escape` reverts or clears, and `Backspace` edits the live preedit
- while composing, the usual Mozc `Ctrl+N/P/F/B/A/E/D/H/G/M/J/U/K/I/O` shortcuts are available

## Uninstall

From an elevated PowerShell prompt in the portable folder or the installed copy:

```powershell
.\uninstall.ps1
```

Configuration, history, GGUF models and user-defined environment variables are preserved by default. To remove `%APPDATA%\kotoha` and the default history database in `%LOCALAPPDATA%\kotoha`, use `.\uninstall.ps1 -RemoveUserData`. For a custom installation, pass the same `-InstallDir` used during installation.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Kotoha does not appear in Windows Settings | confirm `regsvr32` completed successfully, then sign out and sign in again |
| The IME types romaji without conversion | `%LOCALAPPDATA%\kotoha\mozc.kdict` is missing or invalid |
| No neural preview | confirm that the build was made with `-WithNeural`, the llama runtime DLLs are next to `kotoha_ffi.dll`, and an installed or explicitly configured model is readable |
| Candidate window does not follow the caret | the application may not implement the optional TSF caret rectangle interface; input still works |
| Password fields behave normally | this is intentional: Kotoha disables composition and does not inspect surrounding text in password or PIN fields |

For registration diagnostics, run `regsvr32` without `/s` against `%LOCALAPPDATA%\kotoha\kotoha_tsf.dll` and read the displayed error.
