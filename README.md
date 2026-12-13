# Kotoha

Kotoha is a Japanese input method for **Linux (Fcitx5)** and **Windows (TSF)**.
It combines a Rust conversion engine with C++20 frontends and optional local
GGML models. A compiled dictionary is enough to start typing.

## Type Japanese and English together

Keep typing in romaji when a sentence includes an acronym or a filename.
Here is the reading before kanji conversion.

| Keystrokes | Reading |
| --- | --- |
| `asitanoMTGmadeni,READMEto` | あしたのMTGまでに、READMEと |
| `settei.jsonwonaosimasu.` | settei.jsonをなおします。 |

Kotoha shows a live conversion as you type. The key bindings follow Mozc
conventions. Press **Space** to select or cycle candidates, **Shift+Space**
to go back, and **Enter** to commit.

You can combine Mozc and Sudachi entries in one dictionary. Kotoha uses
local context and conversion history to rank candidates. Privacy guards
skip learning and neural conversion in sensitive fields. Clipboard vocabulary
is off by default.

## Install

- **Linux** · Follow the [Fcitx5 installation guide](packaging/INSTALL.md).
  On Arch Linux, build and install the [package](packaging/arch/PKGBUILD)
  with `cd packaging/arch && makepkg -si`.
- **Windows** · Follow the [TSF build and installation guide](packaging/windows/INSTALL_WINDOWS.md).
  Use `-WithNeural` if you plan to load a model.

Provide a [compiled dictionary](packaging/INSTALL.md#5-provide-a-dictionary)
and select Kotoha in your input method settings.

## Optional local models

| Model | GGUF file | Approximate size | Choose it for |
| --- | --- | ---: | --- |
| Kotoha Lite | `kotoha-lite.gguf` | 30 MB | Lightweight CPU inference |
| Kotoha Standard | `kotoha-standard.gguf` | 170 MB | Higher conversion accuracy |

Open `kotoha-settings`, enable local AI conversion, select the GGUF file,
and restart the input method. Both models run on your device. If the model
cannot load, dictionary conversion stays available.

## Build and test

Use a Rust toolchain supporting edition 2024, a C++20 compiler, and the
llama.cpp and GGML headers and libraries. From the repository root, run

```sh
cargo build --workspace --release
cargo test --workspace --release
```

The platform guides cover building and registering the native frontends.
