# Kotoha installation

Kotoha runs Japanese conversion locally in Fcitx5 on Arch Linux and CachyOS.
You need a compiled dictionary. You can also use a Kotoha Ultra model
for local GGML inference on a background thread.

- [1. Install the package](#1-install-the-package)
- [2. Build a package yourself](#2-build-a-package-yourself)
- [3. Manual file layout](#3-manual-file-layout)
- [4. Enable Kotoha in Fcitx5](#4-enable-kotoha-in-fcitx5)
- [5. Provide a dictionary](#5-provide-a-dictionary)
- [6. Configure the neural stage](#6-configure-the-neural-stage)
- [7. Migrate Mozkey feedback](#7-migrate-mozkey-feedback)
- [8. Verify the install](#8-verify-the-install)
- [9. Privacy and data locations](#9-privacy-and-data-locations)
- [10. Troubleshooting](#10-troubleshooting)

## 1. Install the package

```sh
sudo pacman -U kotoha-ime-*-x86_64.pkg.tar.zst
fcitx5 -rd
```

`pacman` prints the post-install notes, including a reminder when the package was
built without `data/mozc.kdict`.

## 2. Build a package yourself

The PKGBUILD builds the checkout it lives in, so the package can include the
compiled dictionary at `data/mozc.kdict`:

```sh
cd packaging/arch
makepkg -f          # add -s to install the build dependencies automatically
ls *.pkg.tar.zst
```

Package another checkout by pointing `KOTOHA_SOURCE` at it:

```sh
KOTOHA_SOURCE=/path/to/kotoha makepkg -f
```

Neither `LD_LIBRARY_PATH` nor `RUSTC_WRAPPER` from your shell may influence the
build; the PKGBUILD clears both.

## 3. Manual file layout

The package installs exactly these paths:

| Path | Purpose |
| --- | --- |
| `/usr/bin/kotoha-cli` | dictionary compiler, conversion CLI, and `config` subcommand |
| `/usr/bin/kotoha-settings` | native settings application |
| `/usr/share/applications/kotoha-settings.desktop` | desktop launcher for the settings application |
| `/usr/lib/libkotoha_ffi.so` | C ABI shared library |
| `/usr/lib/fcitx5/kotoha.so` | Fcitx5 addon (resolves `libkotoha_ffi.so` through RPATH) |
| `/usr/share/fcitx5/addon/kotoha.conf` | addon registration |
| `/usr/share/fcitx5/inputmethod/kotoha.conf` | input method entry |
| `/usr/share/kotoha/config.json.example` | documented configuration example |
| `/usr/share/kotoha/mozc.kdict` | compiled dictionary (when built with one) |

Installing by hand means copying those files to those destinations and then
restarting Fcitx5. Do not copy the libraries into a per-user prefix: the addon is
loaded by the system Fcitx5 and looks for its dependency next to itself and in
`/usr/lib`.

## 4. Enable Kotoha in Fcitx5

Either use the GUI:

```sh
fcitx5-configtool
```

and add `Kotoha` from the *Input Method* tab, or edit `~/.config/fcitx5/profile`
while Fcitx5 is **stopped** (`fcitx5-remote -q` then `pkill fcitx5`):

```ini
[Groups/0]
Name=Default
Default Layout=us
DefaultIM=kotoha

[Groups/0/Items/0]
Name=keyboard-us
Layout=

[Groups/0/Items/1]
Name=kotoha
Layout=

[GroupOrder]
0=Default
```

Start Fcitx5 again with `fcitx5 -d`. Switching to Kotoha is then the usual
Fcitx5 trigger key (`Ctrl+Space` by default).

## 5. Provide a dictionary

Kotoha needs a compiled `.kdict`. The lookup order is:

1. `KOTOHA_DICT_PATH`
2. `dict_path` in `~/.config/kotoha/config.json`
3. `~/.local/share/kotoha/mozc.kdict`
4. `/usr/share/kotoha/mozc.kdict`

The compiler reads all inputs directly from one directory. From a Mozc
checkout, gather `dictionary00.txt` through `dictionary09.txt`, `id.def` and
`connection_single_column.txt` from `src/data/dictionary_oss`, plus
`boundary.def` and `segmenter.def` from `src/data/rules`.

```sh
data=/path/to/mozc/src/data
mkdir -p mozc-input
cp "$data"/dictionary_oss/dictionary0[0-9].txt \
   "$data/dictionary_oss/id.def" "$data/dictionary_oss/connection_single_column.txt" \
   "$data/rules/boundary.def" "$data/rules/segmenter.def" mozc-input/
kotoha-cli compile --mozc-dir mozc-input --out mozc.kdict
install -Dm644 mozc.kdict ~/.local/share/kotoha/mozc.kdict
```

To combine Mozc and Sudachi entries in one dictionary, add
`--sudachi-dir /path/to/sudachi` to the compile command. Point it to the
directory containing the Sudachi `*_lex.csv` files.

If no dictionary is found, Kotoha says so once per text field instead of failing
silently: the preedit shows `[Kotoha: mozc.kdict not found]` and your keys keep
going to the application.

## 6. Configure the neural stage

Choose one local model if you want neural conversion.

- **Standard** (`kotoha-ultra-90m-v1-Q8_0.gguf`, ~99 MB) is the default download.
- **Lightweight** (`kotoha-ultra-90m-v1-Q4_K_M.gguf`, ~62 MB) is designed for CPU use.
- **High accuracy** (`kotoha-ultra-310m-v1-s3-Q8_0.gguf`, ~333 MB) prioritizes conversion accuracy.

The installer uses bundled models when available. For automatic downloads,
pass `--lite` or `--no-gpu` on Linux or `--lite` on macOS to get the lightweight
model. Use `--model PATH` to supply a GGUF file or directory.

Save the file in `~/models/` for automatic discovery, or enter its path manually.
The example leaves neural conversion disabled. To start from it without
overwriting existing settings, run

```sh
mkdir -p ~/.config/kotoha
cp -n /usr/share/kotoha/config.json.example ~/.config/kotoha/config.json
```

The native settings application edits the same file:

```sh
kotoha-settings
```

Select the model, enable local AI conversion, and restart Fcitx5 with
`fcitx5 -rd`. For CPU inference, set GPU layers to zero.
Changes are saved atomically; input-method frontends reload live settings within
about half a second, while neural model, GPU layer, and thread settings apply to
newly restarted IME processes. `kotoha-settings --check` prints a compact JSON
sanity report without opening a window.

The same keys can be inspected or changed from scripts with the CLI:

```sh
kotoha-cli config show
kotoha-cli config get max_candidates
kotoha-cli config set max_candidates 7
kotoha-cli config reset
```

```json
{
  "dict_path": "/usr/share/kotoha/mozc.kdict",
  "model_path": "~/models/kotoha-ultra-90m-v1-Q4_K_M.gguf",
  "prompt_format": "auto",
  "ngl": 0,
  "threads": 4,
  "enable_neural": true,
  "enable_clipboard_rag": false,
  "history_db_path": null,
  "composition_style": "live"
}
```

| Key | Meaning |
| --- | --- |
| `dict_path` | compiled dictionary; `null` uses the lookup order above |
| `model_path` | GGUF checkpoint; `null` enables automatic model discovery |
| `prompt_format` | `auto`, `kotoha_zenz`, `kotoha_v1`, or `zenz_v3` |
| `ngl` | `0` selects CPU only, a positive value selects the best available backend for Kotoha Ultra |
| `threads` | CPU threads for inference |
| `enable_neural` | master switch for the neural stage |
| `enable_clipboard_rag` | opt-in, RAM-only clipboard vocabulary (needs `wl-clipboard`) |
| `history_db_path` | history database, `:memory:` to keep it in RAM, `null` = `$XDG_DATA_HOME/kotoha/history.db` |
| `max_candidates` | maximum number of candidates available for cycling (default 9, clamped to 3-18); this is not the page size, because the Fcitx5 candidate window shows up to three at a time |
| `composition_style` | `live` (default) shows in-place live auto-conversion with the full Mozc keymap and hiragana-unit Backspace; `mozc` shows a hiragana preedit. In both styles, the candidate list stays hidden while typing and opens only for explicit selection |

A leading `~` is expanded against `$HOME`. Environment variables override the
file, which is convenient for one-off runs:

```sh
KOTOHA_MODEL_PATH=~/models/kotoha-ultra-90m-v1-Q8_0.gguf fcitx5 -rd
```

Available overrides: `KOTOHA_CONFIG_PATH`, `KOTOHA_DICT_PATH`,
`KOTOHA_MODEL_PATH`, `KOTOHA_NGL`, `KOTOHA_THREADS`, `KOTOHA_HISTORY_DB`,
`KOTOHA_CLIPBOARD_RAG`, `KOTOHA_COMPOSITION_STYLE`.

Set `enable_neural` to `true` before using the model path override.
With `prompt_format` set to `auto`, Kotoha selects the prompt format from the model filename.

The addon loads the GGUF once at startup. After startup, inference runs
asynchronously on a background thread while the lattice supplies the immediate
conversion. The verifier's preview replaces candidate 0 if its request is still
current. Without a usable model, the lattice handles conversion on its own.

## 7. Migrate Mozkey feedback

Mozkey/Mozc learning data lives in `mozkey-ibg` feedback files next to the
profile. Import it so words you already taught the IME keep winning:

```sh
kotoha-cli import-mozkey --input ~/.config/mozkey-ibg/zenz_feedback.tsv --history-db ~/.local/share/kotoha/history.db
```

The history database is a local SQLite file. The lattice boosts the imported
reading and surface pairs alongside corrections made in Kotoha.

## 8. Verify the install

```sh
# The addon resolves its own dependency through RPATH; no LD_LIBRARY_PATH needed.
ldd /usr/lib/fcitx5/kotoha.so | grep kotoha

# The engine reports the dictionary it resolved.
kotoha-cli convert --dict /usr/share/kotoha/mozc.kdict きょう

# Fcitx5 sees the addon after a restart.
fcitx5 -rd && fcitx5-remote -o
```

## 9. Privacy and data locations

Conversion runs locally. The optional AI model name dictionary can fetch a
public catalog from OpenRouter when you enable catalog updates.

- Composition state lives in RAM and dies with the Fcitx5 process.
- History is a SQLite file at `$XDG_DATA_HOME/kotoha/history.db`
  (`~/.local/share/kotoha/history.db`), used only for conversion boosts.
- Password fields, password-manager windows, and credential-looking surrounding
  text are never inspected, never sent to the model, and never recorded.
- The clipboard vocabulary is off by default (`enable_clipboard_rag`), RAM-only,
  and read at most every two seconds through `wl-paste`.

## 10. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `[Kotoha: mozc.kdict not found]` in the preedit | no compiled dictionary; see section 5 |
| `[Kotoha: dictionary failed to load]` | the file exists but is not a valid `.kdict`; recompile it |
| Kotoha missing from `fcitx5-configtool` | `/usr/lib/fcitx5/kotoha.so` not installed, or Fcitx5 not restarted |
| No candidate window while typing | expected: inline live conversion remains visible, and the candidate list opens only in explicit selection, which `Space`/`Henkan`, `Tab`, or `Down` can start |
| Slow addon startup | the addon is loading the GGUF; check the Fcitx5 log |
| No neural preview | check that `enable_neural` is true and an installed or explicitly configured GGUF file is readable |

Keyboard behaviour while composing: inline live conversion stays visible while
typing, and no candidate list appears until `Space`/`Henkan`, `Tab`, or `Down`
starts explicit selection. Press `Space` or `Henkan` to start conversion.
Press `Space` again to move to the next candidate. `Tab` accepts a visible
completion hint. Without a hint, `Tab` starts conversion and subsequent presses
cycle forward. `Shift+Space` cycles backward in selection, `Shift+Tab` cycles
backward, `Up`/`Down` cycle candidates in selection, `PageDown`/`PageUp` move
one page of up to nine candidates, and `1`-`9` pick a candidate on the current
page (clicking works too). With no active composition, `Tab` passes through to
the application.
`Left`/`Right` or `Ctrl+B`/`Ctrl+F` move the caret in
the live preedit and move between segments in selection, `Home`/`End` or
`Ctrl+A`/`Ctrl+E` move the caret to either end of the live preedit,
`Delete`/`Ctrl+D` deletes the character after the caret,
`Shift+Left`/`Shift+Right` or `Ctrl+I`/`Ctrl+O` resize a segment,
`Ctrl+N`/`Ctrl+P` cycle candidates, `Muhenkan` toggles hiragana/katakana,
`F6`-`F10` set the script (`Ctrl+U` = hiragana, `Ctrl+K` = katakana),
`Backspace`/`Ctrl+H` reverts selection to the hiragana preedit or deletes while
typing, `Escape`/`Ctrl+G` returns to the preedit and clears it on the second
press, and `Enter`/`Ctrl+M`/`Ctrl+J` commits. With no active composition,
`Shift+Space` types a fullwidth space (`　`).

Typing `きょう`, `あした`, `きのう`, `いま`, `ことし`, `らいねん`, or `きょねん`
offers local date, time, and Japanese era forms after the ordinary dictionary
candidates. These values are computed locally at input time; no network or model
is involved.

Choosing a candidate with a number key or by clicking applies it immediately. A
one-segment composition commits at once; during segment selection, picking a
candidate moves focus to the next segment when there is one, and commits
automatically after the final segment. Typing printable text while a
conversion is selected still commits that conversion and starts a fresh
composition; in live composition, typing the next printable character after a
sentence-ending `。`, `！`, or `？` does the same unless the key is closing or
continuation punctuation. Turning Kotoha off, switching input methods, or moving
focus away commits the current composition instead of discarding it.
`Zenkaku_Hankaku` is left to Fcitx5's global trigger binding.

Installers use a bundled `mozc.kdict` and GGUF model when available. Otherwise, they download the dictionary and default model from the latest Kotoha release. Use `--no-model` on Linux or macOS, or `-NoModel` on Windows, to skip the automatic model download. Linux `--no-neural` also skips it. Offline downloads warn and can be retried later; a dictionary is required for conversion.
