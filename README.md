# Kotoha

Kotoha は Linux（Fcitx5）、Windows（TSF）、macOS（InputMethodKit）に対応した日本語入力システムです。変換エンジンは Rust、Linux と Windows の入力機能との連携部分は C++20 で実装しています。macOS 版は同梱のソースコードを macOS 上でビルドします。コンパイル済みの辞書があれば入力を始められます。端末上で動く GGML モデルも利用できます。

## 日本語の文に英単語を入力する

英単語や略語を含む文も、ローマ字で続けて入力できます。右の列は漢字に変換する前の読みです。

| キー入力 | 読み |
| --- | --- |
| `kyouhaAPIwotsukau` | きょうはAPIをつかう |
| `gitdePRwodasu` | gitでPRをだす |

入力すると変換結果がその場に表示されます。キー操作は Mozc と共通です。**スペース**で候補を選び、もう一度押すと次の候補に進みます。**Shift＋スペース**で前の候補に戻り、**Enter** で確定します。

Linux（Fcitx5）では、入力中に「Tab」と一緒に続きの候補が表示されます。**Tab** でその候補を選び、**Enter** で確定します。確定前に **Esc** を押すと、補完前の入力に戻ります。候補の選択中は **Tab** で次の候補に進みます。入力中に続きの候補がないときは、アプリの **Tab** 操作が使えます。

Mozc と Sudachi の見出し語を一つの辞書にまとめられます。Kotoha は前後の文脈と変換履歴を使って候補を並べます。機密情報を扱う入力欄では、学習とモデルによる変換を停止します。クリップボードの語句を候補に使う機能は初期設定では無効です。

## インストール

- **Linux** は [packaging/linux/install.sh](packaging/linux/install.sh) でインストールし、[packaging/linux/uninstall.sh](packaging/linux/uninstall.sh) で削除します。Arch Linux と CachyOS では [packaging/arch/PKGBUILD](packaging/arch/PKGBUILD) のあるディレクトリで `makepkg -si` を実行できます。（[Fcitx5 導入ガイド](packaging/INSTALL.md)）
- **Windows** はビルド後に [packaging/windows/install.bat](packaging/windows/install.bat) または [packaging/windows/install.ps1](packaging/windows/install.ps1) で登録します。インストーラーの作成には [packaging/windows/kotoha.iss](packaging/windows/kotoha.iss) を使います。モデルを使う場合はビルド時に `-WithNeural` を指定します。（[Windows 導入ガイド](packaging/windows/INSTALL_WINDOWS.md)）
- **macOS** は [packaging/macos/build-macos.sh](packaging/macos/build-macos.sh) でビルドし、[packaging/macos/install.sh](packaging/macos/install.sh) でインストールします。削除には [packaging/macos/uninstall.sh](packaging/macos/uninstall.sh) を使います。（[frontends/macos/](frontends/macos/)）

[辞書の配置手順](packaging/INSTALL.md#5-provide-a-dictionary)に従ってコンパイル済みの辞書を用意し、OS の入力設定で Kotoha を選んでください。

## ローカルモデル（任意）

| モデル | GGUF ファイル | サイズの目安 | 用途 |
| --- | --- | ---: | --- |
| 標準 | `kotoha-ultra-90m-v1-Q8_0.gguf` | 約 99 MB | 通常の変換 |
| 軽量 | `kotoha-ultra-90m-v1-Q4_K_M.gguf` | 約 62 MB | CPU の負荷を抑えたいとき |
| 高精度 | `kotoha-ultra-310m-v1-s3-Q8_0.gguf` | 約 333 MB | 変換精度を重視するとき |

インストーラーがモデルを自動でダウンロードする場合は、標準モデルを取得します。軽量モデルを取得するには Linux・macOS で `--lite`、Windows で `-Lite` を指定してください。手元のモデルは Linux・macOS の `--model PATH` または Windows の `-ModelPath PATH` で指定できます。

`kotoha-settings` でローカル AI 変換を有効にし、入力メソッドを再起動してください。モデルは自動検出され、任意の場所にあるファイルも選択できます。いずれのモデルも端末上で動作します。モデルを読み込めない場合も辞書による変換は使えます。

## ビルドとテスト

エディション 2024 に対応した Rust ツールチェーン、C++20 コンパイラ、llama.cpp と GGML のヘッダーとライブラリを用意し、リポジトリのルートで次のコマンドを実行してください。

```sh
cargo build --workspace --release
cargo test --workspace --release
```

各 OS の入力機能と連携するためのビルド方法と登録手順は、上の「インストール」を参照してください。

## ライセンス

MIT ライセンスです。詳細は [LICENSE](LICENSE) を参照してください。


Installers use a bundled `mozc.kdict` and GGUF model when available. Otherwise, they download the dictionary and default model from the latest Kotoha release. Use `--no-model` on Linux or macOS, or `-NoModel` on Windows, to skip the automatic model download. Linux `--no-neural` also skips it. Offline downloads warn and can be retried later; a dictionary is required for conversion.
