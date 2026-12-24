<div align="center">

# ことは

打つそばから変わる、日本語入力。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/dark.png">
  <img src="docs/light.png" width="480" alt="「天気がいいので、」に続けて「こうえん」と打つと、公園、講演、後援などの候補が並び、公園が選ばれている">
</picture>

[ダウンロード](https://github.com/sahenjp/kotoha/releases) ・ [使い方](#使い方) ・ [設定](#設定) ・ [困ったときは](#困ったときは)

</div>

ことは（Kotoha）は、Windows、macOS、Linux で使える日本語入力です。前後の文に合う漢字を選び、打っているそばから変換します。変換はすべてパソコンの中で行うので、入力した文章が外に送られることはありません。

## できること

- **変換キーを押さなくても漢字になります。** そのまま打ち続けて、最後に Enter を押すだけです。
- **候補がいつも見えています。** 一番上が、Enter を押したときに入る言葉です。ほかの言葉にしたいときは Tab で選びます。
- **英語が混ざっても切り替えはいりません。** `kyouhaAPIwotsukau` と打てば「今日はAPIを使う」になります。英単語は大文字で始めてください。
- **選び直した言葉を覚えます。** 次に同じ言葉を打つと、前に選んだほうが先に出ます。
- **確定したあとでも戻せます。** 間違えたら、すぐに Ctrl+Backspace を押してください。使えるかどうかはアプリによります。

## インストール

### Windows

Windows 10（バージョン 1903 以降）と Windows 11 の 64 ビット版で使えます。

1. [Releases](https://github.com/sahenjp/kotoha/releases) から zip をダウンロードして展開します。
2. 中にある `install.cmd` を実行します。
3. Windows キー＋スペースで「Kotoha」に切り替えます。

署名のないアプリなので、実行するときに警告が出ます。開いたままのアプリでは、一度閉じて開き直すと使えます。

### macOS

macOS 13 以降で使えます。Apple シリコンと Intel のどちらの Mac でも動きます。

1. [Releases](https://github.com/sahenjp/kotoha/releases) から `Kotoha-*-macos.pkg` をダウンロードして開きます。
2. 開けないという警告が出たら、「システム設定」の「プライバシーとセキュリティ」を下まで進み、「このまま開く」を押します。Apple の公証を受けていないため、最初だけこの操作が必要です。
3. 画面の案内に沿ってインストールします。
4. メニューバーの入力メニューから「ひらがな（ことは）」を選びます。

入力メニューに出てこないときは、一度ログアウトしてから、「システム設定」の「キーボード」にある「入力ソース」の「編集」で「ことは」を追加してください。

<details>
<summary>アンインストールするには</summary>

「入力ソース」から「ことは」を外し、次を実行します。

```sh
sudo rm -r "/Library/Input Methods/Kotoha.app"
```

設定と覚えた言葉は `~/Library/Application Support/Kotoha` に残ります。

</details>

### Arch Linux

Hyprland と labwc で動作を確認しています。GNOME と KDE Plasma では使えません。

[Releases](https://github.com/sahenjp/kotoha/releases) からパッケージをダウンロードして、次のように入れます。

```sh
sudo pacman -U kotoha-ime-*.pkg.tar.zst
kotoha-ime --replace
```

Fcitx5 が動いていれば終了し、ことはに入れ替わります。ログインしたときから使うには、デスクトップの自動起動に `kotoha-ime` を加え、Fcitx5 を外してください。

<details>
<summary>Fcitx5 に戻すには</summary>

```sh
pkill -x kotoha-ime
fcitx5 -d
```

</details>

## 使い方

半角/全角キーか Ctrl+Space で、日本語入力のオンとオフを切り替えます。Mac では英数キーとかなキー、または入力メニューで切り替えます。

| キー | 動作 |
| --- | --- |
| Enter | 確定する |
| Tab、↓ | 打っている途中の候補から選ぶ |
| Space | 変換する、次の候補へ進む |
| Shift+Space、↑ | 前の候補に戻る |
| 1〜9 | 番号で選ぶ |
| ← → | 前後の文節に移る |
| Shift+← → | 文節の区切りを変える |
| Esc | ひとつ前に戻る |
| Ctrl+Backspace | 直前の確定を取り消す |
| Ctrl+Delete | 選んでいる候補を忘れさせる |
| F6〜F10 | ひらがな、カタカナ、半角カナ、全角英字、半角英字にする |

Mac では、Backspace は delete キー、Delete は fn+delete です。F6〜F10 の代わりに、標準の日本語入力と同じ Control+J、K、;、L、: も使えます。

パスワード欄では動きません。

## 設定

次の場所にテキストファイルを作り、変えたい項目だけを書きます。

- Windows：`%APPDATA%\Kotoha\kotoha.conf`
- macOS：`~/Library/Application Support/Kotoha/kotoha.conf`
- Linux：`~/.config/kotoha/kotoha.conf`

```ini
# 暗い配色にする
Theme = dark

# 候補の文字を大きくする
FontSize = 16

# 打っている途中の候補を出さない
Predict = false
```

Windows ではサインインし直すと、macOS では入力メニューの「設定を反映する」を選ぶと、Linux では `kotoha-ime --replace` を実行すると反映されます。macOS では、同じメニューの「設定ファイルを開く」からも編集できます。すべての項目は[設定の見本](packaging/kotoha.conf)にあります。

## 困ったときは

**候補が出るのが遅い**<br>
設定に `Gpu = false` と書いてみてください。それでも遅ければ `Neural = false` にすると、文脈を見ずに辞書だけで変換するようになり、軽くなります。

**Linux の一部のアプリで入力できない**<br>
X11 で動くアプリでは、環境変数 `XMODIFIERS` に `@im=kotoha` を設定してください。Fcitx5 で使っていた `@im=fcitx` のままでもかまいません。

ほかにおかしなところがあれば、アプリの名前と打った文字を添えて [Issues](https://github.com/sahenjp/kotoha/issues) で教えてください。

## ソースからビルドする

[Mozc](https://github.com/google/mozc) の `src/data/dictionary_oss` と `src/data/rules` にあるファイルを `data/mozc_oss` に、[Releases](https://github.com/sahenjp/kotoha/releases) にある言語モデルを `data/models` に置いてから、次を実行します。

```sh
cd packaging/arch
makepkg -si
```

macOS では、Xcode のコマンドラインツールと CMake、Rust を入れ、[llama.cpp](https://github.com/ggml-org/llama.cpp) のソースを用意して、次を実行します。できたインストーラは `target/macos` に入ります。

```sh
rustup target add aarch64-apple-darwin x86_64-apple-darwin
make -C macos LLAMA=/path/to/llama.cpp
```

## ライセンス

[MIT](LICENSE) です。同梱している辞書などのライセンスは [THIRD_PARTY_NOTICES](data/overlays/THIRD_PARTY_NOTICES.md) にまとめています。
