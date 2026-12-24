# Kotoha（ことは）

Kotoha は Linux（Wayland）と Windows で動く日本語入力です。打つそばから文全体を変換し、文脈に合う候補を端末内で選びます。入力した内容を外部へ送ることはありません。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/window-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/window-light.png">
  <img src="docs/window-light.png" alt="Kotoha の候補ウィンドウ（入力中の候補、日付変換を含む候補一覧、文節を区切った変換画面）" width="680">
</picture>

左から、入力中の候補、日付表記を含む候補一覧、文節を区切った変換画面です。配色は設定に合わせて、またはシステムの明暗に合わせて切り替わります。

<img src="docs/motion.gif" alt="候補を切り替えるときの選択バーの動き" width="160">

候補を切り替えると、選択位置に合わせて左のバーが動きます。動きを止めたいときは設定でオフにできます。

## 特徴

- **打つそばから変換します**  
  入力が少し止まったところで文全体を変換します。変換が終わった前の文節は、あとの文字を打っている途中で勝手に変わりません。
- **入力中も候補を選べます**  
  打っている言葉の下に、予測や補完の候補が並びます。1 行目が `Enter` で確定される内容で、`Tab` か `↓` を押すと下の候補を選べます。表示しない設定にもできます。
- **文脈に合わせて端末内で選び直します**  
  同音異義語を前後の文脈に合うように選び直します。処理はすべて端末内で完結し、通信は行いません。言語モデルを使わず辞書だけで動かすこともできます。
- **英語混じりの文をそのまま打てます**  
  `kyouhaAPIwotsukau` と打つと「今日はAPIを使う」になります。大文字で始めた単語だけを英字として扱うため、小文字のローマ字が勝手に英語へ変わることはありません。
- **選び直しを覚え、確定の取り消しもできます**  
  一度選んだ候補は記憶し、同じ読みや文脈で先に出ます。間違えて確定した直後でも、`Ctrl+Backspace` で入力中の状態に戻せます。パスワード欄では動作せず、秘匿指定のある入力欄では学習しません。

## 入れ方

対応している環境は次のとおりです。macOS には対応していません。

- **Windows**: Windows 10（1903 以降）および Windows 11（64 ビット版）。Windows 標準の入力欄で動作を確認しています。
- **Linux**: `input-method-v2` に対応した Wayland 環境（Hyprland と labwc で動作確認済み）。GNOME と KDE Plasma には対応していません。X11 アプリには XIM で入力できます。

### Windows

1. [Releases](https://github.com/sahenjp/kotoha/releases) から Windows 版の zip ファイルをダウンロードして展開します。
2. 展開したフォルダーにある `install.cmd` を実行します（コマンドプロンプトで `kotoha-ime.exe --install` を実行しても同じです）。  
   実行ファイルは未署名のため、Windows の保護画面や管理者確認が表示されます。内容を確認したうえで許可して進めてください。
3. `Windows キー + Space` で入力方式を「Kotoha」に切り替え、`半角/全角` キーか `Ctrl+Space` で日本語入力をオンにします。すでに開いていたアプリは、開き直すと使えるようになります。

アンインストールするときは、Windows の「設定」にある「インストールされているアプリ」から Kotoha を削除してください。

### Arch Linux

1. [Releases](https://github.com/sahenjp/kotoha/releases) から Arch Linux 向けのパッケージ（`.pkg.tar.zst`）をダウンロードし、`pacman -U` で入れます（辞書と言語モデルも含まれています）。

   ```sh
   sudo pacman -U kotoha-ime-*.pkg.tar.zst
   ```

   手元でパッケージを作りたい場合は、「[ソースからのビルド](#ソースからのビルド)」を参考に `packaging/arch` からビルドできます。

2. Fcitx5 から切り替えて起動します。

   ```sh
   kotoha-ime --replace
   ```

Linux では Fcitx5 や IBus の上では動かさず、`kotoha-ime` を単体で起動します。`kotoha-ime --replace` は、動いている Fcitx5 を終了して入れ替わります。元の Fcitx5 に戻したいときは次を実行してください。

```sh
pkill -x kotoha-ime; fcitx5 -d
```

ログイン時から Kotoha を使うには、コンポジタの自動起動設定で `fcitx5` の代わりに `kotoha-ime` を起動するように設定します。

## 使い方

よく使うキーは次のとおりです。

| キー | 動作 |
| --- | --- |
| `半角/全角`、`Ctrl+Space` | 日本語入力のオン・オフ |
| `Space`、`変換` | 候補を開く、次の候補へ |
| `Shift+Space`、`↑` | 前の候補へ |
| `PageUp` / `PageDown` | 前のページ / 次のページ |
| `1`〜`9` | 候補を選んで次の文節へ（または確定） |
| `Tab`、`↓` | 入力中の候補を選ぶ |
| `←` / `→` | 文節を移動（先頭・末尾は `Home` / `End`） |
| `Shift+←` / `Shift+→` | 文節を縮める・伸ばす |
| `Enter` | 確定 |
| `Esc` | 一つ前の状態に戻る |
| `F6` / `F7` / `F8` / `F9` / `F10` | ひらがな / カタカナ / 半角カナ / 全角英字 / 半角英字 |
| `Ctrl+Backspace` | 直前の確定を取り消す |
| `Ctrl+Delete` | 選択中の候補の学習を消す |

## 設定

設定ファイルは、既定値から変えたい項目だけを書きます。見本は [packaging/kotoha.conf](packaging/kotoha.conf) にあります。

- **Linux**: `~/.config/kotoha/kotoha.conf`（変更後は `kotoha-ime --replace` で再起動）
- **Windows**: `%APPDATA%\Kotoha\kotoha.conf`（変更後はサインインし直して反映）

設定できる項目は次のとおりです。

| 項目 | 既定値 | 内容 |
| --- | --- | --- |
| `Active` | `false` | 起動した時点で日本語入力をオンにする |
| `Live` | `true` | 入力しながら自動で変換する |
| `Predict` | `true` | 入力中に候補を表示する |
| `Learn` | `true` | 選び直した候補を覚える |
| `Neural` | `true` | 端末内の言語モデルで候補を選び直す |
| `Gpu` | `true` | 言語モデルの計算に GPU を使う |
| `WideSpace` | `false` | `Space` キーで全角スペースを入力する |
| `PageSize` | `9` | 1 ページの候補数（`3`〜`9`） |
| `Theme` | `auto` | 配色（`auto` / `light` / `dark`） |
| `Motion` | `true` | 候補選択のバーを動かす |
| `Font` | 環境の既定 | 候補ウィンドウのフォント（Linux: `Noto Sans CJK JP`、Windows: `Yu Gothic UI`） |
| `FontSize` | `14` | 候補の文字サイズ（px、`10`〜`32`） |

## うまく動かないとき

- **Windows でインストール時に警告が出る**  
  実行ファイルに署名がないため、保護画面が表示されます。内容を確認して実行を許可してください。
- **Windows で開いていたアプリに入力できない**  
  インストール前から起動していたアプリは、開き直すと入力できるようになります。なお、動作確認は Windows 標準の入力欄で行っています。
- **Linux で `input-method-v2` に対応していないと表示される**  
  Hyprland や labwc など `input-method-v2` に対応したコンポジタが必要です。GNOME と KDE Plasma では動きません。
- **Linux で X11 アプリに入力できない**  
  環境変数 `XMODIFIERS` が別の入力メソッドを指していると入力できません。Fcitx5 から切り替えた場合は `@im=fcitx` のままで動きますが、未設定の環境では `XMODIFIERS=@im=kotoha` を設定してアプリを開き直してください。
- **GPU で変換できない、または動作が重い**  
  GPU が使えない環境では自動で CPU や辞書のみの変換に切り替わります。動作が重い場合は設定で `Gpu = false` や `Neural = false` を試してください。

## ソースからのビルド

ビルドには [Mozc](https://github.com/google/mozc) の `src/data/dictionary_oss/` と `src/data/rules/` のファイルが必要です。`data/mozc_oss/` に配置してください。必要に応じて [SudachiDict](https://github.com/WorksApplications/SudachiDict) の `*_lex.csv` を `data/sudachi/` に、[Releases](https://github.com/sahenjp/kotoha/releases) の言語モデル（`kotoha-ultra-90m-v1` の GGUF）を `data/models/` に置きます。

Linux でビルドしてインストールする場合は次を実行します。

```sh
make
sudo make install
```

Arch Linux のパッケージを作成して導入する場合は次を実行します。

```sh
cd packaging/arch
makepkg -si
```

## ライセンス

[MIT ライセンス](LICENSE)です。同梱している辞書データや第三者のコンポーネントのライセンスについては、[data/overlays/THIRD_PARTY_NOTICES.md](data/overlays/THIRD_PARTY_NOTICES.md) と `front/protocols/` 内の各ファイルを参照してください。
