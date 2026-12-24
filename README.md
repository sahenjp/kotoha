# Kotoha（ことは）

Kotoha は Linux の Wayland と Windows で動く日本語入力です。Linux では Fcitx5 や IBus を使わず、単体で動きます。入力しながら文全体が自動で変換され、変換はすべて端末の中で行われます。

![候補ウィンドウ](docs/window.png)

## できること

- **ライブ変換**：打つそばから漢字かな交じり文になります。一度変換した部分は、打っている途中では変わりません。
- **入力中の候補**：いま打っている文節の候補が下に並びます。1 行目が Enter で確定される内容で、Tab か ↓ でほかの候補を選べます。候補を出さない設定もあります。
- **文脈を読む変換**：辞書の候補を小さな言語モデルが文脈に合わせて選び直します。モデルが使えない環境では辞書だけで動きます。
- **英語混じりの入力**：`kyouhaAPIwotsukau` は「今日はAPIを使う」になります。大文字で始めた単語だけを英字として扱い、小文字のローマ字を英語と決めつけません。
- **確定の取り消し**：確定した直後に Ctrl+Backspace を押すと、入力中の状態に戻ります。
- **選び直しを覚える**：同じ入力や同じ文脈では、前に選んだ候補が先に出ます。確定しただけの文が、ほかの文の変換を変えることはありません。

パスワード欄では動作せず、秘匿指定のある入力欄では学習しません。

## キー操作

| キー | 動作 |
| --- | --- |
| 半角/全角、Ctrl+Space | 日本語入力のオン・オフ |
| Space / 変換 | 候補を開く、次の候補 |
| Shift+Space / ↑ | 前の候補 |
| 1〜9 | 候補を選んで次の文節へ |
| ← → | 文節を移動 |
| Shift+← → | 文節を縮める・伸ばす |
| Enter | 確定 |
| Esc | 一つ前の状態に戻る |
| Tab / ↓ | 入力中の候補を選ぶ |
| F6 / F7 / F8 / F9 / F10 | ひらがな / カタカナ / 半角カナ / 全角英字 / 半角英字 |
| Ctrl+Backspace | 直前の確定を取り消す |
| Ctrl+Delete | 選択中の候補の学習を消す |

設定は `~/.config/kotoha/kotoha.conf` に書きます。項目は [packaging/kotoha.conf](packaging/kotoha.conf) を参照してください。配色は既定でシステムの明暗に合わせます。

## 対応環境

input-method-v2 に対応したコンポジタで動きます。Hyprland と labwc で動作を確認しています。GNOME と KDE Plasma には対応していません。X11 アプリには XIM で入力します。

Windows 版は Windows 10（1903 以降）と Windows 11 の 64 ビット版が対象です。実機での動作はまだ確認していません。

## インストール（Windows）

zip を展開し、`install.cmd` を実行します。Windows キー＋スペースで Kotoha に切り替え、半角/全角キーか Ctrl+Space で日本語入力をオンにしてください。設定ファイルは `%APPDATA%\Kotoha\kotoha.conf` です。

## インストール（Arch Linux）

`data/` に辞書データ、`data/models/` にモデルを用意します。

```sh
cd packaging/arch
makepkg -si
kotoha-ime --replace
```

`--replace` は、動いている Fcitx5 を終了して入れ替わります。ログイン時に起動するには、コンポジタの自動起動に `kotoha-ime` を加え、Fcitx5 の起動を外してください。0.x で選び直した候補は、次のコマンドで引き継げます。

```sh
/usr/lib/kotoha/import-history
```

### 必要なデータ

| 場所 | 内容 |
| --- | --- |
| `data/mozc_oss/` | [Mozc](https://github.com/google/mozc) の `src/data/dictionary_oss/` と `src/data/rules/` のファイル |
| `data/sudachi/` | [SudachiDict](https://github.com/WorksApplications/SudachiDict) の `*_lex.csv`（任意） |
| `data/models/` | [kotoha-ultra-90m-v1](https://github.com/sahenjp/kotoha/releases) の GGUF（任意） |

## 開発

```sh
make            # 入力メソッド、エンジン、辞書
make test       # 単体テストとキー操作のテスト
make -C windows # Windows 版の zip（llvm-mingw と llama.cpp の Windows 版が必要）
make e2e        # 独立した画面で動かす通しテスト（labwc が必要）
```

| ディレクトリ | 言語 | 役割 |
| --- | --- | --- |
| `front/` | C | Wayland と XIM の入力メソッド本体 |
| `windows/` | C | Windows の常駐プログラム、インストーラー |
| `windows/tip/` | C | 各アプリに読み込まれる入力 DLL（TSF） |
| `panel/` | C | 候補ウィンドウ |
| `engine/` | Rust | ローマ字、辞書、変換、学習、入力の状態管理 |
| `engine/asm/` | アセンブリ | 変換の最短経路計算（AVX2） |
| `engine/csrc/` | C | 言語モデルの呼び出し |

## ライセンス

MIT ライセンスです。辞書データと同梱した第三者のコードについては [data/overlays/THIRD_PARTY_NOTICES.md](data/overlays/THIRD_PARTY_NOTICES.md) と `front/protocols/` の各ファイルを参照してください。
