"""Production Modal L4 3-stage Kotoha-LFM2-350M trainer + chunked download.

This module is the Volume-FREE (no Modal persistent storage) counterpart of
``train_kotoha.py``: it runs the full 3-stage curriculum on a Modal L4 and
streams the quantized GGUF artifacts straight back to local disk via
``.remote_gen()`` in 8-16 MB chunks, verifying SHA-256 checksums on arrival.

Pipeline (preset ``proto_400k``):

* Stage 1 -- 380,000 streamed ``Miwa-Keita/zenz-v2.5-dataset`` rows
  (~75% ``train_llm-jp-corpus-v3.jsonl`` + ~25% ``train_wikipedia.jsonl``,
  balanced ``with_ctx``/``no_ctx``) + 20,000 synthetic mixed EN/JP
  developer/code-mix pairs, full-parameter BF16, LR 5e-5 -> 5e-6 cosine,
  effective batch 128.
* Stage 2 -- 40,000 rich multi-turn history retention / 1:1
  negative-interference / ``<app:code|chat|mail>`` register contrast /
  clipboard ``<rag:...>`` proper-noun injection records + 20,000 Stage 1
  replay (total 60,000), LR 2e-5 -> 2e-6.
* Stage 3 -- REAL Mozc lattice hard-negative SimPO pairs (harvested locally
  by ``harvest_hard_negatives.py``), length-normalized SimPO
  (``beta=2.0, gamma=0.5``) + ``0.15 * NLL(chosen)`` SFT anchor,
  LR 5e-6 -> 5e-7, effective batch 32.

Zero benchmark contamination: every AJIMEE-Bench item and every
``kotoha_hard.json`` item is loaded LOCALLY, normalized, and passed into the
Modal container as a banned-string set; every streamed/synthetic row whose
input or output overlaps a banned string is dropped before training.

Preset ``proto_300k`` is the budget-safe L4 variant: 240k streamed + 10k
code-mix rows at ``max_seq_len=192`` with activation checkpointing OFF
(full-parameter BF16 needs ~6 GiB for ``batch=16``, so the ~35% checkpointing
slowdown buys nothing), effective batch 64, and soft per-stage time caps
(27 / 5 / 5 min). A stage that overruns its cap flushes its pending gradients,
logs once, and returns normally, so Stage 2, Stage 3, the GGUF export and the
``.remote_gen()`` artifact stream always complete inside a ``$0.69`` credit.

The trainer uses the Kotoha v1 tag layout with katakana input readings and
hiragana RAG keys. Tokenization follows the LFM2 contract --
prompt with ``add_special_tokens=True`` (BOS ``<|startoftext|>`` = 1), target
with ``add_special_tokens=False`` + one ``tokenizer.eos_token_id``
(``<|end_of_text|>`` = 2), prompt positions masked with ``-100`` in labels.

Local usage::

    # 1. Harvest REAL Mozc hard negatives (local CPU, no Modal):
    python ml/train/harvest_hard_negatives.py --n-rows 30000

    # 2. Train on Modal and stream the GGUFs back:
    python ml/train/modal_train_kotoha.py --preset proto_400k \
        --hard-negatives data/stage3_hard_negatives.jsonl.gz

    # Validate the plan without installing modal or touching the network:
    python ml/train/modal_train_kotoha.py --preset smoke --dry-run
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import unicodedata
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

try:
    from train.dataset_builder import format_kotoha_prompt, parse_kotoha_prompt
except ImportError:  # running as a script from ml/train/
    from dataset_builder import (  # type: ignore[no-redef]
        format_kotoha_prompt,
        parse_kotoha_prompt,
    )

__all__ = [
    "BASE_MODEL",
    "PRESETS",
    "CHUNK_SIZE",
    "MAX_SEQ_LEN",
    "LENGTH_BUCKET_SIZE",
    "hira_to_kata",
    "normalize_text",
    "resolve_ajimee_path",
    "build_contamination_set",
    "is_contaminated",
    "build_code_mix_records",
    "build_stage2_synthetic",
    "build_stage3_records",
    "encode_sft_example",
    "truncate_sft_example",
    "build_length_bucketed_micro_batches",
    "build_length_bucketed_pair_batches",
    "cosine_lr_lambda",
    "consume_artifact_stream",
    "load_stage3_pairs",
    "main",
]

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

BASE_MODEL = "LiquidAI/LFM2-350M"
DATASET_REPO = "Miwa-Keita/zenz-v2.5-dataset"
CORPUS_FILE = "train_llm-jp-corpus-v3.jsonl"
WIKI_FILE = "train_wikipedia.jsonl"
HF_RESOLVE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{file}"
_HIRA_TO_KATA = {code: code + 0x60 for code in range(0x3041, 0x3097)}
#: Iteration marks sit outside U+3041..U+3096 but shift the same +0x60 way in
#: ``kotoha_core::romaji::hira_to_kata`` (ゝ -> ヽ, ゞ -> ヾ).
_HIRA_TO_KATA |= {ord("ゝ"): ord("ヽ"), ord("ゞ"): ord("ヾ")}
_KATA_TO_HIRA = {kata: hira for hira, kata in _HIRA_TO_KATA.items()}

#: Chunk size for the ``.remote_gen()`` artifact stream (16 MB, in [8, 16] MB).
CHUNK_SIZE = 16 * 1024 * 1024

#: Hard cap on a training sequence (left context is trimmed, completion is kept).
#: ``batch=64`` * ``64,400``-token vocabulary logits needed >22 GB at 512 tokens;
#: 256 tokens with micro-batch 16 fits comfortably under 6 GB on an L4.
MAX_SEQ_LEN = 256

#: Rows per length-bucketing group; sorting inside a group removes padding waste
#: without needing a full-dataset sort of 400k examples.
LENGTH_BUCKET_SIZE = 2048

ML_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ML_ROOT.parent
HARD_SUITE_PATH = ML_ROOT / "datasets" / "kotoha_hard.json"
DEFAULT_OUT_DIR = str(REPO_ROOT / "data" / "models")

LLAMA_CPP_GIT = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_DIR = "/opt/llama.cpp"
LLAMA_CPP_BIN = f"{LLAMA_CPP_DIR}/build/bin"

#: Per-hour price of a Modal L4, used for the post-run cost estimate.
L4_USD_PER_HOUR = 0.80

# --------------------------------------------------------------------------
# Zero benchmark contamination
# --------------------------------------------------------------------------


def hira_to_kata(text: str) -> str:
    """Convert hiragana (U+3041..U+3096 plus ゝ/ゞ) to katakana.

    Shift first, then NFC: a combining voiced mark attached to hiragana that has
    no precomposed form (``わ`` + U+3099) only folds once it sits on katakana
    (``ワ`` + U+3099 -> ``ヷ``), which is exactly what
    ``kotoha_core::romaji::hira_to_kata`` does by composing the mark after its
    shift.
    """
    return unicodedata.normalize("NFC", text.translate(_HIRA_TO_KATA))


def normalize_text(text: str) -> str:
    """Canonical normalization for contamination comparison (NFKC + strip)."""
    return unicodedata.normalize("NFKC", text).strip()


def resolve_ajimee_path(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    """Locate the AJIMEE-Bench items file (explicit > env > repo default)."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    env_path = os.environ.get("AJIMEE_BENCH_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.append(REPO_ROOT / "data" / "ajimee_bench" / "evaluation_items.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _read_json(path: str | Path) -> Any:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        return json.load(handle)


def _read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_contamination_set(
    ajimee_path: str | Path | None = None,
    hard_path: str | Path | None = None,
    *,
    require_ajimee: bool = False,
) -> frozenset[str]:
    """Every normalized benchmark string that training rows must never match.

    Collects, for each AJIMEE-Bench item, its ``input``, every
    ``expected_output`` variant and the full ``original_text``; for each
    ``kotoha_hard`` item, its ``input``, every ``expected_output``, every
    history ``surface`` and the ``context_text``. All strings are passed
    through :func:`normalize_text` so that streamed rows are compared
    canonically.
    """
    banned: set[str] = set()

    if ajimee_path is not None:
        ajimee: Path | None = Path(ajimee_path).expanduser()
    else:
        ajimee = resolve_ajimee_path()
    if ajimee is not None and ajimee.is_file():
        for item in _read_json(ajimee):
            for text in (
                item.get("input"),
                item.get("original_text"),
                item.get("context_text"),
                *(item.get("expected_output") or []),
            ):
                if text:
                    banned.add(normalize_text(str(text)))
    elif require_ajimee:
        raise FileNotFoundError(
            "AJIMEE-Bench items not found (needed for zero contamination). "
            "Pass --ajimee-path or set AJIMEE_BENCH_PATH."
        )

    hard = Path(hard_path).expanduser() if hard_path is not None else HARD_SUITE_PATH
    if hard.is_file():
        for item in _read_json(hard):
            texts = [item.get("input"), item.get("context_text")]
            texts.extend(item.get("expected_output") or [])
            for pair in item.get("history") or []:
                if isinstance(pair, dict):
                    texts.append(pair.get("surface"))
            for text in texts:
                if text:
                    banned.add(normalize_text(str(text)))
    elif hard_path is not None:
        raise FileNotFoundError(f"kotoha_hard suite not found: {hard}")

    return frozenset(banned)


def is_contaminated(input_text: str, output_text: str, banned: frozenset[str]) -> bool:
    """True when the row's input OR output exactly overlaps a benchmark item."""
    if input_text:
        reading = normalize_text(input_text)
        if (
            reading in banned
            or hira_to_kata(reading) in banned
            or reading.translate(_KATA_TO_HIRA) in banned
        ):
            return True
    if output_text and normalize_text(output_text) in banned:
        return True
    return False


# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------


PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "description": (
            "~3 min / ~$0.04 end-to-end proof: HF streaming + 3-stage BF16 "
            "training + GGUF Q4_K_M/Q8_0 export + chunked download"
        ),
        "timeout": 1200,
        "stage1_streamed": 3000,
        "stage1_code_mix": 0,
        "stage1_corpus_mix": 0.75,
        "stage1_lr_start": 5e-5,
        "stage1_lr_end": 5e-6,
        "stage1_batch": 16,
        "stage1_grad_accum": 8,
        "stage2_count": 600,
        "stage2_replay": 0,
        "stage2_lr_start": 2e-5,
        "stage2_lr_end": 2e-6,
        "stage2_batch": 16,
        "stage2_grad_accum": 8,
        "stage3_rows": 300,
        "stage3_lr_start": 5e-6,
        "stage3_lr_end": 5e-7,
        "stage3_batch": 4,
        "stage3_grad_accum": 8,
        "warmup_ratio": 0.03,
        "simpo_beta": 2.0,
        "simpo_gamma": 0.5,
        "simpo_sft_anchor": 0.15,
        "seed": 3407,
    },
    "proto_300k": {
        "description": (
            "~35-40 min / ~$0.48-$0.55 budget-safe prototype tuned from the "
            "100.7 rows/s L4 smoke benchmark: 240k streamed + 10k code-mix "
            "stage 1 (effective batch 64, ~3.9k steps), 24k+12k stage 2, 6k "
            "real Mozc SimPO stage 3; activation checkpointing OFF (22 GiB L4 "
            "holds batch 16 x 192 tokens in ~6 GiB and runs ~35% faster)"
        ),
        "timeout": 2700,
        "max_seq_len": 192,
        "use_grad_checkpointing": False,
        "stage1_streamed": 240_000,
        "stage1_code_mix": 10_000,
        "stage1_corpus_mix": 0.75,
        "stage1_lr_start": 2e-4,
        "stage1_lr_end": 1e-5,
        "stage1_batch": 16,
        "stage1_grad_accum": 4,
        "stage1_time_cap": 1620,
        "stage2_count": 24_000,
        "stage2_replay": 12_000,
        "stage2_lr_start": 5e-5,
        "stage2_lr_end": 5e-6,
        "stage2_batch": 16,
        "stage2_grad_accum": 4,
        "stage2_time_cap": 300,
        "stage3_rows": 6_000,
        "stage3_lr_start": 1e-5,
        "stage3_lr_end": 1e-6,
        "stage3_batch": 8,
        "stage3_grad_accum": 4,
        "stage3_time_cap": 300,
        "warmup_ratio": 0.03,
        "simpo_beta": 2.0,
        "simpo_gamma": 0.5,
        "simpo_sft_anchor": 0.15,
        "seed": 3407,
    },
    "proto_400k": {
        "description": (
            "~40-65 min / ~$0.55-$0.95 production prototype: 380k streamed "
            "+ 20k code-mix stage 1, 60k stage 2, 15-20k real Mozc SimPO stage 3"
        ),
        "timeout": 5400,
        "stage1_streamed": 380_000,
        "stage1_code_mix": 20_000,
        "stage1_corpus_mix": 0.75,
        "stage1_lr_start": 5e-5,
        "stage1_lr_end": 5e-6,
        "stage1_batch": 16,
        "stage1_grad_accum": 8,
        "stage2_count": 40_000,
        "stage2_replay": 20_000,
        "stage2_lr_start": 2e-5,
        "stage2_lr_end": 2e-6,
        "stage2_batch": 16,
        "stage2_grad_accum": 8,
        "stage3_rows": 18_000,
        "stage3_lr_start": 5e-6,
        "stage3_lr_end": 5e-7,
        "stage3_batch": 4,
        "stage3_grad_accum": 8,
        "warmup_ratio": 0.03,
        "simpo_beta": 2.0,
        "simpo_gamma": 0.5,
        "simpo_sft_anchor": 0.15,
        "seed": 3407,
    },
}

_REQUIRED_PRESET_KEYS = (
    "timeout", "stage1_streamed", "stage1_code_mix", "stage1_corpus_mix",
    "stage1_lr_start", "stage1_lr_end", "stage1_batch", "stage1_grad_accum",
    "stage2_count", "stage2_replay", "stage2_lr_start", "stage2_lr_end",
    "stage2_batch", "stage2_grad_accum", "stage3_rows", "stage3_lr_start",
    "stage3_lr_end", "stage3_batch", "stage3_grad_accum", "warmup_ratio",
    "simpo_beta", "simpo_gamma", "simpo_sft_anchor", "seed",
)

# Presets may also carry ``max_seq_len`` and ``use_grad_checkpointing``
# (VRAM/speed trade-off) plus ``stage{1,2,3}_time_cap``, the soft per-stage
# wall-clock budget in seconds. A stage that overruns its cap stops cleanly
# with the weights it has instead of discarding the run.


# --------------------------------------------------------------------------
# Synthetic data generators (pure, seed-deterministic, contamination-filtered)
# --------------------------------------------------------------------------

#: (reading, kanji spelling) name pairs for retention.
NAME_POOL: list[tuple[str, str]] = [
    ("かなえ", "佳苗"), ("わたなべ", "渡邊"), ("あらい", "荒井"),
    ("きくち", "菊池"), ("ひろし", "寛"), ("さとみ", "里美"),
    ("たけし", "武"), ("ゆみ", "弓美"), ("かおる", "薫"),
    ("まこと", "誠"), ("はるき", "晴樹"), ("あきら", "明"),
    ("よしこ", "佳子"), ("せいじ", "誠二"), ("みほ", "美穂"),
    ("りょうすけ", "涼介"),
]

#: (reading suffix, target suffix) follow-up frames around a corrected name.
RETENTION_FRAMES: list[tuple[str, str]] = [
    ("さんにれんらくする", "さんに連絡する"),
    ("さんにはいしゃをたのむ", "さんに配車を頼む"),
    ("さまへおれいもうしあげます", "様へお礼申し上げます"),
    ("にけんしゅうのあんないをだす", "に研修の案内を出す"),
    ("とのかいぎをとりまとめる", "との会議を取りまとめる"),
    ("がプロジェクトをひきいる", "がプロジェクトを率いる"),
    ("へのしんせいしょをていしゅつ", "への申請書を提出"),
    ("さんとでんわではなした", "さんと電話で話した"),
]

#: Negative-interference entries: a corrected name in history must NOT hijack
#: a later generic homophone. Each entry lists inflected verb stems
#: (〜る / 〜ます / 〜て) whose kanji spelling differs from the name.
INTERFERENCE_POOL: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("カナエ", "佳苗", [
        ("ゆめをかなえる", "夢を叶える"),
        ("ゆめをかなえます", "夢を叶えます"),
        ("ゆめをかなえて", "夢を叶えて"),
    ]),
    ("アライ", "荒井", [
        ("ふくをあらい", "服を洗い"),
        ("ふくをあらいます", "服を洗います"),
        ("ふくをあらって", "服を洗って"),
    ]),
    ("キコウ", "気孔", [
        ("きこうにはいぞんしない", "機構に依存しない"),
        ("きこうをかいぜんする", "機構を改善する"),
        ("きこうにそってうごく", "機構に沿って動く"),
    ]),
    ("ホンブ", "本部", [
        ("ほんをよむ", "本を読む"),
        ("ほんをよみます", "本を読みます"),
        ("ほんをよんで", "本を読んで"),
    ]),
    ("セイサン", "精算", [
        ("ぶひんをせいさんする", "部品を生産する"),
    ]),
    ("カンリ", "管理", [
        ("けいやくのかんりょう", "契約の完了"),
    ]),
]

#: <app:...> register contrast sentences: (reading, target) per domain.
REGISTER_POOL: dict[str, list[tuple[str, str]]] = {
    "code": [
        ("ぎっとでこみっとする", "gitでコミットする"),
        ("ぷるりくえすとをなげる", "プルリクエストを投げる"),
        ("でばっぐろぐをはる", "デバッグログをはる"),
        ("かんきょうへんすうをよみこむ", "環境変数を読み込む"),
        ("てすとがしっぱいした", "テストが失敗した"),
        ("りりーすぶらんちをきる", "リリースブランチを切る"),
        ("まーじをかいしょうする", "マージを解消する"),
        ("びるどがとおった", "ビルドが通った"),
    ],
    "chat": [
        ("あとでれんらくするね", "あとで連絡するね"),
        ("それでいーじゃん", "それでいいじゃん"),
        ("ありがとー！たすかった", "ありがとう！助かった"),
        ("ごめん、まちがえておくった", "ごめん、間違えて送った"),
        ("それなー、わかる", "それなー、分かる"),
    ],
    "mail": [
        ("いつもおせわになっております", "いつもお世話になっております"),
        ("ごへんとういたします", "ご返答いたします"),
        ("よろしくおねがいいたします", "よろしくお願いいたします"),
        ("なお、けんめいはへんこうしました", "なお、件名は変更しました"),
        ("まちがいがございましたらおしらせください", "間違いがございましたらお知らせください"),
    ],
}

#: Clipboard entities: (RAG reading, RAG surface, prompt reading, target).
RAG_PROPER_NOUN_POOL: list[tuple[str, str, str, str]] = [
    ("ネクストビット", "ネクストビット", "ネクストビットをさんしょうする", "ネクストビットを参照する"),
    ("アビーム", "アビーム", "アビームにれんらくした", "アビームに連絡した"),
    ("リベロソウケン", "リベロ総研", "リベロそうけんにきいた", "リベロ総研に聞いた"),
    ("カルテ", "KARTE", "プレイドのカルテをみた", "プレイドのKARTEを見た"),
    (
        "サクラインターネット", "さくらインターネット",
        "さくらインターネットのたてものをかくにんした", "さくらインターネットの建物を確認した",
    ),
    ("スピーダ", "SPEEDA", "スピーダでちょうさした", "SPEEDAで調査した"),
]

#: Mixed EN/JP loanwords: (katakana, ASCII spelling).
CODE_MIX_LOANWORDS: list[tuple[str, str]] = [
    ("ギット", "git"), ("パイソン", "Python"), ("ラスト", "Rust"),
    ("ゴー", "Go"), ("タイプスクリプト", "TypeScript"),
    ("ジャバスクリプト", "JavaScript"), ("ドッカー", "Docker"),
    ("クーベルネテス", "Kubernetes"), ("ジラ", "Jira"),
    ("スラック", "Slack"), ("キューブ", "Qube"), ("ポストグレス", "PostgreSQL"),
    ("レディス", "Redis"), ("グラファナ", "Grafana"), ("テラフォーム", "Terraform"),
    ("アンシブル", "Ansible"), ("ビューティフルスープ", "BeautifulSoup"),
    ("パンダス", "pandas"), ("ナンパイ", "NumPy"), ("パイトーチ", "PyTorch"),
    ("トランスフォーマーズ", "Transformers"), ("ギットハブ", "GitHub"),
    ("ギットラボ", "GitLab"), ("サークルシーアイ", "CircleCI"),
]

#: Reading and target templates sharing the loanword slot.
CODE_MIX_TEMPLATES: list[tuple[str, str]] = [
    ("{}でコミットする", "{}でコミットする"),
    ("{}でビルドする", "{}でビルドする"),
    ("{}でデプロイする", "{}でデプロイする"),
    ("{}のバージョンをあげる", "{}のバージョンをあげる"),
    ("{}のドキュメントをよむ", "{}のドキュメントを読む"),
    ("{}をアップグレードする", "{}をアップグレードする"),
    ("{}でスクリプトをかく", "{}でスクリプトを書く"),
    ("{}のせっていをかえる", "{}の設定をかえる"),
    ("{}のインストール", "{}のインストール"),
    ("{}にいこうする", "{}に移行する"),
    ("この{}のじっそうをみなおす", "この{}の実装を見直す"),
    ("この{}でテストをかく", "この{}でテストを書く"),
    ("つぎの{}のタスクをついか", "次の{}のタスクを追加"),
    ("しゅうまつに{}をさわる", "週末に{}を触る"),
    ("しゃないの{}かんきょうをととのえる", "社内の{}環境を整える"),
    ("よなかに{}のジョブがおちた", "夜中に{}のジョブが落ちた"),
    ("{}のアラートがなった", "{}のアラートが鳴った"),
    ("{}でベンチマークをとる", "{}でベンチマークをとる"),
    ("{}のパフォーマンスけいそく", "{}のパフォーマンス計測"),
    ("あさかいで{}のはなしをした", "朝会で{}の話をした"),
]


def _check_no_overlap(reading: str, target: str, banned: frozenset[str]) -> bool:
    """Drop the record when it overlaps any benchmark item."""
    return not is_contaminated(reading, target, banned)


def _format_rag_entry(reading: str, surface: str) -> str:
    """Render a CLI history hint using a hiragana reading key."""
    return f"{reading.strip().translate(_KATA_TO_HIRA)}={surface}"


#: Short developer-context lines prepended as left context for variety.
CODE_MIX_CTX_POOL: list[str] = [
    "", "", "",  # weight no-context higher
    "前のコミットで壊れた", "さっきのレビューで指摘された", "ローカルでは動くのに",
    "CIでだけ失敗する", "昨日のリリース以降", "マージした直後に",
    "ローカルの", "ステージングの", "本番の", "開発環境の",
    "新しいターミナルで", "コンテナの中で", "このブランチでは",
]


def build_code_mix_records(
    total: int,
    seed: int,
    banned: frozenset[str],
    *,
    budget_tokens: int = 512,
) -> list[dict[str, Any]]:
    """Synthetic mixed EN/JP developer/code-mix pairs (``<app:code>``).

    Combines :data:`CODE_MIX_LOANWORDS` with :data:`CODE_MIX_TEMPLATES` and a
    left-context pool deterministically. The reading uses kana and the target
    uses the loanword's ASCII spelling and Japanese orthography. Unique
    combinations are sampled first, followed by repeats if needed.
    """
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    if total <= 0:
        return records
    attempts = 0
    max_attempts = total * 40
    while len(records) < total and attempts < max_attempts:
        attempts += 1
        kata, ascii_word = rng.choice(CODE_MIX_LOANWORDS)
        reading_template, target_template = rng.choice(CODE_MIX_TEMPLATES)
        ctx = rng.choice(CODE_MIX_CTX_POOL)
        reading = hira_to_kata(reading_template.format(kata))
        target = target_template.format(ascii_word)
        key = (reading, target, ctx)
        # Exhaust unique combinations first; beyond that, cycling is fine.
        if key in seen and attempts < max_attempts // 2:
            continue
        seen.add(key)
        if not _check_no_overlap(reading, target, banned):
            continue
        overhead = len(f"<app:code><ctx><in>{reading}<out>")
        ctx = trim_left_ctx_chars(
            ctx, budget_tokens=budget_tokens, overhead_tokens=overhead,
        )
        prompt = format_kotoha_prompt(
            domain="code", rag="", left_ctx=ctx, reading=reading,
        )
        records.append({
            "stage": 1, "prompt": prompt, "completion": target,
            "domain": "code", "family": "code_mix",
        })
    return records


def build_stage2_synthetic(
    total: int,
    seed: int,
    banned: frozenset[str],
    *,
    budget_tokens: int = 1024,
) -> dict[str, list[dict[str, Any]]]:
    """Balanced Stage 2 synthetic curriculum, split over four families.

    Families (``total // 4`` each, remainder spread round-robin):

    * ``retention`` -- a name corrected in an earlier turn MUST be reused in
      the follow-up turn's left context.
    * ``interference`` -- a corrected name in history plus a clipboard
      ``<rag:...>`` distractor mentioning it; the follow-up is an inflected
      verb stem (〜る/〜ます/〜て) that MUST ignore both.
    * ``register`` -- ``<app:code|chat|mail>`` contrast sentences.
    * ``rag`` -- clipboard ``<rag:...>`` proper-noun injection.

    Every record is checked against ``banned`` and dropped on any overlap, so
    the result has ZERO overlap with ``kotoha_hard.json`` by construction.
    """
    rng = random.Random(seed ^ 0x5EED)
    families = ("retention", "interference", "register", "rag")
    quotas = {name: total // 4 + (1 if i < total % 4 else 0) for i, name in enumerate(families)}
    out: dict[str, list[dict[str, Any]]] = {name: [] for name in families}

    def emit(family: str, records: list[dict[str, Any]]) -> None:
        for record in records:
            if len(out[family]) >= quotas[family]:
                return
            out[family].append(record)

    attempts = 0
    max_attempts = max(total * 40, 1000)
    while any(len(out[f]) < quotas[f] for f in families) and attempts < max_attempts:
        attempts += 1
        # -- retention: name -> follow-up reusing the corrected spelling.
        family = "retention"
        if len(out[family]) < quotas[family]:
            kata, kanji = rng.choice(NAME_POOL)
            frame_r, frame_t = rng.choice(RETENTION_FRAMES)
            extra = rng.choice(NAME_POOL)
            records: list[dict[str, Any]] = []
            history = [(kata, kanji)]
            if rng.random() < 0.5 and extra[0] != kata:
                history.append(extra)
            ctx = "\n".join(k for _, k in history)
            reading = kata + frame_r
            target = kanji + frame_t
            if _check_no_overlap(reading, target, banned):
                prompt = format_kotoha_prompt(
                    domain=rng.choice(("chat", "mail", "generic")),
                    left_ctx=ctx, reading=hira_to_kata(reading),
                )
                records.append({
                    "stage": 2, "prompt": prompt, "completion": target,
                    "family": family, "turn": len(history),
                })
            emit(family, records)
        # -- interference: rag/name distractors MUST be ignored.
        family = "interference"
        if len(out[family]) < quotas[family]:
            entry = rng.choice(INTERFERENCE_POOL)
            name_kata, name_kanji, forms = entry
            reading, target = rng.choice(forms)
            use_rag = rng.random() < 0.5
            rag = _format_rag_entry(name_kata, name_kanji) if use_rag else ""
            if _check_no_overlap(reading, target, banned):
                prompt = format_kotoha_prompt(
                    domain="generic", rag=rag,
                    left_ctx=name_kanji if rng.random() < 0.7 else "",
                    reading=hira_to_kata(reading),
                )
                emit(family, [{
                    "stage": 2, "prompt": prompt, "completion": target,
                    "family": family,
                }])
        # -- register contrast.
        family = "register"
        if len(out[family]) < quotas[family]:
            domain = rng.choice(tuple(REGISTER_POOL))
            reading, target = rng.choice(REGISTER_POOL[domain])
            if _check_no_overlap(reading, target, banned):
                ctx = ""
                if rng.random() < 0.4:
                    prev_r, prev_t = rng.choice(REGISTER_POOL[domain])
                    ctx = prev_t
                prompt = format_kotoha_prompt(
                    domain=domain, left_ctx=ctx, reading=hira_to_kata(reading),
                )
                emit(family, [{
                    "stage": 2, "prompt": prompt, "completion": target,
                    "family": family,
                }])
        # -- clipboard rag proper-noun injection.
        family = "rag"
        if len(out[family]) < quotas[family]:
            rag_reading, rag_surface, reading, target = rng.choice(RAG_PROPER_NOUN_POOL)
            if _check_no_overlap(reading, target, banned):
                prompt = format_kotoha_prompt(
                    domain=rng.choice(("chat", "code", "mail")),
                    rag=_format_rag_entry(rag_reading, rag_surface),
                    reading=hira_to_kata(reading),
                )
                emit(family, [{
                    "stage": 2, "prompt": prompt, "completion": target,
                    "family": family,
                }])
    return out


def trim_left_ctx_chars(left_ctx: str, *, budget_tokens: int, overhead_tokens: int) -> str:
    """Keep the rightmost ``left_ctx`` that fits ``budget_tokens`` (chars)."""
    if overhead_tokens + len(left_ctx) <= budget_tokens:
        return left_ctx
    keep = max(0, budget_tokens - overhead_tokens)
    return left_ctx[-keep:] if keep else ""


def build_stage3_records(
    pairs: Iterable[dict[str, Any]],
    banned: frozenset[str],
    *,
    limit: int | None = None,
    budget_tokens: int = 512,
) -> list[dict[str, Any]]:
    """Turn harvested Mozc pairs into SimPO records with Kotoha v1 prompts.

    Each input pair is ``{"reading", "chosen", "rejected"}`` (+ optional
    ``left_ctx`` / ``domain``). Rows overlapping a benchmark item are dropped;
    ``limit`` caps the record count.
    """
    records: list[dict[str, Any]] = []
    for pair in pairs:
        if limit is not None and len(records) >= limit:
            break
        reading = str(pair.get("reading") or "").strip()
        chosen = str(pair.get("chosen") or "").strip()
        rejected = str(pair.get("rejected") or "").strip()
        if not reading or not chosen or not rejected or chosen == rejected:
            continue
        if not _check_no_overlap(reading, chosen, banned):
            continue
        if not _check_no_overlap(reading, rejected, banned):
            continue
        reading = hira_to_kata(reading)
        domain = str(pair.get("domain") or "generic")
        left_ctx = trim_left_ctx_chars(
            str(pair.get("left_ctx") or ""),
            budget_tokens=budget_tokens,
            overhead_tokens=len(f"<app:{domain}><ctx><in>{reading}<out>"),
        )
        prompt = format_kotoha_prompt(
            domain=domain, rag="", left_ctx=left_ctx, reading=reading,
        )
        parse_kotoha_prompt(prompt)  # validates Kotoha v1 well-formedness
        records.append({
            "stage": 3, "prompt": prompt,
            "chosen": chosen, "rejected": rejected,
            "reading": reading,
        })
    return records


def load_stage3_pairs(path: str | Path) -> list[dict[str, Any]]:
    """Load harvested Mozc hard negatives (gzipped or plain JSONL)."""
    return [record for record in _read_jsonl(path) if record.get("reading")]


# --------------------------------------------------------------------------
# Tokenization / schedules (pure w.r.t. the tokenizer, testable without torch)
# --------------------------------------------------------------------------


def encode_sft_example(tokenizer: Any, prompt: str, target: str) -> dict[str, list[int]]:
    """Byte-exact LFM2 tokenization with prompt-masked labels.

    * prompt: ``add_special_tokens=True`` -- prepends BOS ``<|startoftext|>`` (1)
    * target: ``add_special_tokens=False`` + one ``tokenizer.eos_token_id``
      (``<|end_of_text|>`` = 2)
    * prompt positions are ``-100`` in the labels.
    """
    prompt_ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    target_ids = list(tokenizer(target, add_special_tokens=False)["input_ids"])
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None:
        raise ValueError("tokenizer must expose an integer eos_token_id")
    input_ids = prompt_ids + target_ids + [int(eos_token_id)]
    labels = [-100] * len(prompt_ids) + target_ids + [int(eos_token_id)]
    return {"input_ids": input_ids, "labels": labels, "prompt_len": len(prompt_ids)}


def _sft_lengths(tokenizer: Any, prompt: str, completion: str) -> tuple[int, int]:
    """Token length of the prompt (with BOS) and of the labelled completion."""
    prompt_len = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    completion_len = len(tokenizer(completion, add_special_tokens=False)["input_ids"]) + 1
    return prompt_len, completion_len


def _fits_completion(completion_len: int, max_seq_len: int = MAX_SEQ_LEN) -> bool:
    """True when truncation can keep the whole completion: ``1 + completion`` fits."""
    return completion_len < max_seq_len


def truncate_sft_example(
    encoded: dict[str, list[int]], max_seq_len: int = MAX_SEQ_LEN,
) -> dict[str, list[int]] | None:
    """Trim left context so the example fits ``max_seq_len``, keeping the completion.

    BOS (index 0) is preserved and prompt tokens are dropped from the left, so
    the labelled completion and its EOS always survive intact. Returns ``None``
    when the completion alone exceeds the budget (an outlier to skip).
    """
    if len(encoded["input_ids"]) <= max_seq_len:
        return encoded
    prompt_len = int(encoded["prompt_len"])
    keep_prompt = max_seq_len - (len(encoded["input_ids"]) - prompt_len)
    if keep_prompt < 1:
        return None
    dropped = prompt_len - keep_prompt
    return {
        "input_ids": encoded["input_ids"][:1] + encoded["input_ids"][1 + dropped:],
        "labels": [-100] * keep_prompt + encoded["labels"][prompt_len:],
        "prompt_len": keep_prompt,
    }


def _bucket_micro_batches(
    lengths: Sequence[int | None],
    batch_size: int,
    *,
    bucket_size: int = LENGTH_BUCKET_SIZE,
    seed: int = 0xB0A7,
) -> list[list[int]]:
    """Sort by length inside ``bucket_size`` groups, slice, then shuffle the batches.

    ``lengths[i] is None`` marks a dropped outlier. Sorting collapses padding
    waste (every micro-batch pads to its own longest member only) and shuffling
    the resulting batches keeps gradient noise comparable to a random order.
    """
    rng = random.Random(seed)
    micro_batches: list[list[int]] = []
    for start in range(0, len(lengths), bucket_size):
        measured = [
            (length, start + offset)
            for offset, length in enumerate(lengths[start:start + bucket_size])
            if length is not None
        ]
        measured.sort()
        group = [
            [index for _, index in measured[i:i + batch_size]]
            for i in range(0, len(measured), batch_size)
        ]
        rng.shuffle(group)
        micro_batches.extend(group)
    return micro_batches


def build_length_bucketed_micro_batches(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    batch_size: int,
    *,
    max_seq_len: int = MAX_SEQ_LEN,
    bucket_size: int = LENGTH_BUCKET_SIZE,
    seed: int = 0xB0A7,
) -> tuple[list[list[int]], int]:
    """Length-bucketed SFT micro-batches as lists of record indices.

    Examples whose completion cannot fit ``max_seq_len`` are skipped; every
    other example is measured at its truncated length. Returns the micro-batches
    plus the number of skipped outliers.
    """
    lengths: list[int | None] = []
    for record in records:
        prompt_len, completion_len = _sft_lengths(
            tokenizer, record["prompt"], record["completion"],
        )
        lengths.append(
            min(prompt_len + completion_len, max_seq_len)
            if _fits_completion(completion_len, max_seq_len) else None
        )
    micro_batches = _bucket_micro_batches(
        lengths, batch_size, bucket_size=bucket_size, seed=seed,
    )
    return micro_batches, sum(1 for length in lengths if length is None)


def build_length_bucketed_pair_batches(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    batch_size: int,
    *,
    max_seq_len: int = MAX_SEQ_LEN,
    bucket_size: int = LENGTH_BUCKET_SIZE,
    seed: int = 0xB0A7,
) -> tuple[list[list[int]], int]:
    """Length-bucketed SimPO micro-batches; pairs over ``max_seq_len`` are dropped."""
    lengths: list[int | None] = []
    for record in records:
        prompt_len, chosen_len = _sft_lengths(
            tokenizer, record["prompt"], record["chosen"],
        )
        _, rejected_len = _sft_lengths(tokenizer, record["prompt"], record["rejected"])
        if not (
            _fits_completion(chosen_len, max_seq_len)
            and _fits_completion(rejected_len, max_seq_len)
        ):
            lengths.append(None)
            continue
        lengths.append(min(prompt_len + max(chosen_len, rejected_len), max_seq_len))
    micro_batches = _bucket_micro_batches(
        lengths, batch_size, bucket_size=bucket_size, seed=seed,
    )
    return micro_batches, sum(1 for length in lengths if length is None)


def cosine_lr_lambda(
    lr_start: float,
    lr_end: float,
    total_steps: int,
    warmup_steps: int,
) -> Any:
    """LR lambda: linear warmup then cosine from ``lr_start`` to ``lr_end``."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def lambda_fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return (lr_end + (lr_start - lr_end) * 0.5 * (1.0 + math.cos(math.pi * progress))) / lr_start

    return lambda_fn


# --------------------------------------------------------------------------
# Chunked artifact transfer (.remote_gen() stream <-> local files)
# --------------------------------------------------------------------------


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_artifact_meta(files: dict[str, dict[str, Any]], metrics: dict[str, Any]) -> bytes:
    """First frame of the stream: names + SHA-256 + sizes + training metrics."""
    return json.dumps(
        {"files": files, "metrics": metrics}, ensure_ascii=False,
    ).encode("utf-8")


def iter_file_chunks(path: str | Path, tag: str, chunk_size: int = CHUNK_SIZE) -> Iterator[tuple[str, bytes]]:
    """Container-side: stream one artifact as ``(tag, chunk)`` frames."""
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            yield (tag, chunk)


def consume_artifact_stream(
    chunks: Iterable[tuple[str, bytes]],
    out_dir: str | Path,
    tag: str,
) -> dict[str, Any]:
    """Local side: reassemble + SHA-256-verify the stream, write artifacts.

    Writes ``kotoha-lfm2-350m-<tag>-Q4_K_M.gguf``,
    ``kotoha-lfm2-350m-<tag>-Q8_0.gguf`` and
    ``kotoha-lfm2-350m-<tag>-metrics.json`` into ``out_dir``. Raises
    ``ValueError`` on checksum/size mismatch, unknown frames or a missing
    meta frame.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] | None = None
    buffers: dict[str, bytearray] = {}
    for index, frame in enumerate(chunks):
        if not isinstance(frame, tuple) or len(frame) != 2:
            raise ValueError(f"stream frame {index}: expected (tag, bytes) tuple")
        kind, payload = frame
        if kind == "meta":
            if meta is not None:
                raise ValueError("stream frame 0: duplicate meta frame")
            meta = json.loads(payload.decode("utf-8"))
            continue
        if kind not in ("q4", "q8"):
            raise ValueError(f"stream frame {index}: unexpected tag {kind!r}")
        if meta is None:
            raise ValueError(f"stream frame {index}: {kind!r} arrived before meta")
        buffers.setdefault(kind, bytearray()).extend(payload)
    if meta is None:
        raise ValueError("stream ended without a meta frame")

    files = meta["files"]
    written: dict[str, str] = {}
    for kind, expected in files.items():
        data = bytes(buffers.get(kind, b""))
        if len(data) != expected["size"]:
            raise ValueError(
                f"{kind}: size mismatch, got {len(data)}, expected {expected['size']}"
            )
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected["sha256"]:
            raise ValueError(f"{kind}: sha256 mismatch, got {digest}")
        path = out_dir / expected["filename"]
        path.write_bytes(data)
        written[kind] = str(path)

    metrics = meta.get("metrics", {})
    metrics_path = out_dir / f"kotoha-lfm2-350m-{tag}-metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return {"files": written, "metrics_path": str(metrics_path), "metrics": metrics}


# --------------------------------------------------------------------------
# Modal image / app (guarded import: unit tests run without modal installed)
# --------------------------------------------------------------------------

try:  # pragma: no cover - exercised only where modal is installed
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

if modal is not None:  # pragma: no cover - requires modal
    _image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "cmake", "ninja-build", "build-essential", "curl")
        .pip_install(
            "torch>=2.5", "transformers>=4.55", "accelerate", "datasets",
            "huggingface-hub", "sentencepiece", "protobuf", "gguf", "httpx", "numpy",
        )
        .run_commands(
            f"git clone --depth 1 {LLAMA_CPP_GIT} {LLAMA_CPP_DIR}",
            "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build "
            "-DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -G Ninja",
            'cmake --build /opt/llama.cpp/build --target llama-quantize '
            'llama-completion -j"$(nproc)"',
        )
        .add_local_python_source(format_kotoha_prompt.__module__)
    )
    _app = modal.App("kotoha-lfm2-trainer", image=_image)

    @_app.function(gpu="L4", timeout=5400, max_containers=1)
    def train_and_export(
        preset_name: str,
        banned: list[str],
        stage3_pairs: list[dict[str, Any]],
        out_tag: str,
        budget_seconds: int,
    ) -> Iterator[tuple[str, bytes]]:
        """Container entrypoint: train 3 stages, export GGUFs, stream back."""
        yield from _train_and_export_impl(
            preset_name, frozenset(banned), stage3_pairs, out_tag,
            budget_seconds=budget_seconds,
        )


# --------------------------------------------------------------------------
# Container-side training implementation
# --------------------------------------------------------------------------

SANITY_PROMPTS: list[str] = [
    format_kotoha_prompt(domain=domain, rag=rag, left_ctx=ctx, reading=hira_to_kata(reading))
    for domain, rag, ctx, reading in (
        ("generic", "", "", "ゆめをかなえる"),
        ("chat", "", "佳苗", "かなえさんにれんらくする"),
        ("generic", _format_rag_entry("カナエ", "佳苗"), "", "ゆめをかなえる"),
        ("code", "", "", "ギットでコミットする"),
        ("mail", "", "", "よろしくおねがいします"),
    )
]


def _log(message: str) -> None:
    print(f"[kotoha-modal] {message}", flush=True)


def _soft_deadline_hit(deadline: float) -> bool:
    """True once a stage has spent its soft wall-clock budget.

    Soft means the stage flushes whatever gradients it accumulated, logs, and
    returns normally, so later stages and the GGUF export always still run.
    """
    return time.time() >= deadline


def _balanced_ctx_rows(row_iter: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Yield rows alternating with_ctx / no_ctx for a balanced corpus."""
    with_ctx: deque[dict[str, Any]] = deque()
    no_ctx: deque[dict[str, Any]] = deque()
    turn = 0
    for row in row_iter:
        if str(row.get("left_context") or "").strip():
            with_ctx.append(row)
        else:
            no_ctx.append(row)
        while True:
            if turn % 2 == 0 and with_ctx:
                yield with_ctx.popleft()
            elif no_ctx:
                yield no_ctx.popleft()
            elif with_ctx:
                yield with_ctx.popleft()
            else:
                break
            turn += 1
    yield from with_ctx
    yield from no_ctx


#: Backoff before each stream retry (1 initial attempt + one per delay).
_HF_RETRY_DELAYS: tuple[float, ...] = (2.0, 4.0, 8.0, 12.0, 20.0, 30.0)
#: Transient CDN statuses worth a retry (rate limit + upstream gateway faults).
_HF_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def _hf_transient_error(exc: BaseException) -> bool:
    """True when a streamed HF read failure is transient and retryable."""
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _HF_RETRY_STATUSES
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


def _hf_stream_line(line: bytes) -> dict[str, Any] | None:
    """Decode one JSONL line, or None for a blank line / non-object row."""
    stripped = line.strip()
    if not stripped:
        return None
    row = json.loads(stripped)
    return row if isinstance(row, dict) else None


def _iter_hf_stream_rows(
    file_name: str,
    *,
    retry_delays: Sequence[float] = _HF_RETRY_DELAYS,
) -> Iterator[dict[str, Any]]:
    """Stream the raw JSONL without inferring a shared schema across rows.

    Transient HF CDN faults (429/5xx, transport errors, timeouts, dropped
    connections) are retried with exponential backoff. The byte offset of the
    last consumed chunk is remembered so the retry sends ``Range: bytes=N-``
    and resumes the shard instead of restarting it; a server that ignores the
    range (200 instead of 206) has the consumed prefix skipped explicitly, so
    a partial line split across a disconnect is stitched back together.
    """
    import httpx

    url = HF_RESOLVE_URL.format(repo=DATASET_REPO, file=file_name)
    bytes_read = 0
    pending = bytearray()
    attempt = 0
    while True:
        # ``identity`` keeps consumed-byte offsets equal to server offsets,
        # which is what makes the ``Range`` resume below exact.
        headers = {"Accept-Encoding": "identity"}
        if bytes_read:
            headers["Range"] = f"bytes={bytes_read}-"
        try:
            with httpx.stream(
                "GET", url, headers=headers, follow_redirects=True, timeout=60.0,
            ) as response:
                response.raise_for_status()
                # 206 continues at our offset; 200 restarts, so skip the prefix.
                skip = bytes_read if bytes_read and response.status_code != 206 else 0
                for chunk in response.iter_bytes():
                    if skip:
                        if len(chunk) <= skip:
                            skip -= len(chunk)
                            continue
                        chunk = chunk[skip:]
                        skip = 0
                    bytes_read += len(chunk)
                    pending.extend(chunk)
                    while (newline := pending.find(b"\n")) >= 0:
                        row = _hf_stream_line(bytes(pending[:newline]))
                        del pending[: newline + 1]
                        if row is not None:
                            yield row
            if pending:  # final line without a trailing newline
                row = _hf_stream_line(bytes(pending))
                pending.clear()
                if row is not None:
                    yield row
            return
        except Exception as exc:  # noqa: BLE001 - classified just below
            if attempt >= len(retry_delays) or not _hf_transient_error(exc):
                raise
            delay = retry_delays[attempt]
            attempt += 1
            _log(
                f"hf stream {file_name}: attempt {attempt} failed after "
                f"{bytes_read} bytes ({type(exc).__name__}: {exc}), "
                f"retrying in {delay:g}s"
            )
            time.sleep(delay)


def _row_to_sft_record(
    row: dict[str, Any],
    banned: frozenset[str],
    *,
    budget_tokens: int = 512,
    max_reading_chars: int = 160,
) -> dict[str, Any] | None:
    """Kotoha v1 record from one streamed row, or None when unusable."""
    reading = str(row.get("input") or "").strip()
    target = str(row.get("output") or "").strip()
    left_ctx = str(row.get("left_context") or "").strip()
    if not reading or not target or len(reading) > max_reading_chars:
        return None
    if is_contaminated(reading, target, banned):
        return None
    reading = hira_to_kata(reading)
    overhead = len(f"<app:generic><ctx><in>{reading}<out>")
    left_ctx = trim_left_ctx_chars(
        left_ctx, budget_tokens=budget_tokens, overhead_tokens=overhead,
    )
    prompt = format_kotoha_prompt(
        domain="generic", rag="", left_ctx=left_ctx, reading=reading,
    )
    return {
        "stage": 1, "prompt": prompt, "completion": target,
        "domain": "generic", "family": "streamed",
        "with_ctx": bool(left_ctx),
    }


def _collect_stage1_records(
    preset: dict[str, Any],
    banned: frozenset[str],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Streamed + code-mix Stage 1 records and a Stage 2 replay reservoir."""
    total = int(preset["stage1_streamed"])
    mix = float(preset["stage1_corpus_mix"])
    quotas = [
        (CORPUS_FILE, round(total * mix)),
        (WIKI_FILE, total - round(total * mix)),
    ]
    records: list[dict[str, Any]] = []
    reservoir: list[dict[str, Any]] = []
    seen = 0
    contaminated = 0
    unusable = 0
    fallback_rows = 0

    def _harvest(file_name: str, quota: int) -> tuple[int, Exception | None]:
        """Take up to ``quota`` usable rows, returning the count and any fault."""
        nonlocal seen, contaminated, unusable
        got = 0
        error: Exception | None = None
        try:
            for row in _balanced_ctx_rows(_iter_hf_stream_rows(file_name)):
                record = _row_to_sft_record(row, banned)
                if record is None:
                    if is_contaminated(
                        str(row.get("input") or ""), str(row.get("output") or ""), banned,
                    ):
                        contaminated += 1
                    else:
                        unusable += 1
                    continue
                records.append(record)
                got += 1
                # Reservoir sampling for the Stage 2 replay slice.
                seen += 1
                if len(reservoir) < preset["stage2_replay"]:
                    reservoir.append(record)
                else:
                    j = random.Random(seed + seen).randrange(seen)
                    if j < len(reservoir):
                        reservoir[j] = record
                if got >= quota:
                    break
        except Exception as exc:  # noqa: BLE001 - CDN fault, caller decides
            error = exc
        _log(f"stage 1 stream {file_name}: {got} rows")
        return got, error

    for file_name, quota in quotas:
        if quota <= 0:
            continue
        got, error = _harvest(file_name, quota)
        if error is None:
            continue
        if file_name != WIKI_FILE:
            raise error
        # A transient HF CDN outage on the wiki shard must never abort training:
        # top the missing rows up from the corpus shard instead of failing.
        deficit = quota - got
        _log(
            f"stage 1 warning: {file_name} unavailable after retries "
            f"({type(error).__name__}: {error}); topping up {deficit} rows "
            f"from {CORPUS_FILE}"
        )
        if deficit > 0:
            top_up, top_up_error = _harvest(CORPUS_FILE, deficit)
            fallback_rows += top_up
            if top_up_error is not None:
                _log(
                    f"stage 1 warning: {CORPUS_FILE} top-up stopped early "
                    f"({type(top_up_error).__name__}: {top_up_error})"
                )
    code_mix = build_code_mix_records(
        int(preset["stage1_code_mix"]), seed, banned,
    )
    records.extend(code_mix)
    metrics = {
        "rows": len(records),
        "streamed": len(records) - len(code_mix),
        "code_mix": len(code_mix),
        "contaminated_skipped": contaminated,
        "unusable_skipped": unusable,
        "wiki_fallback_rows": fallback_rows,
    }
    return records, {"metrics": metrics, "replay_reservoir": reservoir}


def _collect_stage2_records(
    preset: dict[str, Any],
    banned: frozenset[str],
    seed: int,
    replay_source: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rich synthetic Stage 2 curriculum + Stage 1 replay slice."""
    synthetic_by_family = build_stage2_synthetic(
        int(preset["stage2_count"]), seed, banned,
    )
    records: list[dict[str, Any]] = []
    for family, family_records in synthetic_by_family.items():
        records.extend(family_records)
    replay_quota = int(preset["stage2_replay"])
    replay: list[dict[str, Any]] = []
    if replay_quota and replay_source:
        for i in range(replay_quota):
            replay.append(dict(replay_source[i % len(replay_source)]))
    records.extend(replay)
    metrics = {
        "rows": len(records),
        "synthetic": len(records) - len(replay),
        "by_family": {k: len(v) for k, v in synthetic_by_family.items()},
        "replay": len(replay),
    }
    return records, {"metrics": metrics}


def _collate_sft(
    examples: list[dict[str, list[int]]],
    pad_id: int,
    torch: Any,
    device: Any,
) -> dict[str, Any]:
    max_len = max(len(ex["input_ids"]) for ex in examples)
    input_ids = torch.full((len(examples), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), max_len), -100, dtype=torch.long)
    attention = torch.zeros((len(examples), max_len), dtype=torch.long)
    for i, example in enumerate(examples):
        length = len(example["input_ids"])
        input_ids[i, :length] = torch.tensor(example["input_ids"], dtype=torch.long)
        labels[i, :length] = torch.tensor(example["labels"], dtype=torch.long)
        attention[i, :length] = 1
    return {
        "input_ids": input_ids.to(device),
        "labels": labels.to(device),
        "attention_mask": attention.to(device),
    }


def _prep_model_for_training(model: Any, *, use_grad_checkpointing: bool = True) -> None:
    """Drop the KV cache and, when the VRAM budget needs it, checkpoint activations."""
    config = getattr(model, "config", None)
    if config is not None:
        config.use_cache = False
    if not use_grad_checkpointing:
        _log("activation checkpointing disabled (L4 VRAM headroom)")
        return
    enable = getattr(model, "gradient_checkpointing_enable", None)
    if enable is None:
        return
    try:
        enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        try:
            enable()
        except Exception as exc:  # model without checkpointing support
            _log(f"gradient checkpointing unavailable: {exc}")


def _train_sft_stage(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    stage_name: str,
    lr_start: float,
    lr_end: float,
    batch_size: int,
    grad_accum: int,
    warmup_ratio: float,
    deadline: float,
    torch: Any,
    max_seq_len: int = MAX_SEQ_LEN,
    use_grad_checkpointing: bool = True,
) -> dict[str, Any]:
    """Full-parameter BF16 causal-LM SFT with cosine LR + clipping 1.0.

    Micro-batches are length-bucketed and capped at ``max_seq_len`` so padding
    and logits stay small enough for a 22 GB L4 at ``batch_size=16``.

    ``deadline`` is a SOFT stage budget: when it passes, the pending
    accumulated gradients are flushed, one line is logged, and the stage
    returns its stats instead of raising, so the run never loses its weights.
    """
    from torch.optim.lr_scheduler import LambdaLR

    model.train()
    _prep_model_for_training(model, use_grad_checkpointing=use_grad_checkpointing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr_start, betas=(0.9, 0.95),
        weight_decay=0.01, fused=True,
    )
    rng = random.Random(0xC0FFEE)
    order = list(range(len(records)))
    rng.shuffle(order)
    ordered = [records[index] for index in order]
    micro_batches, skipped = build_length_bucketed_micro_batches(
        ordered, tokenizer, batch_size, max_seq_len=max_seq_len, seed=rng.randrange(2**31),
    )
    if skipped:
        _log(f"{stage_name}: skipped {skipped} rows over {max_seq_len} tokens")
    total_steps = max(1, (len(micro_batches) + grad_accum - 1) // grad_accum)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = LambdaLR(
        optimizer, cosine_lr_lambda(lr_start, lr_end, total_steps, warmup_steps),
    )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    device = next(model.parameters()).device
    started = time.time()
    step = 0
    loss_sum = 0.0
    step_loss_acc = 0.0
    step_micro_count = 0
    micros_run = 0
    stopped_early = False
    optimizer.zero_grad(set_to_none=True)

    def flush_step() -> None:
        """Apply the pending gradient window as one optimizer step."""
        nonlocal step, loss_sum, step_loss_acc, step_micro_count
        if step_micro_count == 0:
            return
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        # Every micro-batch loss is already a 1x per-token mean, so averaging
        # over the accumulation window yields the true step loss (not N x).
        loss_sum += step_loss_acc / step_micro_count
        step_loss_acc = 0.0
        step_micro_count = 0
        if step % 20 == 0 or step == total_steps:
            _log(f"{stage_name}: step {step}/{total_steps} loss={loss_sum / step:.4f}")

    for index, micro in enumerate(micro_batches):
        if _soft_deadline_hit(deadline):
            stopped_early = True
            break
        examples = [
            encoded
            for encoded in (
                truncate_sft_example(
                    encode_sft_example(
                        tokenizer, ordered[j]["prompt"], ordered[j]["completion"],
                    ),
                    max_seq_len,
                )
                for j in micro
            )
            if encoded is not None
        ]
        if not examples:
            continue
        micros_run += 1
        batch = _collate_sft(examples, pad_id, torch, device)
        loss = model(**batch, use_cache=False).loss
        (loss / grad_accum).backward()
        step_loss_acc += float(loss.detach())
        step_micro_count += 1
        if (index + 1) % grad_accum == 0 or index + 1 == len(micro_batches):
            flush_step()
    if stopped_early:
        flush_step()
        _log(
            f"{stage_name}: soft deadline reached at step {step}/{total_steps} "
            "— proceeding cleanly"
        )
    stats = {
        "rows": len(records),
        "trainable_rows": len(records) - skipped,
        "steps": step,
        "micro_batches": micros_run,
        "final_loss": loss_sum / max(1, step),
        "seconds": round(time.time() - started, 1),
        "max_seq_len": max_seq_len,
        "grad_checkpointing": use_grad_checkpointing,
        "soft_deadline_reached": stopped_early,
    }
    # Release VRAM so stage 1 -> 2 -> 3 never fragments the allocator.
    del optimizer, scheduler
    torch.cuda.empty_cache()
    return stats


def _mean_completion_logprobs(
    model: Any,
    examples: list[dict[str, list[int]]],
    pad_id: int,
    torch: Any,
    device: Any,
) -> Any:
    """One length-normalized log-probability per completion, including EOS."""
    import torch.nn.functional as F

    batch = _collate_sft(examples, pad_id, torch, device)
    labels = batch.pop("labels")[:, 1:]
    logits = model(**batch, use_cache=False).logits[:, :-1]
    completion_mask = labels != -100
    # Select completion positions before expanding the vocabulary logits to FP32.
    token_losses = F.cross_entropy(
        logits[completion_mask].float(), labels[completion_mask], reduction="none",
    )
    losses = token_losses.new_zeros(labels.shape).masked_scatter(completion_mask, token_losses)
    return -losses.sum(dim=1) / completion_mask.sum(dim=1)


def _train_simpo_stage(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    lr_start: float,
    lr_end: float,
    batch_size: int,
    grad_accum: int,
    warmup_ratio: float,
    deadline: float,
    beta: float,
    gamma: float,
    sft_anchor: float,
    torch: Any,
    max_seq_len: int = MAX_SEQ_LEN,
    use_grad_checkpointing: bool = True,
) -> dict[str, Any]:
    """Length-normalized SimPO + ``sft_anchor * NLL(chosen)`` (all differentiable).

    Pairs longer than ``max_seq_len`` are dropped (both sides must fit) and the
    remainder is length-bucketed, so Stage 3 fits well under 8 GB of VRAM.
    ``deadline`` is a soft stage budget: overrunning it flushes the pending
    gradients, logs one line, and returns normally.
    """
    import torch.nn.functional as F

    model.train()
    _prep_model_for_training(model, use_grad_checkpointing=use_grad_checkpointing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr_start, betas=(0.9, 0.95),
        weight_decay=0.01, fused=True,
    )
    micro_batches, skipped = build_length_bucketed_pair_batches(
        records, tokenizer, batch_size, max_seq_len=max_seq_len, seed=0x51A9,
    )
    if skipped:
        _log(f"stage3: dropped {skipped} pairs over {max_seq_len} tokens")
    total_steps = max(1, (len(micro_batches) + grad_accum - 1) // grad_accum)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    from torch.optim.lr_scheduler import LambdaLR

    scheduler = LambdaLR(
        optimizer, cosine_lr_lambda(lr_start, lr_end, total_steps, warmup_steps),
    )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    device = next(model.parameters()).device
    started = time.time()
    step = 0
    loss_sum = 0.0
    step_loss_acc = 0.0
    step_micro_count = 0
    micros_run = 0
    stopped_early = False
    optimizer.zero_grad(set_to_none=True)

    def flush_step() -> None:
        """Apply the pending gradient window as one optimizer step."""
        nonlocal step, loss_sum, step_loss_acc, step_micro_count
        if step_micro_count == 0:
            return
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        # Mean over the accumulation window keeps the logged loss 1x.
        loss_sum += step_loss_acc / step_micro_count
        step_loss_acc = 0.0
        step_micro_count = 0
        if step % 20 == 0 or step == total_steps:
            _log(f"stage3: step {step}/{total_steps} loss={loss_sum / step:.4f}")

    for index, micro in enumerate(micro_batches):
        if _soft_deadline_hit(deadline):
            stopped_early = True
            break
        pairs = [
            (chosen, rejected)
            for chosen, rejected in (
                (
                    truncate_sft_example(
                        encode_sft_example(tokenizer, record["prompt"], record["chosen"]),
                        max_seq_len,
                    ),
                    truncate_sft_example(
                        encode_sft_example(tokenizer, record["prompt"], record["rejected"]),
                        max_seq_len,
                    ),
                )
                for record in (records[j] for j in micro)
            )
            if chosen is not None and rejected is not None
        ]
        if not pairs:
            continue
        micros_run += 1
        chosen_lp = _mean_completion_logprobs(
            model, [chosen for chosen, _ in pairs], pad_id, torch, device,
        )
        rejected_lp = _mean_completion_logprobs(
            model, [rejected for _, rejected in pairs], pad_id, torch, device,
        )
        simpo = -F.logsigmoid(beta * (chosen_lp - rejected_lp) - gamma)
        loss = (simpo - sft_anchor * chosen_lp).sum()
        (loss / grad_accum).backward()
        step_loss_acc += float(loss.detach())
        step_micro_count += 1
        if (index + 1) % grad_accum == 0 or index + 1 == len(micro_batches):
            flush_step()
    if stopped_early:
        flush_step()
        _log(
            f"stage3: soft deadline reached at step {step}/{total_steps} "
            "— proceeding cleanly"
        )
    stats = {
        "rows": len(records),
        "trainable_rows": len(records) - skipped,
        "steps": step,
        "micro_batches": micros_run,
        "final_loss": loss_sum / max(1, step),
        "seconds": round(time.time() - started, 1),
        "beta": beta,
        "gamma": gamma,
        "sft_anchor": sft_anchor,
        "max_seq_len": max_seq_len,
        "grad_checkpointing": use_grad_checkpointing,
        "soft_deadline_reached": stopped_early,
    }
    del optimizer, scheduler
    torch.cuda.empty_cache()
    return stats


def _export_gguf(model_dir: Path, workdir: Path) -> dict[str, Path]:
    """F16 GGUF conversion in-container, then Q4_K_M + Q8_0 quantization."""
    f16 = workdir / "kotoha-f16.gguf"
    subprocess.run(
        [sys.executable, f"{LLAMA_CPP_DIR}/convert_hf_to_gguf.py",
         str(model_dir), "--outfile", str(f16), "--outtype", "f16"],
        check=True,
    )
    quants: dict[str, Path] = {}
    for tag, qtype in (("q4", "Q4_K_M"), ("q8", "Q8_0")):
        out = workdir / f"kotoha-{tag}.gguf"
        subprocess.run(
            [f"{LLAMA_CPP_BIN}/llama-quantize", str(f16), str(out), qtype],
            check=True,
        )
        quants[tag] = out
    return quants


def _run_gguf_sanity(gguf_path: Path) -> list[dict[str, str]]:
    """Run 5 Japanese sanity prompts through llama-completion (or llama-cli).

    ``-no-cnv`` keeps llama.cpp in RAW completion mode so the ``KotohaV1``
    prompt string is fed verbatim; without it ``llama-completion`` wraps the
    prompt in the model's chat template and never sees our tags. ``--temp 0``
    makes the 24-token continuations greedy and therefore reproducible.
    """
    binary = None
    for name in ("llama-completion", "llama-cli"):
        candidate = Path(LLAMA_CPP_BIN) / name
        if candidate.exists():
            binary = candidate
            break
    if binary is None:
        return [{"prompt": p, "output": "", "error": "no sanity binary"} for p in SANITY_PROMPTS]
    results: list[dict[str, str]] = []
    for prompt in SANITY_PROMPTS:
        try:
            proc = subprocess.run(
                [str(binary), "-m", str(gguf_path), "-no-cnv", "-p", prompt,
                 "-n", "24", "--temp", "0"],
                capture_output=True, text=True, timeout=180,
            )
            results.append({
                "prompt": prompt,
                "output": (proc.stdout or "").strip()[-400:],
                "error": (proc.stderr or "").strip()[-200:] if proc.returncode else "",
            })
        except subprocess.TimeoutExpired:
            results.append({"prompt": prompt, "output": "", "error": "timeout"})
    return results


def _train_and_export_impl(
    preset_name: str,
    banned: frozenset[str],
    stage3_pairs: list[dict[str, Any]],
    out_tag: str,
    *,
    budget_seconds: int,
) -> Iterator[tuple[str, bytes]]:
    """The actual 3-stage job; a generator so artifacts stream back live."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    minor = tuple(int(part) for part in transformers.__version__.split(".")[:2])
    if minor < (4, 55):
        raise RuntimeError(
            f"transformers {transformers.__version__} does not natively support "
            "LFM2; transformers>=4.55 is required"
        )
    preset = PRESETS[preset_name]
    seed = int(preset["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    deadline = time.time() + float(budget_seconds) * 0.97
    started = time.time()
    max_seq_len = int(preset.get("max_seq_len", MAX_SEQ_LEN))
    use_grad_checkpointing = bool(preset.get("use_grad_checkpointing", True))
    if max_seq_len != MAX_SEQ_LEN or not use_grad_checkpointing:
        _log(
            f"l4 tuning: max_seq_len={max_seq_len} "
            f"grad_checkpointing={'on' if use_grad_checkpointing else 'off'}"
        )

    def stage_deadline(stage: str) -> float:
        """Soft per-stage wall-clock budget, always inside the hard cap.

        Stages stop gracefully at this point, so Stage 2, Stage 3 and the GGUF
        export still run even when an earlier stage ate the whole budget.
        """
        cap = preset.get(f"{stage}_time_cap")
        if cap is None:
            return deadline
        return min(deadline, time.time() + float(cap))

    _log(f"loading {BASE_MODEL} (transformers {transformers.__version__})")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16,
    ).to("cuda")

    workdir = Path("/tmp/kotoha-work")
    model_dir = workdir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    stage_metrics: dict[str, Any] = {}

    stage1, stage1_info = _collect_stage1_records(preset, banned, seed)
    stage_metrics["stage1"] = stage1_info["metrics"]
    _log(f"stage 1 corpus ready: {len(stage1)} records")
    stage_metrics["stage1"]["train"] = _train_sft_stage(
        model, tokenizer, stage1,
        stage_name="stage1",
        lr_start=preset["stage1_lr_start"], lr_end=preset["stage1_lr_end"],
        batch_size=preset["stage1_batch"], grad_accum=preset["stage1_grad_accum"],
        warmup_ratio=preset["warmup_ratio"], deadline=stage_deadline("stage1"),
        torch=torch, max_seq_len=max_seq_len,
        use_grad_checkpointing=use_grad_checkpointing,
    )
    del stage1

    stage2, stage2_info = _collect_stage2_records(
        preset, banned, seed, stage1_info["replay_reservoir"],
    )
    stage_metrics["stage2"] = stage2_info["metrics"]
    _log(f"stage 2 corpus ready: {len(stage2)} records")
    stage_metrics["stage2"]["train"] = _train_sft_stage(
        model, tokenizer, stage2,
        stage_name="stage2",
        lr_start=preset["stage2_lr_start"], lr_end=preset["stage2_lr_end"],
        batch_size=preset["stage2_batch"], grad_accum=preset["stage2_grad_accum"],
        warmup_ratio=preset["warmup_ratio"], deadline=stage_deadline("stage2"),
        torch=torch, max_seq_len=max_seq_len,
        use_grad_checkpointing=use_grad_checkpointing,
    )
    del stage2

    stage3 = build_stage3_records(
        stage3_pairs, banned, limit=int(preset["stage3_rows"]),
    )
    stage_metrics["stage3"] = {"rows": len(stage3), "harvested_input": len(stage3_pairs)}
    _log(f"stage 3 corpus ready: {len(stage3)} SimPO pairs")
    if stage3:
        stage_metrics["stage3"]["train"] = _train_simpo_stage(
            model, tokenizer, stage3,
            lr_start=preset["stage3_lr_start"], lr_end=preset["stage3_lr_end"],
            batch_size=preset["stage3_batch"], grad_accum=preset["stage3_grad_accum"],
            warmup_ratio=preset["warmup_ratio"], deadline=stage_deadline("stage3"),
            beta=preset["simpo_beta"], gamma=preset["simpo_gamma"],
            sft_anchor=preset["simpo_sft_anchor"], torch=torch,
            max_seq_len=max_seq_len,
            use_grad_checkpointing=use_grad_checkpointing,
        )
    del stage3

    if _soft_deadline_hit(deadline):
        _log("hard budget nearly spent — exporting GGUF with the weights we have")
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    quants = _export_gguf(model_dir, workdir)
    sanity = _run_gguf_sanity(quants["q8"])
    for entry in sanity:
        _log(f"sanity {entry['prompt']!r} -> {entry['output']!r} {entry['error']}")

    wall_seconds = time.time() - started
    files_meta: dict[str, dict[str, Any]] = {}
    for tag, qtype in (("q4", "Q4_K_M"), ("q8", "Q8_0")):
        path = quants[tag]
        files_meta[tag] = {
            "filename": f"kotoha-lfm2-350m-{out_tag}-{qtype}.gguf",
            "sha256": file_sha256(path),
            "size": path.stat().st_size,
        }
    metrics = {
        "tag": out_tag,
        "preset": preset_name,
        "base_model": BASE_MODEL,
        "stages": stage_metrics,
        "sanity": sanity,
        "wall_seconds": round(wall_seconds, 1),
        "estimated_cost_usd": round(wall_seconds / 3600.0 * L4_USD_PER_HOUR, 3),
        "zero_modal_volumes": True,
    }
    _log(f"done in {wall_seconds:.0f}s, est. ${metrics['estimated_cost_usd']}")
    yield ("meta", build_artifact_meta(files_meta, metrics))
    for tag in ("q4", "q8"):
        yield from iter_file_chunks(quants[tag], tag)


# --------------------------------------------------------------------------
# Local CLI
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Modal L4 3-stage Kotoha-LFM2-350M trainer",
    )
    parser.add_argument("--preset", default="smoke", choices=sorted(PRESETS))
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--tag", default=None,
                        help="artifact tag (default: the preset name)")
    parser.add_argument("--hard-negatives", default=None,
                        help="harvest_hard_negatives.py output (jsonl[.gz]); "
                             "required for stage 3")
    parser.add_argument("--ajimee-path", default=None)
    parser.add_argument("--hard-path", default=None,
                        help="kotoha_hard.json override (default: committed suite)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and contamination stats, no Modal")
    args = parser.parse_args(argv)

    preset = PRESETS[args.preset]
    tag = args.tag or args.preset
    banned = build_contamination_set(
        args.ajimee_path, args.hard_path, require_ajimee=not args.dry_run,
    )
    stage3_pairs: list[dict[str, Any]] = []
    if args.hard_negatives:
        stage3_pairs = load_stage3_pairs(args.hard_negatives)
    elif not args.dry_run:
        print(
            "error: stage 3 needs REAL Mozc hard negatives; run\n"
            "  python ml/train/harvest_hard_negatives.py\n"
            "first and pass --hard-negatives data/stage3_hard_negatives.jsonl.gz",
            file=sys.stderr,
        )
        return 2

    plan = {
        "preset": args.preset,
        "tag": tag,
        "out_dir": args.out_dir,
        "base_model": BASE_MODEL,
        "max_seq_len": preset.get("max_seq_len", MAX_SEQ_LEN),
        "length_bucket_size": LENGTH_BUCKET_SIZE,
        "timeout": preset["timeout"],
        "grad_checkpointing": preset.get("use_grad_checkpointing", True),
        "stage1": {
            "streamed": preset["stage1_streamed"],
            "code_mix": preset["stage1_code_mix"],
            "lr": f"{preset['stage1_lr_start']:g} -> {preset['stage1_lr_end']:g}",
            "effective_batch": preset["stage1_batch"] * preset["stage1_grad_accum"],
            "soft_time_cap_s": preset.get("stage1_time_cap"),
        },
        "stage2": {
            "synthetic": preset["stage2_count"],
            "replay": preset["stage2_replay"],
            "lr": f"{preset['stage2_lr_start']:g} -> {preset['stage2_lr_end']:g}",
            "soft_time_cap_s": preset.get("stage2_time_cap"),
        },
        "stage3": {
            "rows_cap": preset["stage3_rows"],
            "harvested_pairs": len(stage3_pairs),
            "lr": f"{preset['stage3_lr_start']:g} -> {preset['stage3_lr_end']:g}",
            "simpo": f"beta={preset['simpo_beta']} gamma={preset['simpo_gamma']} "
                     f"anchor={preset['simpo_sft_anchor']}",
            "soft_time_cap_s": preset.get("stage3_time_cap"),
        },
        "banned_benchmark_strings": len(banned),
        "estimated_cost_usd": {
            "smoke": 0.04, "proto_300k": 0.55, "proto_400k": 0.95,
        }.get(args.preset),
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0

    if modal is None:
        print(
            "error: the 'modal' package is not installed locally. "
            "Run: pip install modal && modal token new",
            file=sys.stderr,
        )
        return 2

    with modal.enable_output(), _app.run():
        chunks = train_and_export.remote_gen(
            args.preset, list(banned), stage3_pairs, tag,
            budget_seconds=int(preset["timeout"]),
        )
        result = consume_artifact_stream(chunks, args.out_dir, tag)
    print(json.dumps({
        "written": result["files"],
        "metrics": result["metrics_path"],
        "estimated_cost_usd": result["metrics"].get("estimated_cost_usd"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
