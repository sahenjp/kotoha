"""Standalone Colab A100/L4 trainer for ``Kotoha-LFM2-350M-v2``.

One file, no repository imports, no persistent-storage SDK: upload it to
``/content/kotoha_v2/`` on a fresh Colab VM next to ``banned_strings.json`` and
``stage3_hard_negatives.jsonl.gz`` and run it::

    python /content/kotoha_v2/colab_train_kotoha_v2.py --preset v2_a100_6m

What it does
------------

* **Base model** ``LiquidAI/LFM2-350M-ENJP-MT`` (``BOS=1``, ``eos=<|im_end|>``
  read dynamically from the tokenizer -- never hardcoded). Upstream LFM2 is a
  bilingual EN/JP model, so Stage 1 starts from a much better Japanese prior
  than a monolingual checkpoint would.

* **KotohaV1 prompts**, byte-identical to ``crates/kotoha-neural/src/prompt.rs``:

  - ``<app:{domain}><ctx>{ctx}<in>{KATAKANA}<out>{output}`` when rag is empty
  - ``<app:{domain}><rag:{rag}><ctx>{ctx}<in>{KATAKANA}<out>{output}`` otherwise
  - empty domain renders as ``generic``; katakana comes from
    :func:`hira_to_kata` (shift ``+0x60`` for U+3041..U+3096 plus ``ゝ``/``ゞ``,
    then NFC -- the same shift-then-NFC order as ``kotoha_core::romaji``).
  - the prompt is tokenized with ``add_special_tokens=True`` (BOS), the target
    with ``add_special_tokens=False`` + ``tokenizer.eos_token_id``, and every
    prompt position is ``-100`` in ``labels``.

* **Completion-only cross entropy** (:func:`completion_only_ce_loss`): runs the
  transformer trunk once, keeps only the hidden states at completion positions,
  and projects *those* through ``lm_head``. A 192-token example with a 20-token
  completion computes 10% of the vocabulary logits, which is ~5x less ``lm_head``
  work than the stock ``model(...).loss`` path.

* **Streaming with a background prefetch queue**: :class:`PrefetchBatcher`
  streams ``Miwa-Keita/zenz-v2.5-dataset`` (``train_wikipedia.jsonl`` 50% +
  ``train_llm-jp-corpus-v3.jsonl`` 50%), resumes HTTP ranges after CDN faults,
  filters contamination, tokenizes, length-buckets and pushes ready micro-batches
  through ``queue.Queue(maxsize=32)`` so the GPU never waits on the CPU.

* **Zero contamination**: every row -- training *and* dev -- is dropped when its
  reading or output matches any normalized string in ``banned_strings.json``
  (AJIMEE-Bench + ``kotoha_hard``). The held-out ``dev_500`` set is reserved
  before Stage 1 and its row keys are banned from every later stream.

* **3-stage curriculum**: general SFT with code-mix, anti-forgetting polish with
  80% real replay plus history-retention / negative-interference / app-register /
  clipboard-rag synthesis, then real-Mozc hard-negative SimPO with a strong NLL
  anchor on the chosen completion. ``ckpt_stage2`` and ``ckpt_stage3`` are
  compared on ``dev_500`` and the winner is exported.

* **In-VM GGUF export**: builds ``llama-quantize`` and ``llama-completion`` (CPU,
  no curl), converts the winning checkpoint to f16, quantizes Q4_K_M and Q8_0,
  runs 10 greedy sanity prompts and writes a SHA-256 metrics JSON.

Publishing is deliberately out of scope: this script trains and exports; it does
not upload anything.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import itertools
import json
import math
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

__all__ = [
    "BASE_MODEL",
    "SHARD_FILES",
    "PRESETS",
    "MAX_SEQ_LEN",
    "MEGA_BUCKET",
    "QUEUE_MAXSIZE",
    "hira_to_kata",
    "kata_to_hira",
    "normalize_text",
    "format_kotoha_prompt",
    "validate_prompt_style",
    "prompt_adds_bos",
    "stop_strings_for_prompt_style",
    "prompt_overhead_chars",
    "gguf_output_stem",
    "format_rag_entry",
    "truncate_at_stop",
    "build_banned_strings",
    "is_contaminated",
    "dev_key",
    "load_banned_strings",
    "iter_hf_stream_rows",
    "iter_balanced_ctx_rows",
    "record_from_row",
    "reserve_dev_set",
    "iter_stage1_records",
    "iter_stage2_records",
    "iter_stage3_records",
    "build_code_mix_records",
    "iter_stage2_synthetic",
    "reserve_stage2_dev",
    "load_stage3_pairs",
    "encode_sft_example",
    "truncate_sft_example",
    "bucket_micro_batches",
    "cosine_lr_lambda",
    "collate_sft",
    "completion_only_ce_loss",
    "PrefetchBatcher",
    "SftBatcher",
    "PairBatcher",
    "interleave_prefetchers",
    "char_error_rate",
    "evaluate_dev",
    "select_best_checkpoint",
    "validate_preset",
    "Budget",
    "main",
]

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

#: Upstream bilingual EN/JP checkpoint; override with ``--base-model``.
BASE_MODEL = "LiquidAI/LFM2-350M-ENJP-MT"
DATASET_REPO = "Miwa-Keita/zenz-v2.5-dataset"
WIKI_FILE = "train_wikipedia.jsonl"
CORPUS_FILE = "train_llm-jp-corpus-v3.jsonl"
#: Stage 1 / Stage 2 replay shards, streamed 50/50 in round-robin order.
SHARD_FILES: tuple[str, ...] = (WIKI_FILE, CORPUS_FILE)
HF_RESOLVE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{file}"

#: Colab upload target; the two data files are expected to sit next to us.
CONTENT_DIR = Path(os.environ.get("KOTOHA_V2_DIR", "/content/kotoha_v2"))
BANNED_FILENAME = "banned_strings.json"
STAGE3_FILENAME = "stage3_hard_negatives.jsonl.gz"
DEFAULT_OUT_DIR = CONTENT_DIR / "out"
DEFAULT_WORK_DIR = CONTENT_DIR / "work"

LLAMA_CPP_GIT = "https://github.com/ggml-org/llama.cpp"

#: Sequence cap; the completion is always kept and left context is trimmed.
MAX_SEQ_LEN = 192
#: Records that get sorted by length before being sliced into micro-batches.
MEGA_BUCKET = 4096
#: Bound on the hand-off queue (micro-batches), i.e. CPU-ahead of the GPU.
QUEUE_MAXSIZE = 32
#: Character budget for the prompt overhead (1 char ~ 1 token in Japanese).
INPUT_BUDGET_CHARS = 512
#: Rows with a longer reading than this are dropped as unusable.
MAX_READING_CHARS = 160
#: A100-class VRAM threshold; at or above it the preset shape is kept as-is.
LARGE_GPU_VRAM_GB = 38.0
#: Below this VRAM threshold the run needs activation checkpointing and 8-bit AdamW.
TINY_GPU_VRAM_GB = 12.0
#: Micro-batch that fits a 24 GB L4 at 192 tokens.
SMALL_GPU_MICRO_BATCH = 32
#: Micro-batch used as the automatic ceiling on an 8 GB consumer GPU.
TINY_GPU_MICRO_BATCH = 16
#: SimPO scores chosen and rejected in one step, so Stage 3 halves its shape here.
STAGE3_SIMPO_VRAM_GB = 28.0

#: Tokenizer workers would deadlock the prefetch thread with the fast tokenizer.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

#: Guards concurrent use of one ``tokenizers`` backend from two threads.
_TOKENIZER_LOCK = threading.Lock()


# --------------------------------------------------------------------------
# KotohaV1 text formatting (byte-identical to the Rust crate)
# --------------------------------------------------------------------------

#: Hiragana (U+3041..U+3096) shifted by ``+0x60`` into katakana.
_HIRA_TO_KATA: dict[int, int] = {code: code + 0x60 for code in range(0x3041, 0x3097)}
#: Iteration marks sit outside that range but shift the same way in Rust.
_HIRA_TO_KATA |= {ord("ゝ"): ord("ヽ"), ord("ゞ"): ord("ヾ")}
_KATA_TO_HIRA: dict[int, int] = {kata: hira for hira, kata in _HIRA_TO_KATA.items()}

PROMPT_IN_TAG = "<in>"
PROMPT_OUT_TAG = "<out>"
DEFAULT_DOMAIN = "generic"
PROMPT_STYLE_KOTOHA_V1 = "kotoha-v1"
PROMPT_STYLE_ZENZ_KOTOHA = "zenz-kotoha"
PROMPT_STYLES: tuple[str, ...] = (PROMPT_STYLE_KOTOHA_V1, PROMPT_STYLE_ZENZ_KOTOHA)
ZENZ_INPUT_TOKEN = "\uEE00"
ZENZ_OUTPUT_TOKEN = "\uEE01"
ZENZ_CONTEXT_TOKEN = "\uEE02"
ZENZ_METADATA_TOKEN = "\uEE03"

#: Stop strings used to cut a generated continuation (mirrors ``PromptFormat``).
KOTOHA_STOP_STRINGS: tuple[str, ...] = (
    "<|end_of_text|>",
    "<|im_end|>",
    "\n",
    "<app:",
    "<rag:",
    "<ctx>",
    "<in>",
    "<out>",
)

#: Zenzai v3 stop strings (mirrors ``PromptFormat::ZenzV3``).
ZENZ_KOTOHA_STOP_STRINGS: tuple[str, ...] = (
    ZENZ_INPUT_TOKEN,
    ZENZ_OUTPUT_TOKEN,
    ZENZ_CONTEXT_TOKEN,
    "\n",
    "</s>",
)


def hira_to_kata(text: str) -> str:
    """Hiragana -> katakana, exactly like ``kotoha_core::romaji::hira_to_kata``.

    Shift first, then compose dakuten/handakuten exactly like Rust ``compose_mark``
    and finish with NFC. The order matters for readings such as ``わ`` + U+3099:
    hiragana has no precomposed ``wa``+dakuten, so the pair only folds into ``ヷ``
    once the base character has been shifted to katakana. Halfwidth ``ﾞ``/``ﾟ``
    compose only after a voiceable kana; otherwise the mark is preserved verbatim.
    """
    pieces: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        codepoint = ord(char)
        mapped = chr(_HIRA_TO_KATA.get(codepoint, codepoint))
        mark = text[index + 1] if index + 1 < len(text) else ""
        if mark in {"\u3099", "\uff9e"}:
            voiced = ""
            if mapped == "ウ":
                voiced = "ヴ"
            elif mapped in {"ワ", "ヰ", "ヱ", "ヲ"}:
                voiced = {"ワ": "ヷ", "ヰ": "ヸ", "ヱ": "ヹ", "ヲ": "ヺ"}[mapped]
            elif mapped == "ヽ":
                voiced = "ヾ"
            elif mapped in "カキクケコサシスセソタチツテトハヒフヘホ":
                voiced = chr(ord(mapped) + 1)
            if voiced:
                pieces.append(voiced)
                index += 2
                continue
        elif mark in {"\u309a", "\uff9f"} and mapped in "ハヒフヘホ":
            pieces.append(chr(ord(mapped) + 2))
            index += 2
            continue
        pieces.append(mapped)
        index += 1
    return unicodedata.normalize("NFC", "".join(pieces))


def kata_to_hira(text: str) -> str:
    """Katakana -> hiragana (used for clipboard ``reading=surface`` hints)."""
    return text.translate(_KATA_TO_HIRA)


def normalize_text(text: str) -> str:
    """Canonical form used on both sides of a contamination comparison."""
    return unicodedata.normalize("NFKC", text).strip()


def validate_prompt_style(prompt_style: str) -> str:
    """Return a supported prompt style or raise a clear error."""
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"unknown prompt style {prompt_style!r}; choose from {PROMPT_STYLES}")
    return prompt_style


def prompt_adds_bos(prompt_style: str) -> bool:
    """Whether the prompt family prepends BOS during tokenization."""
    return validate_prompt_style(prompt_style) == PROMPT_STYLE_KOTOHA_V1


def stop_strings_for_prompt_style(prompt_style: str) -> tuple[str, ...]:
    """Stop strings matching the selected inference prompt family."""
    validate_prompt_style(prompt_style)
    return (
        KOTOHA_STOP_STRINGS if prompt_style == PROMPT_STYLE_KOTOHA_V1
        else ZENZ_KOTOHA_STOP_STRINGS
    )


def format_kotoha_prompt(
    *,
    domain: str = DEFAULT_DOMAIN,
    rag: str = "",
    left_ctx: str = "",
    reading: str,
    target: str = "",
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> str:
    """Render one training/inference prompt (optionally with a suffix ``target``).

    The default is byte-identical KotohaV1. ``zenz-kotoha`` uses Zenzai's native
    private-use control tokens and always writes the context token, matching
    ``PromptFormat::ZenzV3`` even when the context itself is empty.
    """
    validate_prompt_style(prompt_style)
    if prompt_style == PROMPT_STYLE_ZENZ_KOTOHA:
        meta_parts: list[str] = []
        if domain and domain != DEFAULT_DOMAIN:
            meta_parts.append(f"app={domain}")
        if rag:
            meta_parts.append(f"rag={rag}")
        metadata = (
            ZENZ_METADATA_TOKEN + ";".join(meta_parts) if meta_parts else ""
        )
        rendered = (
            metadata + ZENZ_CONTEXT_TOKEN + left_ctx
            + ZENZ_INPUT_TOKEN + reading + ZENZ_OUTPUT_TOKEN
        )
        return rendered + target if target else rendered

    parts = [f"<app:{domain or DEFAULT_DOMAIN}>"]
    if rag:
        parts.append(f"<rag:{rag}>")
    parts.append(f"<ctx>{left_ctx}{PROMPT_IN_TAG}{reading}{PROMPT_OUT_TAG}")
    if target:
        parts.append(target)
    return "".join(parts)


def prompt_overhead_chars(
    *,
    domain: str = DEFAULT_DOMAIN,
    rag: str = "",
    reading: str,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> int:
    """Fixed prompt-character overhead with an empty left context."""
    return len(format_kotoha_prompt(
        domain=domain, rag=rag, left_ctx="", reading=reading, prompt_style=prompt_style,
    ))


def format_rag_entry(reading: str, surface: str) -> str:
    """Clipboard hint in the ``<rag:...>`` layout: hiragana key ``=`` surface."""
    return f"{reading.strip().translate(_KATA_TO_HIRA)}={surface}"


def truncate_at_stop(
    text: str,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> str:
    """Cut ``text`` at the earliest stop string for the prompt family."""
    stops = stop_strings_for_prompt_style(prompt_style)
    cuts = [index for index in (text.find(stop) for stop in stops) if index >= 0]
    return text[: min(cuts)] if cuts else text


# --------------------------------------------------------------------------
# Zero-contamination filter
# --------------------------------------------------------------------------


def _collect_strings(node: Any, out: list[str] | None = None) -> list[str]:
    """Flatten every string in a nested JSON value (ints and nulls dropped)."""
    out = [] if out is None else out
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, dict):
        for value in node.values():
            _collect_strings(value, out)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _collect_strings(item, out)
    return out


def build_banned_strings(data: Any) -> frozenset[str]:
    """Normalized banned set from already-parsed ``banned_strings.json`` data.

    Accepts a bare list of benchmark strings as well as the richer objects
    (``{"ajimee": [...], "kotoha_hard": [...], "count": 1077}``) so the file can
    grow fields without breaking the trainer.
    """
    strings = [normalize_text(text) for text in _collect_strings(data)]
    banned = frozenset(text for text in strings if text)
    if not banned:
        raise ValueError(
            "banned string set is empty; refusing to train on contamination-by-assumption"
        )
    return banned


def load_banned_strings(path: str | os.PathLike[str]) -> frozenset[str]:
    """Load and normalize the benchmark strings that must never be trained on."""
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"banned string set not found: {resolved} "
            f"(upload {BANNED_FILENAME} next to this script)"
        )
    opener = gzip.open if str(resolved).endswith(".gz") else open
    with opener(resolved, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        return build_banned_strings(json.load(handle))


def is_contaminated(reading: str, output: str, banned: frozenset[str]) -> bool:
    """True when the reading or the output exactly matches a benchmark string."""
    if reading:
        key = normalize_text(reading)
        if (
            key in banned
            or hira_to_kata(key) in banned
            or key.translate(_KATA_TO_HIRA) in banned
        ):
            return True
    return bool(output) and normalize_text(output) in banned


def dev_key(reading: str, output: str) -> str:
    """Stable identity of a corpus row; used to ban held-out rows from training.

    Readings are canonicalized to katakana before hashing so hiragana and
    katakana spellings of the same dev row collapse to one held-out key.
    """
    payload = f"{hira_to_kata(normalize_text(reading))}\t{normalize_text(output)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Synthetic pools (pure data; the generators below only sample from these)
# --------------------------------------------------------------------------

#: 96 surname/given-name readings with deliberately rare kanji spellings.
NAME_POOL: tuple[tuple[str, str], ...] = (
    ("かなえ", "佳苗"), ("わたなべ", "渡邊"), ("あらい", "荒井"), ("きくち", "菊池"),
    ("ひろし", "寛"), ("さとみ", "里美"), ("たけし", "武"), ("ゆみ", "弓美"),
    ("かおる", "薫"), ("まこと", "誠"), ("はるき", "晴樹"), ("あきら", "明"),
    ("よしこ", "佳子"), ("せいじ", "誠二"), ("みほ", "美穂"), ("りょうすけ", "涼介"),
    ("たかはし", "高橋"), ("さとう", "佐藤"), ("すずき", "鈴木"), ("たなか", "田中"),
    ("いとう", "伊藤"), ("やまだ", "山田"), ("なかむら", "中村"), ("こばやし", "小林"),
    ("かとう", "加藤"), ("よしだ", "吉田"), ("やまもと", "山本"), ("おかだ", "岡田"),
    ("まつもと", "松本"), ("いのうえ", "井上"), ("きむら", "木村"), ("はやし", "林"),
    ("さいとう", "斎藤"), ("しみず", "清水"), ("やまぐち", "山口"), ("もり", "森"),
    ("いけだ", "池田"), ("はしもと", "橋本"), ("いしかわ", "石川"), ("おがわ", "小川"),
    ("ふじた", "藤田"), ("ごとう", "後藤"), ("おかざき", "岡崎"), ("むらかみ", "村上"),
    ("さかもと", "坂本"), ("えんどう", "遠藤"), ("あおき", "青木"), ("ふじい", "藤井"),
    ("にしむら", "西村"), ("ふくた", "福田"), ("おおた", "太田"), ("みうら", "三浦"),
    ("ふじわら", "藤原"), ("おかもと", "岡本"), ("まつだ", "松田"), ("なかがわ", "中川"),
    ("なかじま", "中島"), ("はら", "原"), ("おの", "小野"), ("たむら", "田村"),
    ("たけうち", "竹内"), ("かねこ", "金子"), ("わだ", "和田"), ("なかやま", "中山"),
    ("いした", "石田"), ("うえた", "上田"), ("もりた", "森田"), ("はせがわ", "長谷川"),
    ("しばた", "柴田"), ("さくらい", "桜井"), ("きのした", "木下"), ("まえた", "前田"),
    ("ふじもと", "藤本"), ("おかべ", "岡部"), ("すぎやま", "杉山"), ("なりた", "成田"),
    ("まつお", "松尾"), ("こいけ", "小池"), ("ほそかわ", "細川"), ("あさの", "浅野"),
    ("くどう", "工藤"), ("なかざわ", "中沢"), ("ひろた", "広田"), ("みやざき", "宮崎"),
    ("いまい", "今井"), ("おおの", "大野"), ("つじ", "辻"), ("ほんだ", "本田"),
    ("いわさき", "岩崎"), ("くろだ", "黒田"), ("まつうら", "松浦"), ("あべ", "阿部"),
    ("すぎもと", "杉本"), ("おおつか", "大塚"), ("かんだ", "神田"), ("よこやま", "横山"),
)

#: Follow-up frames reused around a name corrected in an earlier turn.
RETENTION_FRAMES: tuple[tuple[str, str], ...] = (
    ("さんにれんらくする", "さんに連絡する"),
    ("さんにはいしゃをたのむ", "さんに配車を頼む"),
    ("さまへおれいもうしあげます", "様へお礼申し上げます"),
    ("にけんしゅうのあんないをだす", "に研修の案内を出す"),
    ("とのかいぎをとりまとめる", "との会議を取りまとめる"),
    ("がプロジェクトをひきいる", "がプロジェクトを率いる"),
    ("へのしんせいしょをていしゅつ", "への申請書を提出"),
    ("さんとでんわではなした", "さんと電話で話した"),
    ("さんにあとでおくります", "さんにあとで送ります"),
    ("さんからへんしんがきた", "さんから返信がきた"),
    ("さんをしょうかいします", "さんを紹介します"),
    ("におつたえください", "にお伝えください"),
)

#: Numeric date frames: digits survive the kana round trip untouched.
NUMERIC_DATE_POOL: tuple[tuple[str, str], ...] = (
    ("2024ねん4がつ15にち", "2024年4月15日"),
    ("2025ねん12がつ1にち", "2025年12月1日"),
    ("2023ねん11がつ3にち", "2023年11月3日"),
    ("2026ねん1がつ9にち", "2026年1月9日"),
    ("2024ねん8がつ20にち", "2024年8月20日"),
    ("2022ねん2がつ28にち", "2022年2月28日"),
    ("2027ねん6がつ30にち", "2027年6月30日"),
    ("2021ねん7がつ7にち", "2021年7月7日"),
    ("15じ30ふんのたいおう", "15時30分の対応"),
    ("9がつから12がつまで", "9月から12月まで"),
    ("3がつ1にちにひっこし", "3月1日に引っ越し"),
    ("24にちのしめきり", "24日の締め切り"),
)

#: Inflected verb forms whose kanji differs from an earlier corrected name.
INFLECTED_VERB_POOL: tuple[tuple[str, str], ...] = (
    ("ゆめをかなえる", "夢を叶える"),
    ("ゆめをかなえます", "夢を叶えます"),
    ("ゆめをかなえて", "夢を叶えて"),
    ("ふくをあらい", "服を洗い"),
    ("ふくをあらいます", "服を洗います"),
    ("ふくをあらって", "服を洗って"),
    ("けいかくをたてる", "計画を立てる"),
    ("けいかくをたてます", "計画を立てます"),
    ("けいかくをたてて", "計画を立てて"),
    ("しりょうをなおす", "資料を直す"),
    ("しりょうをなおします", "資料を直します"),
    ("しりょうをなおして", "資料を直して"),
)

#: Negative-interference entries: a corrected name plus homophone verb stems.
INTERFERENCE_POOL: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    ("カナエ", "佳苗", (
        ("ゆめをかなえる", "夢を叶える"),
        ("ゆめをかなえます", "夢を叶えます"),
        ("ゆめをかなえて", "夢を叶えて"),
    )),
    ("アライ", "荒井", (
        ("ふくをあらい", "服を洗い"),
        ("ふくをあらいます", "服を洗います"),
        ("ふくをあらって", "服を洗って"),
    )),
    ("キコウ", "気孔", (
        ("きこうにはいぞんしない", "機構に依存しない"),
        ("きこうをかいぜんする", "機構を改善する"),
        ("きこうにそってうごく", "機構に沿って動く"),
    )),
    ("ホンブ", "本部", (
        ("ほんをよむ", "本を読む"),
        ("ほんをよみます", "本を読みます"),
        ("ほんをよんで", "本を読んで"),
    )),
    ("セイサン", "精算", (
        ("ぶひんをせいさんする", "部品を生産する"),
        ("せいさんりょくをあげる", "生産力を上げる"),
    )),
    ("カンリ", "管理", (
        ("けいやくのかんりょう", "契約の完了"),
        ("しごとのかんりょうをめざす", "仕事の完了を目指す"),
    )),
    ("シメキリ", "締切", (
        ("しめきりをまもる", "締め切りを守る"),
        ("しめきりをのばす", "締め切りを延ばす"),
    )),
    ("コウセイ", "校正", (
        ("ぶんしょうをこうせいする", "文章を校正する"),
        ("こうせいずみのげんこう", "校正済みの原稿"),
    )),
)

#: ``<app:...>`` register contrast sentences, keyed by domain.
REGISTER_POOL: dict[str, tuple[tuple[str, str], ...]] = {
    "code": (
        ("ぎっとでこみっとする", "gitでコミットする"),
        ("ぷるりくえすとをなげる", "プルリクエストを投げる"),
        ("でばっぐろぐをはる", "デバッグログをはる"),
        ("かんきょうへんすうをよみこむ", "環境変数を読み込む"),
        ("てすとがしっぱいした", "テストが失敗した"),
        ("りりーすぶらんちをきる", "リリースブランチを切る"),
        ("びるどがとおった", "ビルドが通った"),
        ("まーじこんふりくとをかいしょうする", "マージコンフリクトを解消する"),
    ),
    "chat": (
        ("あとでれんらくするね", "あとで連絡するね"),
        ("ありがとー！たすかった", "ありがとう！助かった"),
        ("ごめん、まちがえておくった", "ごめん、間違えて送った"),
        ("それなー、わかる", "それなー、分かる"),
        ("らいしゅうあおうよ", "来週会おうよ"),
    ),
    "mail": (
        ("いつもおせわになっております", "いつもお世話になっております"),
        ("ごへんとういたします", "ご返答いたします"),
        ("よろしくおねがいいたします", "よろしくお願いいたします"),
        ("けんめいはへんこうしました", "件名は変更しました"),
        ("まちがいがございましたらおしらせください", "間違いがございましたらお知らせください"),
    ),
    "terminal": (
        ("えらーがでてとまりました", "エラーが出て止まりました"),
        ("こまんどがみつかりません", "コマンドが見つかりません"),
        ("ぱーみっしょんがきょひされました", "パーミッションが拒否されました"),
        ("ろぐをさいごまでみる", "ログを最後まで見る"),
        ("ぷろせすをきる", "プロセスを切る"),
    ),
}

#: Clipboard proper nouns: ``(rag reading, rag surface, reading, target)``.
RAG_PROPER_NOUN_POOL: tuple[tuple[str, str, str, str], ...] = (
    ("ネクストビット", "ネクストビット", "ネクストビットをさんしょうする", "ネクストビットを参照する"),
    ("アビーム", "アビーム", "アビームにれんらくした", "アビームに連絡した"),
    ("リベロソウケン", "リベロ総研", "リベロそうけんにきいた", "リベロ総研に聞いた"),
    ("カルテ", "KARTE", "プレイドのカルテをみた", "プレイドのKARTEを見た"),
    (
        "サクラインターネット", "さくらインターネット",
        "さくらインターネットのたてものをかくにんした", "さくらインターネットの建物を確認した",
    ),
    ("スピーダ", "SPEEDA", "スピーダでちょうさした", "SPEEDAで調査した"),
    ("フリー", "freee", "フリーでしんせいした", "freeeで申請した"),
    ("マネーフォワード", "マネーフォワード", "マネーフォワードのうりあげ", "マネーフォワードの売上"),
    ("ギットハブ", "GitHub", "ギットハブにぷっしゅした", "GitHubにプッシュした"),
    ("クラウドエム", "CloudM", "クラウドエムのけいやく", "CloudMの契約"),
    ("トヨタジドウシャ", "トヨタ自動車", "トヨタじどうしゃのかぶか", "トヨタ自動車の株価"),
    ("ソニーグループ", "ソニーグループ", "ソニーグループのけつさん", "ソニーグループの決算"),
    ("ミツイブッサン", "三井物産", "みついぶっさんのていあん", "三井物産の提案"),
    ("ニッケイ", "日経", "ニッケイのにゅーす", "日経のニュース"),
    ("ドコモ", "ドコモ", "ドコモのりょうきん", "ドコモの料金"),
)

#: Mixed EN/JP loanwords: ``(katakana reading, ASCII spelling)``.
CODE_MIX_LOANWORDS: tuple[tuple[str, str], ...] = (
    ("ギット", "git"), ("パイソン", "Python"), ("ラスト", "Rust"), ("ゴー", "Go"),
    ("タイプスクリプト", "TypeScript"), ("ジャバスクリプト", "JavaScript"),
    ("ドッカー", "Docker"), ("クーベルネテス", "Kubernetes"), ("ジラ", "Jira"),
    ("スラック", "Slack"), ("ポストグレス", "PostgreSQL"), ("レディス", "Redis"),
    ("グラファナ", "Grafana"), ("テラフォーム", "Terraform"), ("アンシブル", "Ansible"),
    ("パンダス", "pandas"), ("ナンパイ", "NumPy"), ("パイトーチ", "PyTorch"),
    ("トランスフォーマーズ", "Transformers"), ("ギットハブ", "GitHub"),
    ("ギットラボ", "GitLab"), ("サークルシーアイ", "CircleCI"),
    ("エヌジーエヌエックス", "nginx"), ("ポストマン", "Postman"),
    ("エスキューエルライト", "SQLite"), ("カフカ", "Kafka"),
)

#: Reading and target templates sharing the loanword slot.
CODE_MIX_TEMPLATES: tuple[tuple[str, str], ...] = (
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
)

#: Left-context pool; the empty string is repeated to weight ``no_ctx`` higher.
CODE_MIX_CTX_POOL: tuple[str, ...] = (
    "", "", "",
    "前のコミットで壊れた", "さっきのレビューで指摘された", "ローカルでは動くのに",
    "CIでだけ失敗する", "昨日のリリース以降", "マージした直後に",
    "ローカルの", "ステージングの", "本番の", "開発環境の",
    "新しいターミナルで", "コンテナの中で", "このブランチでは",
)

#: Stage 2 synthetic families.
STAGE2_FAMILIES: tuple[str, ...] = ("retention", "interference", "register", "rag")


def trim_left_ctx_chars(left_ctx: str, *, budget_chars: int, overhead_chars: int) -> str:
    """Keep the rightmost part of ``left_ctx`` that fits the prompt budget."""
    if overhead_chars + len(left_ctx) <= budget_chars:
        return left_ctx
    keep = max(0, budget_chars - overhead_chars)
    return left_ctx[-keep:] if keep else ""


def _cycle_shuffled(items: Sequence[Any], rng: random.Random) -> Iterator[Any]:
    """Endlessly reshuffle ``items``; keeps synthetic generation memory-flat."""
    while True:
        order = list(items)
        rng.shuffle(order)
        yield from order


def build_code_mix_records(
    total: int,
    seed: int,
    banned: frozenset[str],
    *,
    held_out_keys: frozenset[str] = frozenset(),
    budget_chars: int = INPUT_BUDGET_CHARS,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> Iterator[dict[str, Any]]:
    """Synthetic mixed EN/JP developer pairs; a generator, not a materialized list.

    Cycles over the (loanword x template x context) product, so producing
    100,000 rows costs a constant amount of memory.
    """
    if total <= 0:
        return
    rng = random.Random(seed)
    product = [
        (kata, ascii_word, reading_tpl, target_tpl, ctx)
        for (kata, ascii_word) in CODE_MIX_LOANWORDS
        for (reading_tpl, target_tpl) in CODE_MIX_TEMPLATES
        for ctx in CODE_MIX_CTX_POOL
    ]
    emitted = 0
    while emitted < total:
        for kata, ascii_word, reading_tpl, target_tpl, ctx in _cycle_shuffled(product, rng):
            reading = hira_to_kata(reading_tpl.format(kata))
            target = target_tpl.format(ascii_word)
            if is_contaminated(reading, target, banned):
                continue
            if held_out_keys and dev_key(reading, target) in held_out_keys:
                continue
            overhead = prompt_overhead_chars(
                domain="code", rag="", reading=reading, prompt_style=prompt_style,
            )
            left_ctx = trim_left_ctx_chars(
                ctx, budget_chars=budget_chars, overhead_chars=overhead,
            )
            yield {
                "prompt": format_kotoha_prompt(
                    domain="code", rag="", left_ctx=left_ctx, reading=reading,
                    prompt_style=prompt_style,
                ),
                "completion": target,
                "family": "code_mix",
                "with_ctx": bool(left_ctx),
            }
            emitted += 1
            if emitted >= total:
                return


def _stage2_record(
    family: str,
    rng: random.Random,
    banned: frozenset[str],
    *,
    budget_chars: int = INPUT_BUDGET_CHARS,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> tuple[dict[str, Any], str, str] | None:
    """Build one Stage 2 synthetic record plus its raw reading/target identity."""
    if family == "retention":
        kata, kanji = rng.choice(NAME_POOL)
        history = [kanji]
        extra = rng.choice(NAME_POOL)
        if extra[1] != kanji:
            history.append(extra[1])
        if rng.random() < 0.3:
            history.append(rng.choice(NUMERIC_DATE_POOL)[1])
        suffix_r, suffix_t = (
            rng.choice(INFLECTED_VERB_POOL) if rng.random() < 0.25
            else rng.choice(RETENTION_FRAMES)
        )
        reading = kata + suffix_r
        target = kanji + suffix_t
        domain = rng.choice(("chat", "mail", DEFAULT_DOMAIN))
        rag = ""
        left_ctx = "\n".join(history)
    elif family == "interference":
        name_kata, name_kanji, forms = rng.choice(INTERFERENCE_POOL)
        reading, target = rng.choice(forms)
        rag = format_rag_entry(name_kata, name_kanji) if rng.random() < 0.5 else ""
        left_ctx = name_kanji if rng.random() < 0.7 else ""
        domain = DEFAULT_DOMAIN
    elif family == "register":
        domain = rng.choice(tuple(REGISTER_POOL))
        reading, target = rng.choice(REGISTER_POOL[domain])
        rag = ""
        left_ctx = rng.choice(REGISTER_POOL[domain])[1] if rng.random() < 0.4 else ""
    elif family == "rag":
        rag_reading, rag_surface, reading, target = rng.choice(RAG_PROPER_NOUN_POOL)
        domain = rng.choice(("chat", "code", "mail"))
        rag = format_rag_entry(rag_reading, rag_surface)
        left_ctx = ""
    else:  # pragma: no cover - guarded by STAGE2_FAMILIES
        raise ValueError(f"unknown Stage 2 family: {family}")

    if is_contaminated(reading, target, banned):
        return None
    reading_katakana = hira_to_kata(reading)
    if len(reading_katakana) > MAX_READING_CHARS:
        return None
    overhead = prompt_overhead_chars(
        domain=domain, rag=rag, reading=reading_katakana, prompt_style=prompt_style,
    )
    left_ctx = trim_left_ctx_chars(
        left_ctx, budget_chars=budget_chars, overhead_chars=overhead,
    )
    return (
        {
            "prompt": format_kotoha_prompt(
                domain=domain, rag=rag, left_ctx=left_ctx, reading=reading_katakana,
                prompt_style=prompt_style,
            ),
            "completion": target,
            "family": family,
            "with_ctx": bool(left_ctx),
        },
        reading,
        target,
    )


def _iter_stage2_synthetic_with_source(
    family: str,
    count: int,
    *,
    seed: int,
    banned: frozenset[str],
    exclude_keys: frozenset[str] = frozenset(),
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> Iterator[tuple[dict[str, Any], str, str]]:
    """Yield synthetic records with their raw reading/target identity."""
    if count <= 0:
        return
    rng = random.Random(f"{seed}:{family}")
    emitted = 0
    attempts = 0
    max_attempts = max(count * 40, 1000)
    while emitted < count and attempts < max_attempts:
        attempts += 1
        built = _stage2_record(family, rng, banned, prompt_style=prompt_style)
        if built is None:
            continue
        record, reading, target = built
        if exclude_keys and dev_key(reading, target) in exclude_keys:
            continue
        yield record, reading, target
        emitted += 1


def iter_stage2_synthetic(
    family: str,
    count: int,
    *,
    seed: int,
    banned: frozenset[str],
    exclude_keys: frozenset[str] = frozenset(),
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> Iterator[dict[str, Any]]:
    """Yield ``count`` Stage 2 synthetic records of one family.

    Records whose raw ``reading``/``target`` key is in ``exclude_keys`` are
    skipped, which is how the Stage 2 dev set is kept out of training.
    """
    for record, _reading, _target in _iter_stage2_synthetic_with_source(
        family, count, seed=seed, banned=banned, exclude_keys=exclude_keys,
        prompt_style=prompt_style,
    ):
        yield record


def reserve_stage2_dev(
    per_family: int,
    *,
    seed: int,
    banned: frozenset[str],
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Hold out ``per_family`` synthetic records per family for Stage 2 dev scoring."""
    items: list[dict[str, Any]] = []
    keys: set[str] = set()
    for offset, family in enumerate(STAGE2_FAMILIES):
        generator = _iter_stage2_synthetic_with_source(
            family, per_family, seed=seed + 7919 * (offset + 1), banned=banned,
            prompt_style=prompt_style,
        )
        for record, reading, target in generator:
            key = dev_key(reading, target)
            if key in keys:
                continue
            keys.add(key)
            items.append({
                "prompt": record["prompt"],
                "target": record["completion"],
                "family": record["family"],
                "with_ctx": record["with_ctx"],
            })
    return items, frozenset(keys)


# --------------------------------------------------------------------------
# Tokenization, truncation, bucketing, schedules
# --------------------------------------------------------------------------


def resolve_eos_token_id(tokenizer: Any) -> int:
    """Read ``eos_token_id`` from the tokenizer; never assume ``2`` or ``7``."""
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        raise ValueError("tokenizer must expose an integer eos_token_id")
    return int(eos)


def encode_sft_example(
    tokenizer: Any,
    prompt: str,
    target: str,
    *,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> dict[str, list[int]]:
    """Tokenize one example with prompt positions masked to ``-100``.

    KotohaV1 prompts take the tokenizer BOS; Zenz-style prompts do not. The
    target is always tokenized with ``add_special_tokens=False`` and followed by
    exactly one explicit ``tokenizer.eos_token_id``.
    """
    eos_token_id = resolve_eos_token_id(tokenizer)
    add_special_tokens = prompt_adds_bos(prompt_style)
    with _TOKENIZER_LOCK:
        prompt_ids = list(tokenizer(prompt, add_special_tokens=add_special_tokens)["input_ids"])
        target_ids = list(tokenizer(target, add_special_tokens=False)["input_ids"])
    input_ids = prompt_ids + target_ids + [eos_token_id]
    labels = [-100] * len(prompt_ids) + target_ids + [eos_token_id]
    return {"input_ids": input_ids, "labels": labels, "prompt_len": len(prompt_ids)}


def truncate_sft_example(
    encoded: dict[str, list[int]],
    max_seq_len: int = MAX_SEQ_LEN,
) -> dict[str, list[int]] | None:
    """Trim left context so the example fits, always keeping BOS + completion."""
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


def bucket_micro_batches(
    lengths: Sequence[int | None],
    batch_size: int,
    *,
    bucket_size: int = MEGA_BUCKET,
    rng: random.Random | None = None,
) -> list[list[int]]:
    """Sort by length inside mega-buckets, slice, then shuffle the batches."""
    rng = rng or random.Random(0xB0A7)
    batches: list[list[int]] = []
    for start in range(0, len(lengths), bucket_size):
        measured = sorted(
            (length, start + offset)
            for offset, length in enumerate(lengths[start:start + bucket_size])
            if length is not None
        )
        group = [
            [index for _, index in measured[i:i + batch_size]]
            for i in range(0, len(measured), batch_size)
        ]
        rng.shuffle(group)
        batches.extend(group)
    return batches


def cosine_lr_lambda(
    lr_start: float,
    lr_end: float,
    total_steps: int,
    warmup_steps: int,
) -> Callable[[int], float]:
    """Linear warmup then cosine decay, as a ``LambdaLR`` multiplier."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def lambda_fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return (
            lr_end + (lr_start - lr_end) * 0.5 * (1.0 + math.cos(math.pi * progress))
        ) / lr_start

    return lambda_fn


def collate_sft(
    examples: Sequence[dict[str, list[int]]],
    pad_id: int,
    torch: Any,
    device: Any,
) -> dict[str, Any]:
    """Pad a micro-batch into ``input_ids`` / ``attention_mask`` / ``labels``."""
    max_len = max(len(example["input_ids"]) for example in examples)
    input_ids = torch.full((len(examples), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), max_len), -100, dtype=torch.long)
    attention = torch.zeros((len(examples), max_len), dtype=torch.long)
    for row, example in enumerate(examples):
        length = len(example["input_ids"])
        input_ids[row, :length] = torch.tensor(example["input_ids"], dtype=torch.long)
        labels[row, :length] = torch.tensor(example["labels"], dtype=torch.long)
        attention[row, :length] = 1
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention.to(device),
        "labels": labels.to(device),
    }


def _split_model_head(model: Any) -> tuple[Any, Any] | None:
    """Return ``(trunk, lm_head)`` when the model exposes them, else ``None``."""
    trunk = getattr(model, "model", None)
    if trunk is None:
        trunk = getattr(model, "transformer", None)
    head = getattr(model, "lm_head", None)
    if trunk is None or head is None:
        return None
    return trunk, head


def _disable_dropout(model: Any) -> int:
    """Zero every dropout probability for zero-dropout continual fine-tuning.

    ``zenz-v2.5-medium`` was trained with dropout disabled, but its HF config
    still carries the GPT-2 default ``pdrop=0.1`` values. Resetting both the
    instantiated modules and the config keeps ``model.train()`` faithful to the
    checkpoint's original optimization regime. Returns the number of patched
    dropout modules.
    """
    import torch

    patched = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
            patched += 1
    config = getattr(model, "config", None)
    if config is not None:
        for field in ("resid_pdrop", "embd_pdrop", "attn_pdrop"):
            if hasattr(config, field):
                setattr(config, field, 0.0)
    return patched


def completion_only_ce_loss(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
) -> Any:
    """Cross entropy computed only at completion positions (~5x less head work).

    The trunk embedding/attention stack runs once. ``hidden`` is shifted left by
    one so position ``t`` predicts label ``t + 1``, the ``-100`` prompt and padding
    positions are dropped, and only the surviving hidden states are projected
    through ``lm_head``. Mathematically identical to the stock full-logit loss
    (``F.cross_entropy(logits.float().view(-1, V), labels.view(-1), ignore_index=-100)``)
    with a fraction of the vocabulary logits.
    """
    import torch.nn.functional as F

    heads = _split_model_head(model)
    if heads is None:
        # Custom wrapper without ``.model`` / ``.lm_head``: use the stock loss.
        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        ).loss
    trunk, lm_head = heads
    try:
        output = trunk(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except TypeError:  # trunk without a ``use_cache`` keyword
        output = trunk(input_ids=input_ids, attention_mask=attention_mask)
    hidden = output.last_hidden_state
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels.ne(-100)
    if not bool(valid.any()):
        raise ValueError("micro-batch has no completion token to score")
    logits = lm_head(shift_hidden[valid])
    return F.cross_entropy(logits.float(), shift_labels[valid])


# --------------------------------------------------------------------------
# Streaming: resilient Range resume over the dataset shards
# --------------------------------------------------------------------------

#: Backoff before each stream retry (1 initial attempt + one per delay).
_HF_RETRY_DELAYS: tuple[float, ...] = (2.0, 4.0, 8.0, 12.0, 20.0, 30.0)
#: Transient CDN statuses worth a retry (rate limit + upstream gateway faults).
_HF_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def _hf_transient_error(exc: BaseException) -> bool:
    """True when a streamed read failure is transient and retryable."""
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _HF_RETRY_STATUSES
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


def _decode_stream_line(line: bytes) -> dict[str, Any] | None:
    """Decode one JSONL line, or ``None`` for a blank line / non-object row."""
    stripped = line.strip()
    if not stripped:
        return None
    row = json.loads(stripped)
    return row if isinstance(row, dict) else None


def iter_hf_stream_rows(
    file_name: str,
    *,
    repo: str = DATASET_REPO,
    retry_delays: Sequence[float] = _HF_RETRY_DELAYS,
) -> Iterator[dict[str, Any]]:
    """Stream one JSONL shard with ``Range`` resume after a CDN fault.

    Transient faults (429/5xx, transport errors, timeouts, dropped connections)
    are retried with exponential backoff. The consumed byte offset is remembered
    so the retry sends ``Range: bytes=N-`` and resumes instead of restarting; a
    server that ignores the range (200 instead of 206) has the consumed prefix
    skipped explicitly, so a line split across a disconnect is stitched back
    together. ``Accept-Encoding: identity`` keeps our offsets equal to the
    server's.
    """
    import httpx

    url = HF_RESOLVE_URL.format(repo=repo, file=file_name)
    bytes_read = 0
    pending = bytearray()
    attempt = 0
    while True:
        attempt_start_bytes = bytes_read
        headers = {"Accept-Encoding": "identity"}
        if bytes_read:
            headers["Range"] = f"bytes={bytes_read}-"
        try:
            with httpx.stream(
                "GET", url, headers=headers, follow_redirects=True, timeout=60.0,
            ) as response:
                response.raise_for_status()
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
                        row = _decode_stream_line(bytes(pending[:newline]))
                        del pending[: newline + 1]
                        if row is not None:
                            yield row
            if pending:  # trailing line without a newline
                row = _decode_stream_line(bytes(pending))
                pending.clear()
                if row is not None:
                    yield row
            return
        except Exception as exc:  # noqa: BLE001 - classified right below
            transient = _hf_transient_error(exc)
            if transient and bytes_read > attempt_start_bytes:
                attempt = 0
                delay = retry_delays[0] if retry_delays else 1.0
                _LOGGER(
                    f"stream {file_name}: connection reset after advancing "
                    f"+{bytes_read - attempt_start_bytes} bytes (total {bytes_read}); "
                    f"resuming in {delay:g}s"
                )
                time.sleep(delay)
                continue
            if attempt >= len(retry_delays) or not transient:
                raise
            delay = retry_delays[attempt]
            attempt += 1
            _LOGGER(
                f"stream {file_name}: attempt {attempt} failed after {bytes_read} bytes "
                f"({type(exc).__name__}: {exc}); retrying in {delay:g}s"
            )
            time.sleep(delay)


def iter_balanced_ctx_rows(rows: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Alternate ``with_ctx`` / ``no_ctx`` rows so the corpus stays balanced."""
    with_ctx: deque[dict[str, Any]] = deque()
    no_ctx: deque[dict[str, Any]] = deque()
    turn = 0
    for row in rows:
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


class StreamStats:
    """Mutation counters for one streamed corpus (cheap, no locking needed)."""

    __slots__ = ("seen", "accepted", "contaminated", "held_out", "unusable", "stream_errors")

    def __init__(self) -> None:
        self.seen = 0
        self.accepted = 0
        self.contaminated = 0
        self.held_out = 0
        self.unusable = 0
        self.stream_errors = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "seen": self.seen,
            "accepted": self.accepted,
            "contaminated_skipped": self.contaminated,
            "held_out_skipped": self.held_out,
            "unusable_skipped": self.unusable,
            "stream_errors": self.stream_errors,
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"StreamStats({self.as_dict()})"


def record_from_row(
    row: dict[str, Any],
    *,
    banned: frozenset[str],
    held_out_keys: frozenset[str] = frozenset(),
    stats: StreamStats | None = None,
    domain: str = DEFAULT_DOMAIN,
    budget_chars: int = INPUT_BUDGET_CHARS,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> dict[str, Any] | None:
    """KotohaV1 record from one streamed row, or ``None`` when it must be dropped.

    Filter order is deliberate: held-out identity first (it must never be
    trained on), then benchmark contamination, so the counters stay meaningful.
    """
    reading = str(row.get("input") or "").strip()
    target = str(row.get("output") or "").strip()
    left_ctx = str(row.get("left_context") or "").strip()
    if stats is not None:
        stats.seen += 1
    if not reading or not target or len(reading) > MAX_READING_CHARS:
        if stats is not None:
            stats.unusable += 1
        return None
    if held_out_keys and dev_key(reading, target) in held_out_keys:
        if stats is not None:
            stats.held_out += 1
        return None
    if is_contaminated(reading, target, banned):
        if stats is not None:
            stats.contaminated += 1
        return None
    reading_katakana = hira_to_kata(reading)
    overhead = prompt_overhead_chars(
        domain=domain, rag="", reading=reading_katakana, prompt_style=prompt_style,
    )
    left_ctx = trim_left_ctx_chars(
        left_ctx, budget_chars=budget_chars, overhead_chars=overhead,
    )
    if stats is not None:
        stats.accepted += 1
    return {
        "prompt": format_kotoha_prompt(
            domain=domain, rag="", left_ctx=left_ctx, reading=reading_katakana,
            prompt_style=prompt_style,
        ),
        "completion": target,
        "family": "streamed",
        "with_ctx": bool(left_ctx),
    }


def iter_mixed_rows(
    files: Sequence[str] = SHARD_FILES,
    *,
    stats: StreamStats | None = None,
    max_rows: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Round-robin raw rows across the shards (50/50 for the two default files)."""
    generators = [iter_balanced_ctx_rows(iter_hf_stream_rows(name)) for name in files]
    alive = list(range(len(generators)))
    produced = 0
    while alive and (max_rows is None or produced < max_rows):
        for index in list(alive):
            if max_rows is not None and produced >= max_rows:
                return
            try:
                row = next(generators[index])
            except StopIteration:
                alive.remove(index)
                continue
            except Exception:  # noqa: BLE001 - a dead shard must not kill the run
                if stats is not None:
                    stats.stream_errors += 1
                _LOGGER(f"shard {files[index]}: stream failed, dropping it")
                alive.remove(index)
                continue
            produced += 1
            yield row


def iter_filtered_records(
    rows: Iterable[dict[str, Any]],
    *,
    banned: frozenset[str],
    held_out_keys: frozenset[str] = frozenset(),
    stats: StreamStats | None = None,
    limit: int | None = None,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> Iterator[dict[str, Any]]:
    """Filter a raw row stream down to usable records, stopping at ``limit``."""
    emitted = 0
    for row in rows:
        record = record_from_row(
            row, banned=banned, held_out_keys=held_out_keys, stats=stats,
            prompt_style=prompt_style,
        )
        if record is None:
            continue
        yield record
        emitted += 1
        if limit is not None and emitted >= limit:
            return


def iter_stage1_records(
    *,
    streamed: int,
    code_mix: int,
    banned: frozenset[str],
    held_out_keys: frozenset[str] = frozenset(),
    stats: StreamStats | None = None,
    files: Sequence[str] = SHARD_FILES,
    seed: int = 3407,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> Iterator[dict[str, Any]]:
    """Stage 1 corpus: ``streamed`` real rows with ``code_mix`` insertion rate.

    Code-mix rows are interleaved on a fixed stride so the developer register is
    present throughout the epoch instead of clustering at the end.
    """
    stream_records = iter_filtered_records(
        iter_mixed_rows(files, stats=stats),
        banned=banned, held_out_keys=held_out_keys, stats=stats, limit=streamed,
        prompt_style=prompt_style,
    )
    if code_mix <= 0:
        yield from stream_records
        return
    pending: Iterator[dict[str, Any]] = iter(build_code_mix_records(
        code_mix, seed, banned, held_out_keys=held_out_keys, prompt_style=prompt_style,
    ))
    stride = max(1, streamed // max(1, code_mix))
    code_done = False
    for index, record in enumerate(stream_records, start=1):
        yield record
        if not code_done and index % stride == 0:
            try:
                yield next(pending)
            except StopIteration:
                code_done = True
    if not code_done:
        yield from pending


def iter_stage2_records(
    *,
    total: int,
    replay: int,
    families: dict[str, int],
    banned: frozenset[str],
    held_out_keys: frozenset[str] = frozenset(),
    stats: StreamStats | None = None,
    files: Sequence[str] = SHARD_FILES,
    seed: int = 3407,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> Iterator[dict[str, Any]]:
    """Stage 2 corpus: ``replay`` real rows plus ``total - replay`` synthetic ones.

    The replay share keeps Stage 1 knowledge alive; the synthetic share adds
    history retention, negative interference, register contrast and clipboard
    RAG. Synthetic rows are interleaved on a ``replay // synthetic`` stride
    (80/20 for the A100 preset).
    """
    synthetic = max(0, total - replay)
    replay_records: Iterable[dict[str, Any]] = (
        iter_filtered_records(
            iter_mixed_rows(files, stats=stats),
            banned=banned, held_out_keys=held_out_keys, stats=stats, limit=replay,
            prompt_style=prompt_style,
        )
        if replay > 0
        else ()
    )
    if synthetic <= 0:
        yield from replay_records
        return
    synthetic_stream: Iterator[dict[str, Any]] = itertools.chain.from_iterable(
        iter_stage2_synthetic(
            family, int(families.get(family, 0)),
            seed=seed, banned=banned, exclude_keys=held_out_keys,
            prompt_style=prompt_style,
        )
        for family in STAGE2_FAMILIES
        if int(families.get(family, 0)) > 0
    )
    if replay <= 0:
        yield from synthetic_stream
        return
    pending = iter(synthetic_stream)
    stride = max(1, replay // synthetic)
    synthetic_done = False
    for index, record in enumerate(replay_records, start=1):
        yield record
        if not synthetic_done and index % stride == 0:
            try:
                yield next(pending)
            except StopIteration:
                synthetic_done = True
    if not synthetic_done:
        yield from pending


def iter_stage3_records(
    pairs: Iterable[dict[str, Any]],
    *,
    banned: frozenset[str],
    held_out_keys: frozenset[str] = frozenset(),
    limit: int | None = None,
    budget_chars: int = INPUT_BUDGET_CHARS,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> Iterator[dict[str, Any]]:
    """Stage 3 SimPO pairs from the harvested Mozc hard negatives.

    Each input row is ``{"reading", "chosen", "rejected"}`` with optional
    ``left_ctx`` / ``domain``. Rows overlapping a benchmark string, a held-out
    row, or with identical chosen/rejected are skipped.
    """
    emitted = 0
    for pair in pairs:
        if limit is not None and emitted >= limit:
            return
        reading = str(pair.get("reading") or "").strip()
        chosen = str(pair.get("chosen") or "").strip()
        rejected = str(pair.get("rejected") or "").strip()
        if not reading or not chosen or not rejected or chosen == rejected:
            continue
        if held_out_keys and (
            dev_key(reading, chosen) in held_out_keys
            or dev_key(reading, rejected) in held_out_keys
        ):
            continue
        if is_contaminated(reading, chosen, banned) or is_contaminated(reading, rejected, banned):
            continue
        domain = str(pair.get("domain") or DEFAULT_DOMAIN)
        reading_katakana = hira_to_kata(reading)
        overhead = prompt_overhead_chars(
            domain=domain, rag="", reading=reading_katakana, prompt_style=prompt_style,
        )
        left_ctx = trim_left_ctx_chars(
            str(pair.get("left_ctx") or ""),
            budget_chars=budget_chars, overhead_chars=overhead,
        )
        yield {
            "prompt": format_kotoha_prompt(
                domain=domain, rag="", left_ctx=left_ctx, reading=reading_katakana,
                prompt_style=prompt_style,
            ),
            "chosen": chosen,
            "rejected": rejected,
            "reading": reading_katakana,
            "family": "mozc_hard_negative",
        }
        emitted += 1


def load_stage3_pairs(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Load harvested Mozc hard negatives (gzipped or plain JSONL)."""
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"stage 3 hard negatives not found: {resolved} (upload {STAGE3_FILENAME})"
        )
    opener = gzip.open if str(resolved).endswith(".gz") else open
    rows: list[dict[str, Any]] = []
    with opener(resolved, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                if isinstance(row, dict) and row.get("reading"):
                    rows.append(row)
    return rows


def reserve_dev_set(
    *,
    banned: frozenset[str],
    per_shard: int,
    files: Sequence[str] = SHARD_FILES,
    stats: StreamStats | None = None,
    max_scan_rows: int | None = None,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Reserve the first ``per_shard`` clean rows of each shard as ``dev_500``.

    Each shard is read through :func:`iter_balanced_ctx_rows`, so ``per_shard``
    splits evenly between ``with_ctx`` and ``no_ctx``; two shards at 250 rows
    each give the 500-item set (250/250) the trainer evaluates on. The returned
    key set must be passed to every later stream so these rows are never trained.
    """
    items: list[dict[str, Any]] = []
    keys: set[str] = set()
    for shard in files:
        taken = 0
        scanned = 0
        for row in iter_balanced_ctx_rows(iter_hf_stream_rows(shard)):
            scanned += 1
            if max_scan_rows is not None and scanned > max_scan_rows:
                break
            record = record_from_row(row, banned=banned, stats=stats, prompt_style=prompt_style)
            if record is None:
                continue
            key = dev_key(str(row.get("input") or ""), str(row.get("output") or ""))
            if key in keys:
                continue
            keys.add(key)
            items.append({
                "prompt": record["prompt"],
                "target": record["completion"],
                "with_ctx": record["with_ctx"],
                "shard": shard,
            })
            taken += 1
            if taken >= per_shard:
                break
    return items, frozenset(keys)


# --------------------------------------------------------------------------
# Prefetch: tokenize + length-bucket on a background thread
# --------------------------------------------------------------------------

_END = object()


class _ProducerFailure:
    """Wrapper used to re-raise a producer-thread failure in the consumer."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


class PrefetchBatcher:
    """Background tokenizer/bucketer feeding ready micro-batches to the GPU.

    A daemon thread pulls records, encodes and truncates them, accumulates a
    mega-bucket of ``mega_bucket`` rows, sorts it by length, slices it into
    ``micro_batch`` groups and shuffles the groups. Batch boundaries are fixed
    *before* the hand-off, so the consumer only pads and copies to the device.

    Hand-over goes through a bounded queue, so the producer stalls instead of
    materializing the whole corpus and the training loop never waits on Python.

    :meth:`prepare` is the single extension point: :class:`SftBatcher` encodes
    ``prompt``/``completion`` and :class:`PairBatcher` encodes both SimPO sides.
    """

    def __init__(
        self,
        records: Iterable[dict[str, Any]],
        tokenizer: Any,
        *,
        micro_batch: int,
        max_seq_len: int = MAX_SEQ_LEN,
        mega_bucket: int = MEGA_BUCKET,
        queue_maxsize: int = QUEUE_MAXSIZE,
        name: str = "stage",
        seed: int = 0xB0A7,
        prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
    ) -> None:
        if micro_batch <= 0:
            raise ValueError("micro_batch must be positive")
        self._records = records
        self._tokenizer = tokenizer
        self._micro_batch = micro_batch
        self._max_seq_len = max_seq_len
        self._mega_bucket = max(mega_bucket, micro_batch)
        self._name = name
        self._rng = random.Random(seed)
        self._prompt_style = validate_prompt_style(prompt_style)
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=queue_maxsize)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.rows_yielded = 0
        self.rows_skipped = 0

    # -- extension point ---------------------------------------------------
    def prepare(self, record: dict[str, Any]) -> tuple[int, Any] | None:
        """Return ``(length, payload)`` for bucketing, or ``None`` to skip."""
        encoded = truncate_sft_example(
            encode_sft_example(
                self._tokenizer, record["prompt"], record["completion"],
                prompt_style=self._prompt_style,
            ),
            self._max_seq_len,
        )
        if encoded is None:
            return None
        return len(encoded["input_ids"]), encoded

    # -- threading ---------------------------------------------------------
    def start(self) -> PrefetchBatcher:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name=f"prefetch-{self._name}", daemon=True,
            )
            self._thread.start()
        return self

    def _put(self, item: Any) -> None:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.5)
                return
            except queue.Full:
                continue

    def _flush(self, buffer: list[tuple[int, Any]]) -> None:
        lengths = [length for length, _ in buffer]
        payloads = [payload for _, payload in buffer]
        for batch in bucket_micro_batches(
            lengths, self._micro_batch, bucket_size=self._mega_bucket, rng=self._rng,
        ):
            self.rows_yielded += len(batch)
            self._put([payloads[index] for index in batch])

    def _run(self) -> None:
        buffer: list[tuple[int, Any]] = []
        try:
            for record in self._records:
                if self._stop.is_set():
                    return
                prepared = self.prepare(record)
                if prepared is None:
                    self.rows_skipped += 1
                    continue
                buffer.append(prepared)
                if len(buffer) >= self._mega_bucket:
                    self._flush(buffer)
                    buffer = []
            if buffer and not self._stop.is_set():
                self._flush(buffer)
        except BaseException as exc:  # noqa: BLE001 - surfaced in the consumer
            self._put(_ProducerFailure(exc))
            return
        self._put(_END)

    def __iter__(self) -> Iterator[list[Any]]:
        self.start()
        while True:
            item = self._queue.get()
            if item is _END:
                return
            if isinstance(item, _ProducerFailure):
                raise item.exc
            yield item

    def close(self) -> None:
        """Stop the producer and drain the queue so ``join`` cannot hang."""
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> PrefetchBatcher:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.close()


class SftBatcher(PrefetchBatcher):
    """Micro-batches of SFT examples (``prompt`` + ``completion`` records)."""


class PairBatcher(PrefetchBatcher):
    """Micro-batches of SimPO pairs; both sides must fit ``max_seq_len``."""

    def prepare(self, record: dict[str, Any]) -> tuple[int, Any] | None:
        chosen = truncate_sft_example(
            encode_sft_example(
                self._tokenizer, record["prompt"], record["chosen"],
                prompt_style=self._prompt_style,
            ),
            self._max_seq_len,
        )
        rejected = truncate_sft_example(
            encode_sft_example(
                self._tokenizer, record["prompt"], record["rejected"],
                prompt_style=self._prompt_style,
            ),
            self._max_seq_len,
        )
        if chosen is None or rejected is None:
            return None
        return max(len(chosen["input_ids"]), len(rejected["input_ids"])), {
            "chosen": chosen,
            "rejected": rejected,
        }


def interleave_prefetchers(
    primary: Iterable[Any],
    secondary: Iterable[Any],
) -> Iterator[tuple[str, Any]]:
    """Yield ``("primary", ...)`` then ``("secondary", ...)`` until primary ends.

    Used by Stage 3 to alternate real Mozc hard-negative pairs with general
    replay SFT micro-batches, which is the 50/50 anti-forgetting mix.
    """
    primary_iter = iter(primary)
    secondary_iter = iter(secondary)
    while True:
        try:
            first = next(primary_iter)
        except StopIteration:
            return
        yield "primary", first
        try:
            second = next(secondary_iter)
        except StopIteration:
            continue
        yield "secondary", second


# --------------------------------------------------------------------------
# Dev scoring (greedy Acc@1 + character error rate)
# --------------------------------------------------------------------------


def _levenshtein(reference: str, hypothesis: str) -> int:
    """Edit distance with a rolling row (short IME strings)."""
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_char != hyp_char),
            ))
        previous = current
    return previous[-1]


def char_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance divided by the reference length."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return _levenshtein(reference, hypothesis) / len(reference)


def evaluate_dev(
    model: Any,
    tokenizer: Any,
    dev_items: Sequence[dict[str, Any]],
    *,
    max_new_tokens: int = 64,
    batch_size: int = 16,
    log: Callable[[str], None] | None = None,
    amp_mode: str = "bf16",
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> dict[str, Any]:
    """Greedy-decode every dev prompt and report Acc@1 plus CER.

    Generation always uses left padding so the batched continuations line up
    with ``input_ids`` width; the tokenizer's original padding side is restored.
    """
    if not dev_items:
        return {"items": 0, "acc1": 0.0, "cer": 0.0, "samples": []}
    import torch

    eos_token_id = resolve_eos_token_id(tokenizer)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_token_id
    device = next(model.parameters()).device
    was_training = model.training
    previous_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    correct = 0
    total_cer = 0.0
    samples: list[dict[str, str]] = []
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(dev_items), batch_size):
                chunk = dev_items[start:start + batch_size]
                with _TOKENIZER_LOCK:
                    encoded = tokenizer(
                        [item["prompt"] for item in chunk],
                        return_tensors="pt", padding=True,
                        add_special_tokens=prompt_adds_bos(prompt_style),
                    )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                autocast_context = contextlib.nullcontext()
                if getattr(device, "type", None) == "cuda":
                    if amp_mode == "fp16":
                        autocast_context = torch.amp.autocast("cuda", dtype=torch.float16)
                    elif amp_mode == "bf16":
                        autocast_context = torch.amp.autocast("cuda", dtype=torch.bfloat16)
                with autocast_context:
                    generated = model.generate(
                        **encoded,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        num_beams=1,
                        eos_token_id=eos_token_id,
                        pad_token_id=pad_id,
                    )
                new_tokens = generated[:, encoded["input_ids"].shape[1]:]
                with _TOKENIZER_LOCK:
                    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for item, text in zip(chunk, texts):
                    hypothesis = truncate_at_stop(text, prompt_style).strip()
                    reference = str(item["target"]).strip()
                    if hypothesis == reference:
                        correct += 1
                    total_cer += char_error_rate(reference, hypothesis)
                    if len(samples) < 20:
                        samples.append({
                            "prompt": item["prompt"],
                            "target": reference,
                            "prediction": hypothesis,
                        })
    finally:
        tokenizer.padding_side = previous_side
        model.train(was_training)
    result = {
        "items": len(dev_items),
        "acc1": correct / len(dev_items),
        "cer": total_cer / len(dev_items),
        "samples": samples,
    }
    if log is not None:
        log(f"dev: {result['items']} items acc1={result['acc1']:.4f} cer={result['cer']:.4f}")
    return result


def select_best_checkpoint(metrics: dict[str, dict[str, Any]]) -> str:
    """Pick the checkpoint with the highest dev Acc@1, ties broken on lowest CER.

    ``metrics`` maps checkpoint name -> ``{"acc1": float, "cer": float}``. Ties on
    both keys keep the earliest trained checkpoint, i.e. the less-drifted one.
    """
    if not metrics:
        raise ValueError("no checkpoint metrics to compare")
    best_name = ""
    best_key: tuple[float, float] | None = None
    for name, entry in metrics.items():
        key = (float(entry.get("acc1", 0.0)), -float(entry.get("cer", 1.0)))
        if best_key is None or key > best_key:
            best_name, best_key = name, key
    return best_name


# --------------------------------------------------------------------------
# Training loops
# --------------------------------------------------------------------------


def _make_grad_scaler(torch: Any) -> Any:
    """Create a CUDA FP16 GradScaler, with compatibility for older torch releases."""
    try:
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler()


def _amp_autocast_context(torch: Any, device: Any, amp_mode: str) -> Any:
    """Autocast CUDA forwards for FP16/BF16; otherwise a no-op context."""
    if getattr(device, "type", None) != "cuda":
        return contextlib.nullcontext()
    if amp_mode == "fp16":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    if amp_mode == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _scale_accumulated_gradients(model: Any, factor: float) -> None:
    """Scale accumulated parameter gradients before clipping/stepping."""
    if factor == 1.0:
        return
    for parameter in model.parameters():
        gradient = getattr(parameter, "grad", None)
        if gradient is not None:
            gradient.mul_(factor)


def _LOGGER(message: str) -> None:  # noqa: N802 - module-level sink, patchable
    print(f"[kotoha-v2] {message}", flush=True)


def _prep_model_for_training(model: Any, *, use_grad_checkpointing: bool) -> None:
    """Disable the KV cache and optionally checkpoint activations."""
    config = getattr(model, "config", None)
    if config is not None:
        config.use_cache = False
    if not use_grad_checkpointing:
        _LOGGER("activation checkpointing disabled (VRAM headroom)")
        return
    enable = getattr(model, "gradient_checkpointing_enable", None)
    if enable is None:
        return
    try:
        enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:  # noqa: BLE001 - older transformers
        try:
            enable()
        except Exception as exc:  # noqa: BLE001
            _LOGGER(f"gradient checkpointing unavailable: {exc}")


def _build_optimizer(model: Any, lr: float, optimizer_kind: str) -> Any:
    """Build the optimizer, with an optional bitsandbytes 8-bit AdamW fast path.

    ``adamw8bit`` is opt-in (or selected by the low-VRAM auto configuration). If
    bitsandbytes is unavailable the run must not die before training starts: log
    the fallback and use regular AdamW. ``fused=True`` is CUDA-only in PyTorch,
    so CPU fallback explicitly uses ``fused=False``.
    """
    import torch

    kind = optimizer_kind if optimizer_kind != "auto" else "adamw"
    if kind not in {"adamw", "adamw8bit"}:
        raise ValueError(f"unknown optimizer {optimizer_kind!r}")
    params = list(model.parameters())
    device_type = str(params[0].device.type) if params and hasattr(params[0], "device") else "cpu"
    fused = device_type == "cuda"
    if kind == "adamw8bit":
        try:
            from bitsandbytes.optim import AdamW8bit
        except ImportError as exc:
            _LOGGER(
                "warning: bitsandbytes is unavailable "
                f"({exc}); falling back to torch.optim.AdamW"
            )
        else:
            try:
                return AdamW8bit(
                    params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01,
                )
            except Exception as exc:  # noqa: BLE001 - broken local CUDA/bnb install
                _LOGGER(
                    "warning: bitsandbytes AdamW8bit could not initialize "
                    f"({exc}); falling back to torch.optim.AdamW"
                )
    return torch.optim.AdamW(
        params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=fused,
    )


def save_checkpoint(model: Any, tokenizer: Any, path: str | os.PathLike[str]) -> Path:
    """Persist model + tokenizer (safetensors) for a later GGUF conversion."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(target), safe_serialization=True)
    tokenizer.save_pretrained(str(target))
    return target


def train_sft_stage(
    model: Any,
    tokenizer: Any,
    records: Iterable[dict[str, Any]],
    *,
    stage_name: str,
    planned_rows: int,
    lr_start: float,
    lr_end: float,
    micro_batch: int,
    grad_accum: int,
    warmup_ratio: float,
    deadline: float,
    max_seq_len: int = MAX_SEQ_LEN,
    use_grad_checkpointing: bool = False,
    optimizer_kind: str = "adamw",
    eval_every_rows: int | None = None,
    eval_fn: Callable[[str, int], dict[str, Any]] | None = None,
    evals: list[dict[str, Any]] | None = None,
    amp_mode: str = "bf16",
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> dict[str, Any]:
    """Completion-only SFT over a streamed corpus with cosine LR.

    ``planned_rows`` fixes the cosine horizon up front so the schedule is known
    while data is still streaming. ``deadline`` is soft: pending gradients are
    flushed and the stage returns instead of raising, so the run keeps its
    weights and still reaches export.
    """
    import torch
    from torch.optim.lr_scheduler import LambdaLR

    model.train()
    _prep_model_for_training(model, use_grad_checkpointing=use_grad_checkpointing)
    optimizer = _build_optimizer(model, lr_start, optimizer_kind)
    effective_batch = max(1, micro_batch * grad_accum)
    total_steps = max(1, planned_rows // effective_batch)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = LambdaLR(
        optimizer, cosine_lr_lambda(lr_start, lr_end, total_steps, warmup_steps),
    )
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = resolve_eos_token_id(tokenizer)
    device = next(model.parameters()).device
    scaler = _make_grad_scaler(torch) if amp_mode == "fp16" else None
    started = time.time()
    step = 0
    micros = 0
    loss_total = 0.0
    window_loss = 0.0
    window_micros = 0
    stopped_early = False
    next_eval = eval_every_rows or 0
    batcher = SftBatcher(
        records, tokenizer, micro_batch=micro_batch,
        max_seq_len=max_seq_len, name=stage_name, prompt_style=prompt_style,
    )
    optimizer.zero_grad(set_to_none=True)

    def flush_step() -> None:
        nonlocal step, loss_total, window_loss, window_micros
        if window_micros == 0:
            return
        partial_factor = (
            grad_accum / window_micros if 0 < window_micros < grad_accum else 1.0
        )
        optimizer_stepped = True
        if scaler is not None:
            scale_before = scaler.get_scale()
            scaler.unscale_(optimizer)
            _scale_accumulated_gradients(model, partial_factor)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer_stepped = scaler.get_scale() >= scale_before
        else:
            _scale_accumulated_gradients(model, partial_factor)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if optimizer_stepped:
            scheduler.step()
            step += 1
            loss_total += window_loss / window_micros
        optimizer.zero_grad(set_to_none=True)
        window_loss = 0.0
        window_micros = 0
        if step and (step % 50 == 0 or step == total_steps):
            _LOGGER(f"{stage_name}: step {step}/{total_steps} loss={loss_total / step:.4f}")

    batcher.start()
    try:
        for micro in batcher:
            if time.time() >= deadline:
                stopped_early = True
                break
            batch = collate_sft(micro, pad_id, torch, device)
            with _amp_autocast_context(torch, device, amp_mode):
                loss = completion_only_ce_loss(model, **batch)
            if scaler is not None:
                scaler.scale(loss / grad_accum).backward()
            else:
                (loss / grad_accum).backward()
            window_loss += float(loss.detach())
            window_micros += 1
            micros += 1
            if micros % grad_accum == 0:
                flush_step()
            if eval_every_rows and batcher.rows_yielded >= next_eval:
                # Apply the pending gradient window first so the checkpoint and
                # the dev score describe the same weights.
                flush_step()
                next_eval += eval_every_rows
                if eval_fn is not None:
                    entry = eval_fn(stage_name, batcher.rows_yielded)
                    if evals is not None:
                        evals.append(entry)
    finally:
        batcher.close()
    flush_step()
    if stopped_early:
        _LOGGER(
            f"{stage_name}: time budget reached at step {step}/{total_steps}; "
            "keeping the weights we have"
        )
    if not stopped_early and batcher.rows_yielded < planned_rows:
        _LOGGER(f"{stage_name}: stream delivered {batcher.rows_yielded}/{planned_rows} rows")
    stats = {
        "rows_seen": batcher.rows_yielded,
        "rows_planned": planned_rows,
        "rows_over_length_skipped": batcher.rows_skipped,
        "steps": step,
        "micro_batches": micros,
        "effective_batch": effective_batch,
        "final_loss": loss_total / max(1, step),
        "seconds": round(time.time() - started, 1),
        "max_seq_len": max_seq_len,
        "grad_checkpointing": use_grad_checkpointing,
        "time_budget_reached": stopped_early,
    }
    del optimizer, scheduler
    torch.cuda.empty_cache()
    return stats


def _mean_completion_logprobs(
    model: Any,
    examples: Sequence[dict[str, list[int]]],
    pad_id: int,
    torch: Any,
    device: Any,
) -> Any:
    """Length-normalized log-probability of each completion, EOS included."""
    import torch.nn.functional as F

    batch = collate_sft(examples, pad_id, torch, device)
    labels = batch.pop("labels")[:, 1:]
    heads = _split_model_head(model)
    if heads is None:
        logits = model(**batch, use_cache=False).logits[:, :-1]
    else:
        trunk, lm_head = heads
        hidden = trunk(**batch, use_cache=False).last_hidden_state[:, :-1]
        logits = lm_head(hidden)
    mask = labels != -100
    token_losses = F.cross_entropy(logits[mask].float(), labels[mask], reduction="none")
    losses = token_losses.new_zeros(labels.shape).masked_scatter(mask, token_losses)
    return -losses.sum(dim=1) / mask.sum(dim=1)


def _stage3_simpo_vram_shape(
    micro_batch: int,
    grad_accum: int,
    use_grad_checkpointing: bool,
    vram_gb: float | None,
    *,
    disable_grad_checkpointing: bool = False,
) -> tuple[int, int, bool, bool]:
    """Halve Stage 3 micro-batches on <=28 GB GPUs unless explicitly disabled."""
    if vram_gb is not None and vram_gb <= STAGE3_SIMPO_VRAM_GB:
        checkpointing = use_grad_checkpointing or not disable_grad_checkpointing
        if disable_grad_checkpointing:
            checkpointing = False
        return max(4, micro_batch // 2), grad_accum * 2, checkpointing, True
    return micro_batch, grad_accum, use_grad_checkpointing, False


def train_simpo_stage(
    model: Any,
    tokenizer: Any,
    pairs: Iterable[dict[str, Any]],
    replay: Iterable[dict[str, Any]],
    *,
    planned_rows: int,
    lr_start: float,
    lr_end: float,
    micro_batch: int,
    grad_accum: int,
    warmup_ratio: float,
    deadline: float,
    beta: float,
    gamma: float,
    sft_anchor: float,
    max_seq_len: int = MAX_SEQ_LEN,
    use_grad_checkpointing: bool = False,
    optimizer_kind: str = "adamw",
    amp_mode: str = "bf16",
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
    disable_grad_checkpointing: bool = False,
) -> dict[str, Any]:
    """SimPO on hard negatives, alternating 1:1 with general replay SFT.

    The preference loss is ``-logsigmoid(beta * (logp_chosen - logp_rejected) - gamma)``
    with length-normalized log-probs, plus ``sft_anchor * NLL(chosen)`` -- a strong
    NLL anchor that keeps the model from collapsing onto the negatives. Every
    other micro-batch is a plain replay SFT batch, which is the 50/50 mix.
    """
    import torch
    import torch.nn.functional as F
    from torch.optim.lr_scheduler import LambdaLR

    vram_gb = _cuda_total_vram_gb(torch)
    micro_batch, grad_accum, use_grad_checkpointing, stage3_vram_guard = _stage3_simpo_vram_shape(
        micro_batch, grad_accum, use_grad_checkpointing, vram_gb,
        disable_grad_checkpointing=disable_grad_checkpointing,
    )
    if stage3_vram_guard:
        _LOGGER(
            f"stage3: vram {vram_gb:.0f} GB <= {STAGE3_SIMPO_VRAM_GB:.0f} GB; "
            f"micro-batch {micro_batch} with activation checkpointing"
        )
    model.train()
    _prep_model_for_training(model, use_grad_checkpointing=use_grad_checkpointing)
    optimizer = _build_optimizer(model, lr_start, optimizer_kind)
    effective_batch = max(1, micro_batch * grad_accum)
    total_steps = max(1, planned_rows // effective_batch)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = LambdaLR(
        optimizer, cosine_lr_lambda(lr_start, lr_end, total_steps, warmup_steps),
    )
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = resolve_eos_token_id(tokenizer)
    device = next(model.parameters()).device
    scaler = _make_grad_scaler(torch) if amp_mode == "fp16" else None
    started = time.time()
    step = 0
    micros = 0
    pairs_scored = 0
    replay_scored = 0
    loss_total = 0.0
    window_loss = 0.0
    window_micros = 0
    stopped_early = False
    pair_batcher = PairBatcher(
        pairs, tokenizer, micro_batch=micro_batch, max_seq_len=max_seq_len,
        name="stage3-pairs", seed=0x51A9, prompt_style=prompt_style,
    )
    replay_batcher = SftBatcher(
        replay, tokenizer, micro_batch=micro_batch, max_seq_len=max_seq_len,
        name="stage3-replay", seed=0x51AA, prompt_style=prompt_style,
    )
    optimizer.zero_grad(set_to_none=True)

    def flush_step() -> None:
        nonlocal step, loss_total, window_loss, window_micros
        if window_micros == 0:
            return
        partial_factor = (
            grad_accum / window_micros if 0 < window_micros < grad_accum else 1.0
        )
        optimizer_stepped = True
        if scaler is not None:
            scale_before = scaler.get_scale()
            scaler.unscale_(optimizer)
            _scale_accumulated_gradients(model, partial_factor)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer_stepped = scaler.get_scale() >= scale_before
        else:
            _scale_accumulated_gradients(model, partial_factor)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if optimizer_stepped:
            scheduler.step()
            step += 1
            loss_total += window_loss / window_micros
        optimizer.zero_grad(set_to_none=True)
        window_loss = 0.0
        window_micros = 0
        if step and (step % 25 == 0 or step == total_steps):
            _LOGGER(f"stage3: step {step}/{total_steps} loss={loss_total / step:.4f}")

    pair_batcher.start()
    replay_batcher.start()
    try:
        for kind, payload in interleave_prefetchers(pair_batcher, replay_batcher):
            if time.time() >= deadline:
                stopped_early = True
                break
            with _amp_autocast_context(torch, device, amp_mode):
                if kind == "primary":
                    chosen_lp = _mean_completion_logprobs(
                        model, [item["chosen"] for item in payload], pad_id, torch, device,
                    )
                    rejected_lp = _mean_completion_logprobs(
                        model, [item["rejected"] for item in payload], pad_id, torch, device,
                    )
                    preference = -F.logsigmoid(beta * (chosen_lp - rejected_lp) - gamma)
                    loss = (preference - sft_anchor * chosen_lp).mean()
                    pairs_scored += len(payload)
                else:
                    batch = collate_sft(payload, pad_id, torch, device)
                    loss = completion_only_ce_loss(model, **batch)
                    replay_scored += len(payload)
            if scaler is not None:
                scaler.scale(loss / grad_accum).backward()
            else:
                (loss / grad_accum).backward()
            window_loss += float(loss.detach())
            window_micros += 1
            micros += 1
            if micros % grad_accum == 0:
                flush_step()
    finally:
        pair_batcher.close()
        replay_batcher.close()
    flush_step()
    if stopped_early:
        _LOGGER(f"stage3: time budget reached at step {step}/{total_steps}; keeping weights")
    stats = {
        "pairs_scored": pairs_scored,
        "replay_rows_scored": replay_scored,
        "rows_planned": planned_rows,
        "steps": step,
        "micro_batches": micros,
        "effective_batch": effective_batch,
        "final_loss": loss_total / max(1, step),
        "seconds": round(time.time() - started, 1),
        "beta": beta,
        "gamma": gamma,
        "sft_anchor": sft_anchor,
        "max_seq_len": max_seq_len,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "stage3_micro_batch": micro_batch,
        "stage3_grad_accum": grad_accum,
        "grad_checkpointing": use_grad_checkpointing,
        "stage3_vram_guard": stage3_vram_guard,
        "time_budget_reached": stopped_early,
    }
    del optimizer, scheduler
    torch.cuda.empty_cache()
    return stats


# --------------------------------------------------------------------------
# In-VM GGUF export
# --------------------------------------------------------------------------


def run_command(
    command: Sequence[str],
    *,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command, logging it, and raise with its output tail on failure."""
    _LOGGER("$ " + " ".join(str(part) for part in command))
    proc = subprocess.run(
        [str(part) for part in command], capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-1200:]
        raise RuntimeError(f"command failed ({proc.returncode}): {tail}")
    return proc


def resolve_llama_cpp_dir(workdir: str | os.PathLike[str]) -> Path:
    """Resolve where the llama.cpp checkout should live on this machine.

    Colab keeps the historical ``/content/llama.cpp`` location. A local Linux
    workstation usually has no writable ``/content`` directory, so the checkout
    goes under the run workdir instead of failing at the filesystem boundary.
    ``LLAMA_CPP_DIR`` always wins and is read at call time so tests and users can
    change it without re-importing this module.
    """
    override = os.environ.get("LLAMA_CPP_DIR")
    if override:
        return Path(override).expanduser()
    content = Path("/content")
    if content.is_dir() and os.access(content, os.W_OK):
        return content / "llama.cpp"
    return Path(workdir) / "llama.cpp"


def ensure_llama_cpp(workdir: str | os.PathLike[str] = DEFAULT_WORK_DIR) -> Path:
    """Make ``llama-quantize`` + ``llama-completion`` available.

    A machine-wide llama.cpp installation (common on a local workstation) is a
    fast path: no cmake build is needed. The Python conversion script is still
    required, so a source checkout is shallow-cloned only when that script is
    absent. Without system binaries this keeps the original clone + CPU cmake
    build behavior.
    """
    root = resolve_llama_cpp_dir(workdir)
    system_quantize = shutil.which("llama-quantize")
    system_completion = shutil.which("llama-completion")
    if system_quantize and system_completion:
        if not (root / "convert_hf_to_gguf.py").is_file():
            root.parent.mkdir(parents=True, exist_ok=True)
            if not (root / ".git").exists():
                run_command(["git", "clone", "--depth", "1", LLAMA_CPP_GIT, str(root)])
        binary_dir = Path(system_quantize).parent
        _LOGGER(f"using system llama.cpp binaries at {binary_dir}")
        return binary_dir

    binary_dir = root / "build" / "bin"
    if (binary_dir / "llama-quantize").exists() and (binary_dir / "llama-completion").exists():
        _LOGGER(f"llama.cpp already built at {binary_dir}")
        return binary_dir
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        run_command(["git", "clone", "--depth", "1", LLAMA_CPP_GIT, str(root)])
    run_command([
        "cmake", "-S", str(root), "-B", str(root / "build"),
        "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release",
    ])
    run_command([
        "cmake", "--build", str(root / "build"), "--target",
        "llama-quantize", "llama-completion", "-j", str(os.cpu_count() or 4),
    ])
    return binary_dir


def gguf_output_stem(
    tag: str = "v2",
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> str:
    """Artifact filename stem that truthfully reflects the prompt/model family."""
    validate_prompt_style(prompt_style)
    family = "kotoha-ultra-310m" if prompt_style == PROMPT_STYLE_ZENZ_KOTOHA else "kotoha-lfm2-350m"
    return f"{family}-{tag}"


def gpt2_pre_tokenizer_fallback(call: Callable[[], str]) -> str:
    """Call ``call`` and use the GPT-2 pre-tokenizer only when it is unrecognized."""
    try:
        return call()
    except NotImplementedError:
        return "gpt-2"


def zenz_kotoha_conversion_wrapper(root: Path, model_dir: Path, out: Path) -> str:
    """Inline converter driver for the custom GPT-2 BPE used by zenz-kotoha."""
    return f"""import sys
from pathlib import Path
root = Path({str(root)!r})
model_dir = Path({str(model_dir)!r})
out = Path({str(out)!r})
sys.path[:0] = [str(root), str(root / "gguf-py")]
import conversion.base as conversion_base

def _wrap_pre_tokenizer(original):
    if getattr(original, "_kotoha_gpt2_fallback", False):
        return original
    def wrapped(self, tokenizer):
        try:
            return original(self, tokenizer)
        except NotImplementedError:
            return "gpt-2"
    wrapped._kotoha_gpt2_fallback = True
    return wrapped

def _patch_tree(cls):
    own = cls.__dict__.get("get_vocab_base_pre")
    if own is not None:
        cls.get_vocab_base_pre = _wrap_pre_tokenizer(own)
    for subclass in cls.__subclasses__():
        _patch_tree(subclass)

_patch_tree(conversion_base.ModelBase)
sys.argv = ["convert_hf_to_gguf.py", str(model_dir), "--outfile", str(out), "--outtype", "f16"]
import convert_hf_to_gguf
convert_hf_to_gguf.main()
"""


def convert_to_gguf_f16(
    model_dir: str | os.PathLike[str],
    workdir: str | os.PathLike[str],
    llama_cpp_dir: str | os.PathLike[str] | None = None,
    output_stem: str = "kotoha-lfm2-350m-v2",
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> Path:
    """Convert a saved HF checkpoint to an f16 GGUF via ``convert_hf_to_gguf.py``."""
    validate_prompt_style(prompt_style)
    root = Path(llama_cpp_dir) if llama_cpp_dir is not None else resolve_llama_cpp_dir(workdir)
    out = Path(workdir) / f"{output_stem}-f16.gguf"
    if not (Path(model_dir) / "config.json").is_file():
        raise FileNotFoundError(f"checkpoint has no config.json: {model_dir}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if prompt_style == PROMPT_STYLE_ZENZ_KOTOHA:
        run_command([
            sys.executable, "-c",
            zenz_kotoha_conversion_wrapper(root, Path(model_dir), out),
        ])
    else:
        run_command([
            sys.executable, str(root / "convert_hf_to_gguf.py"), str(model_dir),
            "--outfile", str(out), "--outtype", "f16",
        ])
    return out


def quantize_gguf(binary_dir: Path, source: Path, out: Path, qtype: str) -> Path:
    """Quantize ``source`` to ``qtype`` (Q4_K_M / Q8_0)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    run_command([str(binary_dir / "llama-quantize"), str(source), str(out), qtype])
    return out


def sanity_prompts(prompt_style: str = PROMPT_STYLE_KOTOHA_V1) -> list[str]:
    """Ten greedy prompts covering generic, ctx, rag, code, chat, mail, terminal."""
    return [
        format_kotoha_prompt(
            reading=hira_to_kata("きょうはいいってんきですね"), prompt_style=prompt_style,
        ),
        format_kotoha_prompt(
            reading=hira_to_kata("ゆめをかなえる"), prompt_style=prompt_style,
        ),
        format_kotoha_prompt(
            domain="chat", left_ctx="佳苗", reading=hira_to_kata("かなえさんにれんらくする"),
            prompt_style=prompt_style,
        ),
        format_kotoha_prompt(
            rag=format_rag_entry("カナエ", "佳苗"), reading=hira_to_kata("ゆめをかなえる"),
            prompt_style=prompt_style,
        ),
        format_kotoha_prompt(
            domain="code", reading=hira_to_kata("ぎっとでこみっとする"),
            prompt_style=prompt_style,
        ),
        format_kotoha_prompt(
            domain="code", left_ctx="CIでだけ失敗する", reading=hira_to_kata("ろぐをみる"),
            prompt_style=prompt_style,
        ),
        format_kotoha_prompt(
            domain="chat", reading=hira_to_kata("あとでれんらくするね"),
            prompt_style=prompt_style,
        ),
        format_kotoha_prompt(
            domain="mail", reading=hira_to_kata("よろしくおねがいいたします"),
            prompt_style=prompt_style,
        ),
        format_kotoha_prompt(
            domain="terminal", reading=hira_to_kata("こまんどがみつかりません"),
            prompt_style=prompt_style,
        ),
        format_kotoha_prompt(
            domain="mail", rag=format_rag_entry("アビーム", "アビーム"),
            left_ctx="2024年4月15日", reading=hira_to_kata("あびーむにれんらくした"),
            prompt_style=prompt_style,
        ),
    ]


def run_gguf_sanity(
    gguf_path: Path,
    binary_dir: Path,
    prompts: Sequence[str] | None = None,
    *,
    n_predict: int = 24,
    timeout: float = 180.0,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> list[dict[str, str]]:
    """Run the sanity prompts through ``llama-completion`` in raw mode.

    ``-no-cnv`` keeps llama.cpp from wrapping the KotohaV1 string in a chat
    template, and ``--temp 0`` makes the continuations reproducible.
    """
    binary: Path | None = None
    for name in ("llama-completion", "llama-cli"):
        candidate = binary_dir / name
        if candidate.exists():
            binary = candidate
            break
    prompts = list(prompts if prompts is not None else sanity_prompts(prompt_style))
    if binary is None:
        return [{"prompt": prompt, "output": "", "error": "no llama binary"} for prompt in prompts]
    results: list[dict[str, str]] = []
    for prompt in prompts:
        try:
            proc = subprocess.run(
                [str(binary), "-m", str(gguf_path), "-no-cnv", "--no-display-prompt",
                 "-p", prompt, "-n", str(n_predict), "--temp", "0"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout,
            )
            stdout = proc.stdout or ""
            if stdout.startswith(prompt):
                stdout = stdout[len(prompt):]
            results.append({
                "prompt": prompt,
                "output": truncate_at_stop(stdout.strip(), prompt_style)[-400:],
                "error": (proc.stderr or "").strip()[-200:] if proc.returncode else "",
            })
        except subprocess.TimeoutExpired:
            results.append({"prompt": prompt, "output": "", "error": "timeout"})
    return results


def file_sha256(path: str | os.PathLike[str]) -> str:
    """SHA-256 of a file, read in 8 MB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_gguf(
    model_dir: str | os.PathLike[str],
    workdir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    tag: str = "v2",
    log: Callable[[str], None] = _LOGGER,
    prompt_style: str = PROMPT_STYLE_KOTOHA_V1,
) -> dict[str, Any]:
    """Convert, quantize to Q4_K_M + Q8_0, sanity-check, and hash the artifacts."""
    workdir = Path(workdir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)
    llama_cpp_dir = resolve_llama_cpp_dir(workdir)
    binary_dir = ensure_llama_cpp(workdir)
    output_stem = gguf_output_stem(tag, prompt_style)
    # Tests commonly substitute a narrow 3-argument fake; only pass optional
    # keywords when the active converter implementation supports them.
    import inspect

    convert_parameters = inspect.signature(convert_to_gguf_f16).parameters
    convert_kwargs = (
        {"output_stem": output_stem}
        if "output_stem" in convert_parameters
        or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in convert_parameters.values())
        else {}
    )
    if "prompt_style" in convert_parameters or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in convert_parameters.values()
    ):
        f16 = convert_to_gguf_f16(
            model_dir, workdir, llama_cpp_dir, prompt_style=prompt_style, **convert_kwargs,
        )
    else:
        f16 = convert_to_gguf_f16(model_dir, workdir, llama_cpp_dir, **convert_kwargs)
    quants: dict[str, dict[str, Any]] = {}
    for kind in ("Q4_K_M", "Q8_0"):
        out = out_dir / f"{output_stem}-{kind}.gguf"
        quantize_gguf(binary_dir, f16, out, kind)
        quants[kind] = {
            "path": str(out),
            "filename": out.name,
            "sha256": file_sha256(out),
            "size": out.stat().st_size,
        }
        log(f"export: {out.name} {quants[kind]['size'] / 1e6:.1f} MB")
    sanity = run_gguf_sanity(
        out_dir / quants["Q4_K_M"]["filename"], binary_dir, prompt_style=prompt_style,
    )
    return {"f16": str(f16), "quants": quants, "sanity": sanity}


def write_metrics(path: str | os.PathLike[str], metrics: dict[str, Any]) -> Path:
    """Write the run metrics JSON (UTF-8, no ASCII escaping)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return target


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------


class Budget:
    """Soft wall-clock budget: stages share what is left, export time is reserved.

    Overrunning a stage never raises -- the stage flushes its gradients and the
    run continues -- so a slow Colab VM still ends with GGUFs on disk.
    """

    def __init__(self, max_minutes: float, *, reserve_minutes: float = 12.0) -> None:
        self.started = time.time()
        self.max_seconds = max_minutes * 60.0
        self.reserve_seconds = min(reserve_minutes * 60.0, self.max_seconds * 0.25)
        self.deadline = self.started + self.max_seconds
        self.train_deadline = self.deadline - self.reserve_seconds

    def remaining(self) -> float:
        """Seconds left before the export reserve must begin."""
        return max(0.0, self.train_deadline - time.time())

    def expired(self) -> bool:
        return self.remaining() <= 0.0

    def stage_deadline(self, share: float) -> float:
        """Deadline for a stage that may use ``share`` of the remaining budget."""
        return time.time() + self.remaining() * min(1.0, max(0.0, share))

    def elapsed_minutes(self) -> float:
        return (time.time() - self.started) / 60.0


# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------

#: Effective batch every preset must hit (rows per optimizer step).
TARGET_EFFECTIVE_BATCH = 128

PRESETS: dict[str, dict[str, Any]] = {
    "v2_smoke": {
        "description": (
            "~2 min proof on any GPU: 2k Stage 1 rows, 500 Stage 2, 200 Stage 3, "
            "50 dev items, Q4_K_M + Q8_0 export"
        ),
        "base_model": BASE_MODEL,
        "prompt_style": PROMPT_STYLE_KOTOHA_V1,
        "max_seq_len": MAX_SEQ_LEN,
        "micro_batch": 8,
        "grad_accum": 16,
        "mega_bucket": 512,
        "use_grad_checkpointing": False,
        "stage1_streamed": 2_000,
        "stage1_code_mix": 200,
        "stage1_lr_start": 1.5e-4,
        "stage1_lr_end": 1.5e-5,
        "stage1_eval_every": 1_000,
        "stage2_total": 500,
        "stage2_replay": 400,
        "stage2_families": {"retention": 25, "interference": 25, "register": 25, "rag": 25},
        "stage2_lr_start": 2.5e-5,
        "stage2_lr_end": 2.5e-6,
        "stage2_dev_per_family": 5,
        "stage3_pairs": 200,
        "stage3_replay": 200,
        "stage3_lr_start": 3e-6,
        "stage3_lr_end": 3e-7,
        "dev_items_per_shard": 25,
        "warmup_ratio": 0.02,
        "simpo_beta": 1.0,
        "simpo_gamma": 0.3,
        "simpo_sft_anchor": 0.5,
        "seed": 3407,
    },
    "v2_a100_6m": {
        "description": (
            "~55-75 min on a Colab A100 (40 GB): 5.5M streamed + 100k code-mix "
            "Stage 1, 400k Stage 2 (80% real replay), 20k real Mozc SimPO Stage 3"
        ),
        "base_model": BASE_MODEL,
        "prompt_style": PROMPT_STYLE_KOTOHA_V1,
        "max_seq_len": MAX_SEQ_LEN,
        "micro_batch": 64,
        "grad_accum": 2,
        "mega_bucket": MEGA_BUCKET,
        "use_grad_checkpointing": False,
        "stage1_streamed": 5_500_000,
        "stage1_code_mix": 100_000,
        "stage1_lr_start": 1.5e-4,
        "stage1_lr_end": 1.5e-5,
        "stage1_eval_every": 1_000_000,
        "stage2_total": 400_000,
        "stage2_replay": 320_000,
        "stage2_families": {
            "retention": 25_000, "interference": 25_000,
            "register": 15_000, "rag": 15_000,
        },
        "stage2_lr_start": 2.5e-5,
        "stage2_lr_end": 2.5e-6,
        "stage2_dev_per_family": 25,
        "stage3_pairs": 20_000,
        "stage3_replay": 20_000,
        "stage3_lr_start": 3e-6,
        "stage3_lr_end": 3e-7,
        "dev_items_per_shard": 250,
        "warmup_ratio": 0.02,
        "simpo_beta": 1.0,
        "simpo_gamma": 0.3,
        "simpo_sft_anchor": 0.5,
        "seed": 3407,
    },
    "v2_l4_3m": {
        "description": (
            "~70 min on a Colab L4 (24 GB): 2.8M streamed Stage 1 at micro-batch "
            "32 x grad-accum 4, 250k Stage 2, 12k real Mozc SimPO Stage 3"
        ),
        "base_model": BASE_MODEL,
        "prompt_style": PROMPT_STYLE_KOTOHA_V1,
        "max_seq_len": MAX_SEQ_LEN,
        "micro_batch": 32,
        "grad_accum": 4,
        "mega_bucket": MEGA_BUCKET,
        "use_grad_checkpointing": False,
        "stage1_streamed": 2_800_000,
        "stage1_code_mix": 60_000,
        "stage1_lr_start": 1.5e-4,
        "stage1_lr_end": 1.5e-5,
        "stage1_eval_every": 1_000_000,
        "stage2_total": 250_000,
        "stage2_replay": 200_000,
        "stage2_families": {
            "retention": 12_500, "interference": 12_500,
            "register": 12_500, "rag": 12_500,
        },
        "stage2_lr_start": 2.5e-5,
        "stage2_lr_end": 2.5e-6,
        "stage2_dev_per_family": 25,
        "stage3_pairs": 12_000,
        "stage3_replay": 12_000,
        "stage3_lr_start": 3e-6,
        "stage3_lr_end": 3e-7,
        "dev_items_per_shard": 250,
        "warmup_ratio": 0.02,
        "simpo_beta": 1.0,
        "simpo_gamma": 0.3,
        "simpo_sft_anchor": 0.5,
        "seed": 3407,
    },
    "ultra_l4_600k": {
        "description": (
            "Continual FT on a 24 GB L4 from zenz-v2.5-medium: 240k streamed + "
            "40k code-mix Stage 1, 200k Stage 2 (75% replay), 12k Mozc SimPO Stage 3"
        ),
        "base_model": "Miwa-Keita/zenz-v2.5-medium",
        "prompt_style": PROMPT_STYLE_ZENZ_KOTOHA,
        "max_seq_len": 256,
        "micro_batch": 32,
        "grad_accum": 4,
        "mega_bucket": MEGA_BUCKET,
        "use_grad_checkpointing": False,
        "stage1_streamed": 240_000,
        "stage1_code_mix": 40_000,
        "stage1_lr_start": 2e-5,
        "stage1_lr_end": 5e-6,
        "stage1_eval_every": 140_000,
        "stage2_total": 200_000,
        "stage2_replay": 150_000,
        "stage2_families": {
            "retention": 12_500, "interference": 12_500,
            "register": 12_500, "rag": 12_500,
        },
        "stage2_lr_start": 1e-5,
        "stage2_lr_end": 2e-6,
        "stage2_dev_per_family": 25,
        "stage3_pairs": 12_000,
        "stage3_replay": 12_000,
        "stage3_lr_start": 2e-6,
        "stage3_lr_end": 2e-7,
        "dev_items_per_shard": 250,
        "warmup_ratio": 0.02,
        "simpo_beta": 1.0,
        "simpo_gamma": 0.3,
        "simpo_sft_anchor": 0.5,
        "seed": 3407,
    },
}

_REQUIRED_PRESET_KEYS: tuple[str, ...] = (
    "base_model", "prompt_style", "max_seq_len", "micro_batch", "grad_accum", "mega_bucket",
    "use_grad_checkpointing", "stage1_streamed", "stage1_code_mix",
    "stage1_lr_start", "stage1_lr_end", "stage1_eval_every", "stage2_total",
    "stage2_replay", "stage2_families", "stage2_lr_start", "stage2_lr_end",
    "stage2_dev_per_family", "stage3_pairs", "stage3_replay", "stage3_lr_start",
    "stage3_lr_end", "dev_items_per_shard", "warmup_ratio", "simpo_beta",
    "simpo_gamma", "simpo_sft_anchor", "seed",
)


def validate_preset(name: str) -> dict[str, Any]:
    """Check a preset for internal consistency; raises ``ValueError`` when wrong.

    Guards the invariants that would silently ruin a Colab run: every key
    present, the family quotas adding up to the synthetic Stage 2 share, the
    effective batch matching, LRs decaying, and the mega-bucket holding at least
    one micro-batch.
    """
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    preset = PRESETS[name]
    missing = [key for key in _REQUIRED_PRESET_KEYS if key not in preset]
    if missing:
        raise ValueError(f"preset {name!r} missing keys: {missing}")
    validate_prompt_style(str(preset["prompt_style"]))
    families = preset["stage2_families"]
    if set(families) != set(STAGE2_FAMILIES):
        raise ValueError(f"preset {name!r} must define exactly {STAGE2_FAMILIES}")
    synthetic = preset["stage2_total"] - preset["stage2_replay"]
    if sum(families.values()) != synthetic:
        raise ValueError(
            f"preset {name!r}: family quotas sum to {sum(families.values())}, "
            f"expected the synthetic share {synthetic}"
        )
    if preset["micro_batch"] * preset["grad_accum"] != TARGET_EFFECTIVE_BATCH:
        raise ValueError(
            f"preset {name!r}: effective batch is "
            f"{preset['micro_batch'] * preset['grad_accum']}, expected {TARGET_EFFECTIVE_BATCH}"
        )
    for stage in ("stage1", "stage2", "stage3"):
        if preset[f"{stage}_lr_end"] > preset[f"{stage}_lr_start"]:
            raise ValueError(f"preset {name!r}: {stage} LR must decay")
    if preset["mega_bucket"] < preset["micro_batch"]:
        raise ValueError(f"preset {name!r}: mega_bucket must hold one micro-batch")
    return preset


# --------------------------------------------------------------------------
# Training orchestration
# --------------------------------------------------------------------------


def _setup_runtime(seed: int) -> Any:
    """Import torch, enable TF32 and seed the run; returns the torch module."""
    import torch

    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.manual_seed_all(seed)
        _LOGGER(f"gpu: {torch.cuda.get_device_name(0)}")
        _LOGGER(f"vram: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        _LOGGER("warning: no CUDA device; training will be extremely slow")
    return torch


def _detect_amp_mode(torch: Any) -> str:
    """Choose the automatic mixed-precision mode for the visible device.

    Ampere-and-newer CUDA GPUs keep the existing native BF16 path. Older CUDA
    GPUs such as the Tesla T4 use FP16 autocast with FP32 master weights, while
    CPU-only dry runs stay in FP32.
    """
    try:
        if not torch.cuda.is_available():
            return "fp32"
    except Exception:  # noqa: BLE001 - broken CUDA probes must not block CPU dry-runs
        return "fp32"
    get_device_capability = getattr(torch.cuda, "get_device_capability", None)
    if get_device_capability is not None:
        try:
            major, _minor = get_device_capability(0)
        except Exception:  # noqa: BLE001 - broken capability probes fall through to the BF16 probe
            major = None
        if major is not None and major < 8:
            return "fp16"
    try:
        if get_device_capability is None:
            try:
                return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
            except TypeError:
                pass
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    except Exception:  # noqa: BLE001 - old torch builds predate the BF16 probe
        return "fp16"


def _from_pretrained_with_dtype(auto_model_cls: Any, base: str, dtype: Any) -> Any:
    """Load a transformers model with ``dtype=``, falling back on old releases."""
    try:
        return auto_model_cls.from_pretrained(base, dtype=dtype)
    except TypeError as exc:
        message = str(exc)
        if "dtype" not in message or "unexpected" not in message:
            raise
        legacy_kwargs = {"torch_dtype": dtype}
        return auto_model_cls.from_pretrained(base, **legacy_kwargs)


def _cuda_total_vram_gb(torch: Any) -> float | None:
    """Total VRAM in decimal GB, or ``None`` when CUDA is unavailable."""
    try:
        if not torch.cuda.is_available():
            return None
        return float(torch.cuda.get_device_properties(0).total_memory) / 1e9
    except Exception:  # noqa: BLE001 - broken CUDA probes must not block CPU dry-runs
        return None


def _resolve_gpu_runtime_config(
    preset: dict[str, Any],
    torch: Any,
    requested_micro_batch: int | None,
    *,
    optimizer: str = "auto",
    force_grad_checkpointing: bool = False,
    disable_grad_checkpointing: bool = False,
    amp_mode: str = "bf16",
) -> dict[str, Any]:
    """Resolve batch shape, checkpointing, and optimizer for the visible GPU.

    Colab A100s keep the preset exactly. L4-class cards cap the automatic
    micro-batch at 32, while sub-12 GB consumer cards cap it at 16 and add
    activation checkpointing plus 8-bit AdamW. An explicit ``--micro-batch`` is
    never capped; gradient accumulation is still recalculated from the final
    micro-batch so the effective batch stays as close as possible to 128.
    """
    if optimizer not in {"auto", "adamw", "adamw8bit"}:
        raise ValueError(f"unknown optimizer {optimizer!r}")
    if force_grad_checkpointing and disable_grad_checkpointing:
        raise ValueError("grad checkpointing cannot be both forced and disabled")
    explicit_micro = requested_micro_batch is not None
    micro_batch = int(requested_micro_batch if explicit_micro else preset["micro_batch"])
    grad_accum = int(preset["grad_accum"])
    use_grad_checkpointing = bool(preset["use_grad_checkpointing"])
    optimizer_kind = "adamw" if optimizer == "auto" else optimizer
    total_gb = _cuda_total_vram_gb(torch)

    if total_gb is not None and total_gb < LARGE_GPU_VRAM_GB:
        tiny_gpu = total_gb < TINY_GPU_VRAM_GB
        cap = TINY_GPU_MICRO_BATCH if tiny_gpu else SMALL_GPU_MICRO_BATCH
        if amp_mode == "fp16" and total_gb < 18.0:
            # FP32 master weights plus FP16 activations are tightest on the
            # 15.36 GB Tesla T4; bs=16 leaves safe headroom at seq=192.
            cap = min(cap, TINY_GPU_MICRO_BATCH)
        if not explicit_micro and micro_batch > cap:
            _LOGGER(
                f"vram {total_gb:.0f} GB < {LARGE_GPU_VRAM_GB:.0f} GB: "
                f"micro-batch {micro_batch} -> {cap}"
            )
            micro_batch = cap
        grad_accum = max(1, round(TARGET_EFFECTIVE_BATCH / micro_batch))
        if tiny_gpu:
            if not use_grad_checkpointing:
                _LOGGER(
                    f"vram {total_gb:.0f} GB < {TINY_GPU_VRAM_GB:.0f} GB: "
                    "enabling activation checkpointing"
                )
            use_grad_checkpointing = True
            if optimizer == "auto":
                optimizer_kind = "adamw8bit"
    if disable_grad_checkpointing and use_grad_checkpointing:
        _LOGGER("--no-grad-checkpointing: disabling activation checkpointing")
        use_grad_checkpointing = False
    elif force_grad_checkpointing and not use_grad_checkpointing:
        _LOGGER("--grad-checkpointing: enabling activation checkpointing")
        use_grad_checkpointing = True
    return {
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "use_grad_checkpointing": use_grad_checkpointing,
        "optimizer": optimizer_kind,
        "vram_gb": total_gb,
        "amp_mode": amp_mode,
    }


def _detect_micro_batch(preset: dict[str, Any], torch: Any, requested: int | None) -> int:
    """Backward-compatible micro-batch view of :func:`_resolve_gpu_runtime_config`."""
    return int(_resolve_gpu_runtime_config(preset, torch, requested)["micro_batch"])


def train_and_export(
    *,
    preset_name: str,
    banned: frozenset[str],
    stage3_pairs: list[dict[str, Any]],
    out_dir: str | os.PathLike[str] = DEFAULT_OUT_DIR,
    work_dir: str | os.PathLike[str] = DEFAULT_WORK_DIR,
    base_model: str | None = None,
    max_minutes: float = 110.0,
    micro_batch: int | None = None,
    optimizer: str = "auto",
    stage1_rows: int | None = None,
    stage1_eval_every: int | None = None,
    force_grad_checkpointing: bool = False,
    disable_grad_checkpointing: bool = False,
    torch_compile: bool = False,
    tag: str = "v2",
    prompt_style: str | None = None,
    log: Callable[[str], None] = _LOGGER,
) -> dict[str, Any]:
    """Run the 3-stage curriculum, dev-gate the checkpoints, and export GGUFs.

    Both BF16 and FP16 keep FP32 master weights for AdamW; autocast only lowers
    the forward/backward activations. On sub-12 GB GPUs the automatic runtime
    config compensates for the extra master-weight/optimizer memory with
    activation checkpointing plus 8-bit AdamW.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    preset = validate_preset(preset_name)
    prompt_style = validate_prompt_style(prompt_style or str(preset["prompt_style"]))
    base = base_model or str(preset["base_model"])
    torch = _setup_runtime(int(preset["seed"]))
    amp_mode = _detect_amp_mode(torch)
    log(f"precision: amp_mode={amp_mode}")
    budget = Budget(max_minutes)
    max_seq_len = int(preset["max_seq_len"])
    runtime_config = _resolve_gpu_runtime_config(
        preset, torch, micro_batch,
        optimizer=optimizer,
        force_grad_checkpointing=force_grad_checkpointing,
        disable_grad_checkpointing=disable_grad_checkpointing,
        amp_mode=amp_mode,
    )
    plan_micro = int(runtime_config["micro_batch"])
    grad_accum = int(runtime_config["grad_accum"])
    optimizer_kind = str(runtime_config["optimizer"])
    dev_per_shard = int(preset["dev_items_per_shard"])
    use_grad_checkpointing = bool(runtime_config["use_grad_checkpointing"])
    stage1_streamed = int(stage1_rows) if stage1_rows is not None else int(preset["stage1_streamed"])
    stage1_eval_every_rows = (
        int(stage1_eval_every)
        if stage1_eval_every is not None else int(preset["stage1_eval_every"])
    )

    log(f"loading {base}")
    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    log(f"eos_token_id={resolve_eos_token_id(tokenizer)} bos={tokenizer.bos_token_id}")
    # BF16/FP16 autocast must not lower the master weights themselves: small
    # Stage 2/3 AdamW updates would otherwise round to zero in BF16 storage.
    model_dtype = torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _from_pretrained_with_dtype(AutoModelForCausalLM, base, model_dtype).to(device)
    if prompt_style == PROMPT_STYLE_ZENZ_KOTOHA:
        _disable_dropout(model)
        log("zero-dropout enabled for zenz-kotoha continual fine-tuning")
    if torch_compile:
        log("torch.compile enabled")
        model = torch.compile(model)

    work_path = Path(work_dir)
    out_path = Path(out_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {
        "tag": tag,
        "preset": preset_name,
        "base_model": base,
        "prompt_style": prompt_style,
        "max_seq_len": max_seq_len,
        "micro_batch": plan_micro,
        "grad_accum": grad_accum,
        "effective_batch": plan_micro * grad_accum,
        "optimizer": optimizer_kind,
        "amp_mode": amp_mode,
        "stage1_streamed": stage1_streamed,
        "max_minutes": max_minutes,
        "banned_strings": len(banned),
        "dev": {},
        "stages": {},
        "stage1_progress": [],
        "single_file_standalone": True,
    }

    # -- held-out dev_500, reserved BEFORE Stage 1 and never trained on -----
    log(f"reserving {dev_per_shard * 2} dev rows (never trained on)")
    dev_stats = StreamStats()
    dev_items, held_out_keys = reserve_dev_set(
        banned=banned, per_shard=dev_per_shard, stats=dev_stats, prompt_style=prompt_style,
    )
    if not dev_items:
        raise RuntimeError("dev reservation produced no clean rows; refusing to continue")
    metrics["dev"]["reserved"] = {
        "items": len(dev_items),
        "with_ctx": sum(1 for item in dev_items if item["with_ctx"]),
        "no_ctx": sum(1 for item in dev_items if not item["with_ctx"]),
        **dev_stats.as_dict(),
    }
    metrics["dev"]["base"] = evaluate_dev(
        model, tokenizer, dev_items, log=log, amp_mode=amp_mode, prompt_style=prompt_style,
    )

    stage2_dev, stage2_dev_keys = reserve_stage2_dev(
        int(preset["stage2_dev_per_family"]), seed=int(preset["seed"]), banned=banned,
        prompt_style=prompt_style,
    )
    metrics["dev"]["stage2_items"] = len(stage2_dev)
    held_out_from_training = held_out_keys | stage2_dev_keys
    checkpoint_metrics: dict[str, dict[str, Any]] = {}
    stage1_stats = StreamStats()
    stage2_stats = StreamStats()

    # -- Stage 1: general SFT + code mix -----------------------------------
    def stage1_eval(stage: str, rows: int) -> dict[str, Any]:
        """Mid-Stage-1 checkpoint + dev evaluation every N rows."""
        checkpoint = save_checkpoint(model, tokenizer, work_path / "ckpt_stage1")
        result = evaluate_dev(
            model, tokenizer, dev_items, log=log, amp_mode=amp_mode, prompt_style=prompt_style,
        )
        return {
            "stage": stage,
            "rows": rows,
            "acc1": result["acc1"],
            "cer": result["cer"],
            "checkpoint": str(checkpoint),
        }

    stage1_total_rows = stage1_streamed + int(preset["stage1_code_mix"])
    log(
        f"stage 1: {stage1_streamed:,} streamed + "
        f"{preset['stage1_code_mix']:,} code-mix rows"
    )
    metrics["stages"]["stage1"] = train_sft_stage(
        model, tokenizer,
        iter_stage1_records(
            streamed=stage1_streamed,
            code_mix=int(preset["stage1_code_mix"]),
            banned=banned, held_out_keys=held_out_from_training,
            stats=stage1_stats, seed=int(preset["seed"]), prompt_style=prompt_style,
        ),
        stage_name="stage1",
        planned_rows=stage1_total_rows,
        lr_start=float(preset["stage1_lr_start"]),
        lr_end=float(preset["stage1_lr_end"]),
        micro_batch=plan_micro,
        grad_accum=grad_accum,
        warmup_ratio=float(preset["warmup_ratio"]),
        deadline=budget.stage_deadline(0.72),
        max_seq_len=max_seq_len,
        use_grad_checkpointing=use_grad_checkpointing,
        optimizer_kind=optimizer_kind,
        amp_mode=amp_mode,
        eval_every_rows=stage1_eval_every_rows,
        eval_fn=stage1_eval,
        evals=metrics["stage1_progress"],
        prompt_style=prompt_style,
    )
    metrics["stages"]["stage1"]["stream"] = stage1_stats.as_dict()
    save_checkpoint(model, tokenizer, work_path / "ckpt_stage1")
    metrics["dev"]["after_stage1"] = evaluate_dev(
        model, tokenizer, dev_items, log=log, amp_mode=amp_mode, prompt_style=prompt_style,
    )

    # -- Stage 2: 80% real replay + 20% rich synthetic ---------------------
    if budget.expired():
        log("budget exhausted before stage 2; skipping the polish")
        metrics["stages"]["stage2"] = {"skipped": "budget"}
    else:
        log(
            f"stage 2: {preset['stage2_replay']:,} replay + "
            f"{preset['stage2_total'] - preset['stage2_replay']:,} synthetic rows"
        )
        metrics["stages"]["stage2"] = train_sft_stage(
            model, tokenizer,
            iter_stage2_records(
                total=int(preset["stage2_total"]),
                replay=int(preset["stage2_replay"]),
                families=dict(preset["stage2_families"]),
                banned=banned, held_out_keys=held_out_from_training,
                stats=stage2_stats, seed=int(preset["seed"]), prompt_style=prompt_style,
            ),
            stage_name="stage2",
            planned_rows=int(preset["stage2_total"]),
            lr_start=float(preset["stage2_lr_start"]),
            lr_end=float(preset["stage2_lr_end"]),
            micro_batch=plan_micro,
            grad_accum=grad_accum,
            warmup_ratio=float(preset["warmup_ratio"]),
            deadline=budget.stage_deadline(0.8),
            max_seq_len=max_seq_len,
            use_grad_checkpointing=use_grad_checkpointing,
            optimizer_kind=optimizer_kind,
            amp_mode=amp_mode,
            prompt_style=prompt_style,
        )
        metrics["stages"]["stage2"]["stream"] = stage2_stats.as_dict()
        save_checkpoint(model, tokenizer, work_path / "ckpt_stage2")
        dev500 = evaluate_dev(
            model, tokenizer, dev_items, log=log, amp_mode=amp_mode, prompt_style=prompt_style,
        )
        stage2_dev_result = (
            evaluate_dev(
                model, tokenizer, stage2_dev, log=log, amp_mode=amp_mode, prompt_style=prompt_style,
            )
            if stage2_dev else {"items": 0, "acc1": 0.0, "cer": 0.0}
        )
        checkpoint_metrics["ckpt_stage2"] = {
            "dev500": dev500,
            "stage2_dev": stage2_dev_result,
            "acc1": dev500["acc1"],
            "cer": dev500["cer"],
        }

    # -- Stage 3: real Mozc hard negatives + replay, dev-gated -------------
    if not stage3_pairs:
        log("no harvested hard negatives: skipping stage 3")
        metrics["stages"]["stage3"] = {"skipped": "no pairs"}
    elif budget.expired():
        log("budget exhausted before stage 3; skipping SimPO")
        metrics["stages"]["stage3"] = {"skipped": "budget"}
    else:
        log(
            f"stage 3: {preset['stage3_pairs']:,} Mozc pairs "
            f"+ {preset['stage3_replay']:,} replay rows"
        )
        metrics["stages"]["stage3"] = train_simpo_stage(
            model, tokenizer,
            iter_stage3_records(
                stage3_pairs, banned=banned, held_out_keys=held_out_from_training,
                limit=int(preset["stage3_pairs"]), prompt_style=prompt_style,
            ),
            iter_filtered_records(
                iter_mixed_rows(SHARD_FILES),
                banned=banned, held_out_keys=held_out_from_training,
                limit=int(preset["stage3_replay"]), prompt_style=prompt_style,
            ),
            planned_rows=int(preset["stage3_pairs"]) + int(preset["stage3_replay"]),
            lr_start=float(preset["stage3_lr_start"]),
            lr_end=float(preset["stage3_lr_end"]),
            micro_batch=plan_micro,
            grad_accum=grad_accum,
            warmup_ratio=float(preset["warmup_ratio"]),
            deadline=budget.stage_deadline(0.85),
            beta=float(preset["simpo_beta"]),
            gamma=float(preset["simpo_gamma"]),
            sft_anchor=float(preset["simpo_sft_anchor"]),
            max_seq_len=max_seq_len,
            use_grad_checkpointing=use_grad_checkpointing,
            optimizer_kind=optimizer_kind,
            amp_mode=amp_mode,
            prompt_style=prompt_style,
            disable_grad_checkpointing=disable_grad_checkpointing,
        )
        save_checkpoint(model, tokenizer, work_path / "ckpt_stage3")
        dev500 = evaluate_dev(
            model, tokenizer, dev_items, log=log, amp_mode=amp_mode, prompt_style=prompt_style,
        )
        checkpoint_metrics["ckpt_stage3"] = {
            "dev500": dev500,
            "acc1": dev500["acc1"],
            "cer": dev500["cer"],
        }

    # -- dev gate ----------------------------------------------------------
    metrics["checkpoint_metrics"] = checkpoint_metrics
    if checkpoint_metrics:
        best = select_best_checkpoint(checkpoint_metrics)
        best_dir = work_path / best
        metrics["best_checkpoint"] = best
        log(f"dev gate: {best} wins {checkpoint_metrics}")
    else:
        best_dir = work_path / "ckpt_stage1"
        metrics["best_checkpoint"] = best_dir.name
        log("dev gate: no dev metrics, exporting the Stage 1 checkpoint")

    # -- GGUF export in the VM --------------------------------------------
    log(f"exporting GGUF from {best_dir} at {budget.elapsed_minutes():.1f} min")
    export = export_gguf(
        best_dir, work_path / "gguf", out_path, tag=tag, log=log, prompt_style=prompt_style,
    )
    metrics["export"] = {
        "source_checkpoint": best_dir.name,
        "f16": export["f16"],
        "files": {
            kind: {
                "filename": entry["filename"],
                "sha256": entry["sha256"],
                "size": entry["size"],
            }
            for kind, entry in export["quants"].items()
        },
        "sanity": export["sanity"],
    }
    metrics["wall_minutes"] = round(budget.elapsed_minutes(), 1)
    metrics_path = write_metrics(
        out_path / f"{gguf_output_stem(tag, prompt_style)}-metrics.json", metrics,
    )
    metrics["metrics_path"] = str(metrics_path)
    log(f"metrics written to {metrics_path}")
    return metrics


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone Colab A100/L4 trainer for Kotoha-LFM2-350M-v2",
    )
    parser.add_argument("--preset", default="v2_a100_6m", choices=sorted(PRESETS))
    parser.add_argument("--base-model", default=None, help=f"default: {BASE_MODEL}")
    parser.add_argument(
        "--prompt-style", choices=PROMPT_STYLES, default=None,
        help="prompt format; default comes from the preset (kotoha-v1 for v2 presets)",
    )
    parser.add_argument("--max-minutes", type=float, default=110.0,
                        help="soft wall-clock budget before GGUF export (default 110)")
    parser.add_argument("--micro-batch", type=int, default=None,
                        help="override the preset micro-batch (VRAM-aware auto-capping)")
    parser.add_argument("--optimizer", choices=("auto", "adamw", "adamw8bit"), default="auto",
                        help="optimizer implementation (auto picks 8-bit AdamW under 12 GB)")
    parser.add_argument("--stage1-rows", type=int, default=None,
                        help="override the preset number of streamed Stage 1 rows")
    checkpointing = parser.add_mutually_exclusive_group()
    checkpointing.add_argument("--grad-checkpointing", action="store_true",
                               help="force activation checkpointing on")
    checkpointing.add_argument("--no-grad-checkpointing", action="store_true",
                               help="disable automatic activation checkpointing")
    parser.add_argument("--stage1-eval-every", type=int, default=None,
                        help="override the Stage 1 periodic dev-eval row interval")
    parser.add_argument("--content-dir", default=str(CONTENT_DIR))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--banned-path", default=None)
    parser.add_argument("--hard-negatives", default=None)
    parser.add_argument("--tag", default="v2")
    parser.add_argument("--compile", action="store_true",
                        help="wrap the model in torch.compile")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the resolved plan and exit without loading torch")
    return parser


def resolve_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve CLI arguments into the concrete run plan (no side effects)."""
    content = Path(args.content_dir).expanduser()
    preset = validate_preset(args.preset)
    seed = args.seed if args.seed is not None else preset["seed"]
    micro_batch = args.micro_batch or preset["micro_batch"]
    stage1_rows_override = getattr(args, "stage1_rows", None)
    stage1_streamed = (
        int(stage1_rows_override)
        if stage1_rows_override is not None else int(preset["stage1_streamed"])
    )
    prompt_style = validate_prompt_style(
        getattr(args, "prompt_style", None) or str(preset["prompt_style"])
    )
    return {
        "preset": args.preset,
        "base_model": args.base_model or preset["base_model"],
        "prompt_style": prompt_style,
        "max_minutes": args.max_minutes,
        "micro_batch": micro_batch,
        "grad_accum": preset["grad_accum"],
        "optimizer": getattr(args, "optimizer", "auto"),
        "grad_checkpointing": bool(getattr(args, "grad_checkpointing", False)),
        "no_grad_checkpointing": bool(getattr(args, "no_grad_checkpointing", False)),
        "effective_batch": micro_batch * preset["grad_accum"],
        "max_seq_len": preset["max_seq_len"],
        "mega_bucket": preset["mega_bucket"],
        "stage1": {
            "streamed": stage1_streamed,
            "code_mix": preset["stage1_code_mix"],
            "lr": f"{preset['stage1_lr_start']:g} -> {preset['stage1_lr_end']:g}",
            "eval_every_rows": (
                int(args.stage1_eval_every)
                if getattr(args, "stage1_eval_every", None) is not None
                else preset["stage1_eval_every"]
            ),
        },
        "stage2": {
            "total": preset["stage2_total"],
            "replay": preset["stage2_replay"],
            "families": preset["stage2_families"],
            "lr": f"{preset['stage2_lr_start']:g} -> {preset['stage2_lr_end']:g}",
        },
        "stage3": {
            "pairs": preset["stage3_pairs"],
            "replay": preset["stage3_replay"],
            "lr": f"{preset['stage3_lr_start']:g} -> {preset['stage3_lr_end']:g}",
            "simpo": (
                f"beta={preset['simpo_beta']} gamma={preset['simpo_gamma']} "
                f"anchor={preset['simpo_sft_anchor']}"
            ),
        },
        "dev_items": preset["dev_items_per_shard"] * 2,
        "banned_path": str(
            Path(args.banned_path) if args.banned_path else content / BANNED_FILENAME
        ),
        "stage3_path": str(
            Path(args.hard_negatives) if args.hard_negatives else content / STAGE3_FILENAME
        ),
        "out_dir": str(Path(args.out_dir) if args.out_dir else content / "out"),
        "work_dir": str(Path(args.work_dir) if args.work_dir else content / "work"),
        "compile": bool(args.compile),
        "seed": seed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: resolve the plan, load the data files, train, export."""
    args = build_arg_parser().parse_args(argv)
    plan = resolve_plan(args)
    _LOGGER(json.dumps(plan, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0
    banned = load_banned_strings(plan["banned_path"])
    _LOGGER(f"banned strings: {len(banned)}")
    pairs = load_stage3_pairs(plan["stage3_path"])
    _LOGGER(f"stage 3 hard negatives: {len(pairs)}")
    metrics = train_and_export(
        preset_name=plan["preset"],
        banned=banned,
        stage3_pairs=pairs,
        out_dir=plan["out_dir"],
        work_dir=plan["work_dir"],
        base_model=plan["base_model"],
        max_minutes=plan["max_minutes"],
        micro_batch=args.micro_batch,
        optimizer=plan["optimizer"],
        stage1_rows=plan["stage1"]["streamed"],
        stage1_eval_every=plan["stage1"]["eval_every_rows"],
        force_grad_checkpointing=plan["grad_checkpointing"],
        disable_grad_checkpointing=plan["no_grad_checkpointing"],
        torch_compile=plan["compile"],
        tag=args.tag,
        prompt_style=plan["prompt_style"],
    )
    _LOGGER(json.dumps(
        {
            "best_checkpoint": metrics.get("best_checkpoint"),
            "metrics_path": metrics.get("metrics_path"),
            "export": metrics.get("export", {}).get("files", {}),
            "wall_minutes": metrics.get("wall_minutes"),
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
