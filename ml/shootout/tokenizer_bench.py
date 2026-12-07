"""Tokenizer compression shootout: Zenz v3 vs modern 150M-350M candidates.

Measures real tokenization over the 200 AJIMEE-Bench items and the 60
``kotoha_hard`` items (plus a code-mix subset) for:

* ``zenz-v3`` (character-level reference; real vocab read from GGUF metadata)
* ``nagamochi-v1-stage1`` (character-level; real vocab from GGUF metadata)
* ``ku-nlp/gpt2-small-japanese-char`` (character-level; vocab from HF config)
* ``LiquidAI/LFM2-350M`` / ``LFM2-350M-ENJP-MT`` (65k SentencePiece/BPE hybrid)
* ``llm-jp/llm-jp-3-150m`` (99k unigram, pure Japanese)
* ``Qwen/Qwen3-0.6B`` (reference comparator)

Tokenizers are loaded from a local cache directory (default:
``<data>/models/tokenizers``) and downloaded from Hugging Face with
``huggingface-hub`` when missing. Heavy ML stacks are NOT required: only
``tokenizers`` + ``huggingface-hub``.

Usage::

    python tokenizer_bench.py [--ajimee-path P] [--kotoha-path P]
                              [--cache-dir D] [--json-out P]

Prints a Markdown table. Raw JSON metrics go to ``--json-out`` (default: in
the cache dir, which lives outside the git tree).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    from bench.datasets import load_ajimee, load_kotoha_hard  # repo-relative run
except ImportError:  # running as a script from ml/shootout/
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from bench.datasets import load_ajimee, load_kotoha_hard

from train.dataset_builder import CODE_MIX_INJECTIONS

try:
    from train.dataset_builder import parse_kotoha_prompt  # noqa: F401
except ImportError:
    pass

__all__ = [
    "TokenizerLike",
    "CharTokenizer",
    "read_gguf_vocab_size",
    "HF_TOKENIZERS",
    "measure_tokenizer",
    "run_tokenizer_shootout",
    "render_tokenizer_table",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
MELTYPE_MODELS = Path.home() / ".local" / "share" / "Meltype" / "models"
DEFAULT_TOKENIZER_CACHE = REPO_ROOT / "data" / "models" / "tokenizers"


# --------------------------------------------------------------------------
# Tokenizers
# --------------------------------------------------------------------------


class TokenizerLike:
    """Minimal tokenizer interface: ``encode`` and ``vocab_size``."""

    name: str = "?"
    source: str = "?"
    vocab_size: int = 0

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError


class CharTokenizer(TokenizerLike):
    """Character-level tokenizer (Zenz v3 / nagamochi / ku-nlp char models).

    These models tokenize Japanese text one character at a time (plus special
    tokens), so token count == character count for the conversion corpora
    measured here. ``vocab_size`` comes from the model's real metadata.
    """

    def __init__(self, name: str, vocab_size: int, source: str):
        self.name = name
        self.source = source
        self.vocab_size = vocab_size

    def encode(self, text: str) -> list[int]:
        return [0] * len(text)  # 1 token per character; ids irrelevant here


# --------------------------------------------------------------------------
# Minimal GGUF metadata reader (for real vocab sizes)
# --------------------------------------------------------------------------

_GGUF_MAGIC = b"GGUF"
_GGUF_V1, _GGUF_V2, _GGUF_V3 = 1, 2, 3

# scalar types: (struct fmt, size)
_SCALARS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # u8
    1: ("<b", 1),   # i8
    2: ("<H", 2),   # u16
    3: ("<h", 2),   # i16
    4: ("<I", 4),   # u32
    5: ("<i", 4),   # i32
    6: ("<f", 4),   # f32
    7: ("<?", 1),   # bool
    10: ("<Q", 8),  # u64
    11: ("<q", 8),  # i64
    12: ("<d", 8),  # f64
}
TYPE_STRING = 8
TYPE_ARRAY = 9


class _GGUFReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def _read(self, fmt: str, size: int) -> Any:
        (value,) = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return value

    def u32(self) -> int:
        return self._read("<I", 4)

    def u64(self) -> int:
        return self._read("<Q", 8)

    def string(self) -> str:
        length = self.u64()
        raw = self.data[self.pos:self.pos + length]
        self.pos += length
        return raw.decode("utf-8", errors="replace")

    def value(self, value_type: int) -> Any:
        if value_type == TYPE_STRING:
            return self.string()
        if value_type == TYPE_ARRAY:
            elem_type = self.u32()
            count = self.u64()
            return [self.value(elem_type) for _ in range(count)]
        fmt, size = _SCALARS[value_type]
        return self._read(fmt, size)


def read_gguf_vocab_size(gguf_path: str | Path) -> int:
    """Read ``tokenizer.ggml.tokens`` length from GGUF metadata.

    Stops as soon as the key is found, so only the metadata header is parsed.
    Raises ``ValueError`` if the key is absent.
    """
    data = Path(gguf_path).read_bytes()
    reader = _GGUFReader(data)
    if reader.data[:4] != _GGUF_MAGIC:
        raise ValueError(f"not a GGUF file: {gguf_path}")
    reader.pos = 4
    version = reader.u32()
    if version not in (_GGUF_V1, _GGUF_V2, _GGUF_V3):
        raise ValueError(f"unsupported GGUF version {version}")
    if version == _GGUF_V1:
        raise ValueError("GGUF v1 not supported")
    reader.u64()  # tensor count
    kv_count = reader.u64()
    for _ in range(kv_count):
        key = reader.string()
        value_type = reader.u32()
        if key == "tokenizer.ggml.tokens":
            if value_type != TYPE_ARRAY:
                raise ValueError("tokenizer.ggml.tokens is not an array")
            elem_type = reader.u32()
            count = reader.u64()
            return count
        reader.value(value_type)  # skip
    raise ValueError(f"tokenizer.ggml.tokens not found in {gguf_path}")


# --------------------------------------------------------------------------
# HF tokenizer loading (cached)
# --------------------------------------------------------------------------

#: repo id -> (display name, cached filename)
HF_TOKENIZERS: dict[str, tuple[str, str]] = {
    "LiquidAI/LFM2-350M": ("LFM2-350M", "LFM2-350M.tokenizer.json"),
    "LiquidAI/LFM2-350M-ENJP-MT": ("LFM2-350M-ENJP-MT", "LFM2-350M-ENJP-MT.tokenizer.json"),
    "llm-jp/llm-jp-3-150m": ("llm-jp-3-150m", "llm-jp-3-150m.tokenizer.json"),
    "Qwen/Qwen3-0.6B": ("Qwen3-0.6B", "Qwen3-0.6B.tokenizer.json"),
}

KU_NLP_CHAR_REPO = "ku-nlp/gpt2-small-japanese-char"


def load_hf_tokenizer(repo: str, cache_dir: Path) -> TokenizerLike:
    """Load a HF fast tokenizer from cache, downloading via hf_hub if needed."""
    from tokenizers import Tokenizer

    name, filename = HF_TOKENIZERS[repo]
    cached = cache_dir / filename
    if not cached.exists():
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(repo_id=repo, filename="tokenizer.json")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(Path(downloaded).read_bytes())
    tok = Tokenizer.from_file(str(cached))
    wrapper = TokenizerLike()
    wrapper.name = name
    wrapper.source = repo
    wrapper.encode = lambda text: tok.encode(text, add_special_tokens=False).ids
    wrapper.vocab_size = tok.get_vocab_size()
    return wrapper


def load_char_tokenizer_from_hf_config(repo: str, cache_dir: Path, display_name: str) -> TokenizerLike:
    """Character-level tokenizer whose vocab size comes from the HF config."""
    import urllib.request

    config_cache = cache_dir / f"{display_name}.config.json"
    if config_cache.exists():
        vocab_size = json.loads(config_cache.read_text())["vocab_size"]
    else:
        url = f"https://huggingface.co/{repo}/resolve/main/config.json"
        with urllib.request.urlopen(url, timeout=30) as resp:
            config = json.loads(resp.read().decode())
        cache_dir.mkdir(parents=True, exist_ok=True)
        config_cache.write_text(json.dumps(config))
        vocab_size = config["vocab_size"]
    return CharTokenizer(display_name, vocab_size, source=repo)


# --------------------------------------------------------------------------
# Corpora
# --------------------------------------------------------------------------


@dataclass
class Corpus:
    name: str
    readings: list[str]
    outputs: list[str]

    @property
    def size(self) -> int:
        return len(self.readings)


def _resolve_data_file(*candidates: Path) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_corpora(ajimee_path: Path | None, kotoha_path: Path | None) -> dict[str, Corpus]:
    env_ajimee = os.environ.get("AJIMEE_BENCH_PATH")
    ajimee = ajimee_path or _resolve_data_file(
        *([Path(env_ajimee).expanduser()] if env_ajimee else []),
        REPO_ROOT / "data/ajimee_bench/evaluation_items.json",
    )
    kotoha = kotoha_path or _resolve_data_file(
        REPO_ROOT / "ml/datasets/kotoha_hard.json",
    )
    corpora: dict[str, Corpus] = {}
    if ajimee is None or kotoha is None:
        raise FileNotFoundError(
            "AJIMEE-Bench evaluation_items.json and kotoha_hard.json are required; "
            "pass --ajimee-path or set AJIMEE_BENCH_PATH"
        )
    ajimee_items = load_ajimee(str(ajimee))
    corpora["ajimee200"] = Corpus(
        "ajimee200",
        [item.input for item in ajimee_items],
        [item.expected_output[0] for item in ajimee_items],
    )
    kotoha_items = load_kotoha_hard(str(kotoha))
    corpora["kotoha_hard60"] = Corpus(
        "kotoha_hard60",
        [item.input for item in kotoha_items],
        [item.expected_output[0] for item in kotoha_items],
    )
    code_mix = [item for item in kotoha_items if "code" in item.category]
    code_mix_readings = [item.input for item in code_mix] + [r for r, _ in CODE_MIX_INJECTIONS]
    code_mix_outputs = [item.expected_output[0] for item in code_mix] + [t for _, t in CODE_MIX_INJECTIONS]
    corpora["code_mix"] = Corpus("code_mix", code_mix_readings, code_mix_outputs)
    return corpora


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


def measure_tokenizer(tokenizer: TokenizerLike, corpora: dict[str, Corpus]) -> dict[str, Any]:
    """Compute compression metrics for one tokenizer over all corpora.

    ``compression_vs_zenz`` = zenz_tokens / model_tokens on the same corpus
    (zenz is 1 token/char, so this equals chars-per-token of the model).
    """
    metrics: dict[str, Any] = {
        "name": tokenizer.name,
        "source": tokenizer.source,
        "vocab_size": tokenizer.vocab_size,
    }
    for corpus_name, corpus in corpora.items():
        reading_tokens = sum(len(tokenizer.encode(t)) for t in corpus.readings)
        output_tokens = sum(len(tokenizer.encode(t)) for t in corpus.outputs)
        output_chars = sum(len(t) for t in corpus.outputs)
        total_tokens = reading_tokens + output_tokens
        total_chars = sum(len(t) for t in corpus.readings) + output_chars
        metrics[corpus_name] = {
            "n": corpus.size,
            "avg_tokens_reading": round(reading_tokens / corpus.size, 2),
            "avg_tokens_output": round(output_tokens / corpus.size, 2),
            "chars_per_token_output": round(output_chars / output_tokens, 3) if output_tokens else 0.0,
            "compression_vs_zenz": round(total_chars / total_tokens, 3) if total_tokens else 0.0,
        }
    return metrics


def render_tokenizer_table(results: list[dict[str, Any]]) -> str:
    """Render the comparison Markdown table (also embedded into SHOOTOUT.md)."""
    header = (
        "| Tokenizer | Vocab | AJIMEE-200 avg tokens (reading / output) "
        "| Hard-60 avg tokens (reading / output) | Chars/token (output, AJIMEE) "
        "| Code-mix chars/token | Compression vs zenz |"
    )
    lines = [header, "|---|---|---|---|---|---|---|"]
    for m in results:
        aj = m["ajimee200"]
        kh = m["kotoha_hard60"]
        cm = m["code_mix"]
        lines.append(
            f"| {m['name']} | {m['vocab_size']:,} "
            f"| {aj['avg_tokens_reading']:.1f} / {aj['avg_tokens_output']:.1f} "
            f"| {kh['avg_tokens_reading']:.1f} / {kh['avg_tokens_output']:.1f} "
            f"| {aj['chars_per_token_output']:.2f} "
            f"| {cm['chars_per_token_output']:.2f} "
            f"| {aj['compression_vs_zenz']:.2f}x |"
        )
    return "\n".join(lines)


def default_gguf_vocab_sources() -> list[tuple[str, Path]]:
    """Local GGUF files whose real vocab sizes back the char tokenizers."""
    return [
        ("zenz-v3.2-small", Path("/usr/lib/mozkey-ibg/models/zenz-v3.2-small-Q5_K_M.gguf")),
        ("zenz-v3-medium-ultra", MELTYPE_MODELS / "zenz-v3-medium-ultra-Q8_0.gguf"),
        ("nagamochi-v1-stage1", REPO_ROOT / "data/models/gguf/nagamochi-v1-stage1-Q5_K_M.gguf"),
    ]


def run_tokenizer_shootout(
    *,
    ajimee_path: Path | None = None,
    kotoha_path: Path | None = None,
    cache_dir: Path | None = None,
    gguf_vocab_sources: Sequence[tuple[str, Path]] = (),
) -> list[dict[str, Any]]:
    """Run the full tokenizer shootout and return per-model metric dicts."""
    cache_dir = cache_dir or DEFAULT_TOKENIZER_CACHE
    corpora = load_corpora(ajimee_path, kotoha_path)

    tokenizers: list[TokenizerLike] = []
    for name, gguf_path in gguf_vocab_sources:
        if gguf_path.exists():
            tokenizers.append(CharTokenizer(name, read_gguf_vocab_size(gguf_path), f"GGUF ({gguf_path.name})"))
        else:
            tokenizers.append(CharTokenizer(name, 0, "GGUF missing"))
    tokenizers.append(load_char_tokenizer_from_hf_config(KU_NLP_CHAR_REPO, cache_dir, "ku-nlp-gpt2-small-japanese-char"))
    for repo in HF_TOKENIZERS:
        tokenizers.append(load_hf_tokenizer(repo, cache_dir))
    return [measure_tokenizer(t, corpora) for t in tokenizers]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kotoha tokenizer compression shootout")
    parser.add_argument("--ajimee-path", type=Path, default=None)
    parser.add_argument("--kotoha-path", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    default_cache = DEFAULT_TOKENIZER_CACHE
    cache_dir = args.cache_dir or default_cache
    gguf_sources = default_gguf_vocab_sources()
    results = run_tokenizer_shootout(
        ajimee_path=args.ajimee_path,
        kotoha_path=args.kotoha_path,
        cache_dir=cache_dir,
        gguf_vocab_sources=gguf_sources,
    )
    json_out = args.json_out or (cache_dir / "shootout_tokenizer.json")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(render_tokenizer_table(results))
    print(f"\n(raw JSON metrics: {json_out.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
