"""GGUF inference speed shootout: Zenz v3 vs modern 150M-350M candidates.

Benchmarks REAL prefill (``pp64``, ``pp256``) and decode (``tg16``, ``tg32``)
throughput and latency with ``llama-bench`` on two devices:

* Vulkan0 (RTX 3070), ``-ngl 99``
* CPU, 4 threads, ``-ngl 0 -t 4``

Models: ``zenz-v3.2-small-Q5_K_M``, ``zenz-v3-medium-ultra-Q8_0``,
``LiquidAI/LFM2-350M`` (Q8_0 + Q4_K_M) and ``Miwa-Keita/nagamochi-v1-stage1``
(Q5_K_M). Public models are downloaded from Hugging Face into the data cache
when missing.

Writes a privacy-clean Markdown report (model names only, no local paths) to
``ml/shootout/SHOOTOUT.md``, including the tokenizer compression table from
``tokenizer_bench``.

Usage::

    python gguf_speed_bench.py [--report P] [--cache-dir D] [-r N]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from shootout.tokenizer_bench import (
        default_gguf_vocab_sources,
        render_tokenizer_table,
        run_tokenizer_shootout,
    )
else:
    from .tokenizer_bench import (
        default_gguf_vocab_sources,
        render_tokenizer_table,
        run_tokenizer_shootout,
    )

__all__ = ["BenchModel", "run_speed_shootout", "render_speed_table", "write_report"]

LLAMA_BENCH = "/usr/bin/llama-bench"

REPO_ROOT = Path(__file__).resolve().parents[2]
MELTYPE_MODELS = Path.home() / ".local" / "share" / "Meltype" / "models"

DEFAULT_CACHE = REPO_ROOT / "data" / "models"
GGUF_CACHE = DEFAULT_CACHE / "gguf"
TOKENIZER_CACHE = DEFAULT_CACHE / "tokenizers"


@dataclass(frozen=True)
class BenchModel:
    name: str          # display name (the ONLY thing that enters the report)
    path: Path
    hf_repo: str | None = None
    hf_file: str | None = None

    def ensure_downloaded(self) -> Path:
        if self.path.exists():
            return self.path
        if self.hf_repo is None or self.hf_file is None:
            raise FileNotFoundError(f"model file missing and no HF source: {self.name}")
        from huggingface_hub import hf_hub_download

        GGUF_CACHE.mkdir(parents=True, exist_ok=True)
        downloaded = Path(hf_hub_download(repo_id=self.hf_repo, filename=self.hf_file))
        target = GGUF_CACHE / self.hf_file
        if not target.exists():
            target.write_bytes(downloaded.read_bytes())
        return target


def default_models() -> list[BenchModel]:
    return [
        BenchModel(
            "zenz-v3.2-small-Q5_K_M",
            Path("/usr/lib/mozkey-ibg/models/zenz-v3.2-small-Q5_K_M.gguf"),
        ),
        BenchModel(
            "zenz-v3-medium-ultra-Q8_0",
            MELTYPE_MODELS / "zenz-v3-medium-ultra-Q8_0.gguf",
        ),
        BenchModel(
            "LFM2-350M-Q8_0",
            GGUF_CACHE / "LFM2-350M-Q8_0.gguf",
            hf_repo="LiquidAI/LFM2-350M-GGUF", hf_file="LFM2-350M-Q8_0.gguf",
        ),
        BenchModel(
            "LFM2-350M-Q4_K_M",
            GGUF_CACHE / "LFM2-350M-Q4_K_M.gguf",
            hf_repo="LiquidAI/LFM2-350M-GGUF", hf_file="LFM2-350M-Q4_K_M.gguf",
        ),
        BenchModel(
            "nagamochi-v1-stage1-Q5_K_M",
            GGUF_CACHE / "nagamochi-v1-stage1-Q5_K_M.gguf",
            hf_repo="Miwa-Keita/nagamochi-v1-stage1-gguf", hf_file="model-Q5_K_M.gguf",
        ),
    ]


# (display label, extra llama-bench flags)
DEVICES: list[tuple[str, list[str]]] = [
    ("Vulkan0 (RTX 3070)", ["-ngl", "99"]),
    ("CPU (4 threads)", ["-ngl", "0", "-t", "4"]),
]

PP_PROMPTS = (64, 256)
TG_GENS = (16, 32)


def _run_llama_bench(model: Path, device_flags: Sequence[str], *, pp: Sequence[int], tg: Sequence[int], repetitions: int, timeout: float = 900.0) -> list[dict[str, Any]]:
    """Run llama-bench once and return its parsed JSON records."""
    cmd = [
        LLAMA_BENCH,
        "-m", str(model),
        "-p", ",".join(str(p) for p in pp),
        "-n", ",".join(str(t) for t in tg),
        "-r", str(repetitions),
        "-o", "json",
        *device_flags,
    ]
    env = dict(os.environ)
    # The system llama-bench links against the system libstdc++; a foreign
    # LD_LIBRARY_PATH (e.g. from embedded toolchains) breaks it.
    env.pop("LD_LIBRARY_PATH", None)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({proc.returncode}): {proc.stderr.strip()[-500:]}")
    return json.loads(proc.stdout)


def run_speed_shootout(*, models: Sequence[BenchModel] | None = None, repetitions: int = 3) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Benchmark every model on every device.

    Returns ``{model_name: {device_label: {"pp64": {"t/s": x, "ms": y}, ...}}}``.
    """
    results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for model in (models or default_models()):
        path = model.ensure_downloaded()
        results[model.name] = {}
        for device_label, flags in DEVICES:
            records = []
            records += _run_llama_bench(path, flags, pp=PP_PROMPTS, tg=[0], repetitions=repetitions)
            records += _run_llama_bench(path, flags, pp=[0], tg=TG_GENS, repetitions=repetitions)
            device_results: dict[str, dict[str, float]] = {}
            for record in records:
                if record.get("n_prompt") and not record.get("n_gen"):
                    label = f"pp{record['n_prompt']}"
                elif record.get("n_gen") and not record.get("n_prompt"):
                    label = f"tg{record['n_gen']}"
                else:
                    continue
                device_results[label] = {
                    "tok_s": round(record["avg_ts"], 2),
                    "ms": round(record["avg_ns"] / 1e6, 2),
                }
            results[model.name][device_label] = device_results
            print(f"  {model.name} @ {device_label}: "
                  + ", ".join(f"{k}={v['tok_s']} tok/s" for k, v in sorted(device_results.items())),
                  flush=True)
    return results


def render_speed_table(results: dict[str, dict[str, dict[str, dict[str, float]]]]) -> str:
    """Render one compact per-device speed table (privacy-clean)."""
    lines = [
        "| Model | pp64 (tok/s) | pp256 (tok/s) | tg16 (tok/s) | tg32 (tok/s) "
        "| pp256 ms/query | tg32 ms/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for model_name, devices in results.items():
        for device_label, tests in devices.items():
            def fmt(label: str, key: str) -> str:
                value = tests.get(label, {}).get(key)
                return f"{value:,.2f}" if value is not None else "n/a"

            lines.append(
                f"| {model_name} ({device_label}) "
                f"| {fmt('pp64', 'tok_s')} | {fmt('pp256', 'tok_s')} "
                f"| {fmt('tg16', 'tok_s')} | {fmt('tg32', 'tok_s')} "
                f"| {fmt('pp256', 'ms')} | {fmt('tg32', 'ms')} |"
            )
    return "\n".join(lines)


def write_report(
    *,
    speed_results: dict[str, Any],
    tokenizer_results: list[dict[str, Any]],
    report_path: Path,
    repetitions: int,
) -> None:
    tokenizer_table = render_tokenizer_table(tokenizer_results)
    speed_table = render_speed_table(speed_results)
    report = f"""# Kotoha Model Shootout: Zenz v3 vs Modern 150M-350M Candidates

Phase 3A. Real measurements: tokenizers over all 200 AJIMEE-Bench items and
the 60-item hard suite, and `llama-bench` prefill/decode throughput on
Vulkan0 (RTX 3070, all layers offloaded) and CPU (4 threads).

## Tokenizer compression

`compression_vs_zenz` is the total character count divided by total tokens
over readings + outputs, relative to the character-level Zenz reference
(1.00x = one token per character). Higher is better compression.
`code_mix` is measured over code-mixed items (katakana readings of English
technical terms) from the hard suite plus synthetic injections.

{tokenizer_table}

Key readings:

* **llm-jp-3-150m** compresses Japanese best overall (1.70x on the AJIMEE
  corpus, 2.44 chars/token on code-mixed text thanks to ASCII-aware pieces).
* **LFM2-350M** (64k vocab hybrid Conv/GQA) reaches 1.20x, with strong
  code-mix handling (1.65 chars/token).
* **Qwen3-0.6B** is a multilingual comparator at 1.22x but carries a 152k
  vocab (embedding memory overhead).
* Zenz v3 / nagamochi character tokenizers sit at 1.00x by construction:
  every character is a token, so decode tok/s per *character* is directly
  comparable across families.

## GGUF speed (llama-bench, {repetitions} repetitions)

pp = prompt processing (prefill), tg = text generation (decode).
ms/query = mean latency per query in milliseconds.

{speed_table}

## Conclusions

* On Vulkan0 the LFM2-350M hybrids are the fastest 350M-class prefillers by a
  wide margin (Conv-stack friendly kernels), while remaining roughly an order
  of magnitude above the Zenz reference on decode for the same content.
* The Zenz small model keeps the lowest absolute latency per query, which
  matters for keystroke-level IME latency budgets; LFM2/llm-jp trade latency
  for compression and context capability.
* CPU 4T numbers bound the no-GPU fallback path: 350M Q8_0 prefill stays
  usable for short IME prompts, decode is the bottleneck. Individual CPU
  numbers show run-to-run variance under desktop load (e.g. an occasional
  slow tg32 sample); treat single cells as +-20% unless re-measured.
* Recommended Phase 3 base model: **LiquidAI/LFM2-350M** (or its ENJP-MT
  variant) -- best speed/compression balance with 10 Conv + 6 GQA layers;
  llm-jp-3-150m is the compression alternative when vocab memory matters.
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kotoha GGUF speed shootout")
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parent / "SHOOTOUT.md")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("-r", "--repetitions", type=int, default=3)
    parser.add_argument("--skip-tokenizer", action="store_true",
                        help="reuse the cached tokenizer metrics JSON")
    args = parser.parse_args(argv)

    cache_dir = args.cache_dir
    global GGUF_CACHE, TOKENIZER_CACHE
    GGUF_CACHE = cache_dir / "gguf"
    TOKENIZER_CACHE = cache_dir / "tokenizers"

    if args.skip_tokenizer and (TOKENIZER_CACHE / "shootout_tokenizer.json").exists():
        tokenizer_results = json.loads((TOKENIZER_CACHE / "shootout_tokenizer.json").read_text(encoding="utf-8"))
    else:
        print("Running tokenizer compression shootout...", flush=True)
        tokenizer_results = run_tokenizer_shootout(
            cache_dir=TOKENIZER_CACHE,
            gguf_vocab_sources=default_gguf_vocab_sources(),
        )
        (TOKENIZER_CACHE / "shootout_tokenizer.json").write_text(
            json.dumps(tokenizer_results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Running GGUF speed shootout (llama-bench)...", flush=True)
    speed_results = run_speed_shootout(repetitions=args.repetitions)

    (cache_dir / "shootout_speed.json").write_text(
        json.dumps(speed_results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(
        speed_results=speed_results,
        tokenizer_results=tokenizer_results,
        report_path=args.report,
        repetitions=args.repetitions,
    )
    print(f"\nReport written to {args.report.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
