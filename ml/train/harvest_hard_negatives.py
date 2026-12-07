"""Local Mozc lattice hard-negative harvester (fast, streaming, no bulk DL).

Streams N rows straight from ``Miwa-Keita/zenz-v2.5-dataset`` over HTTP
(``httpx`` streaming reads -- ZERO full 32 GB download), filters out all
AJIMEE-Bench + ``kotoha_hard.json`` benchmark items, feeds the readings
through ONE persistent ``kotoha-cli convert --dict <KDICT> --jsonl --nbest 4``
subprocess, and keeps the rows where Mozc's top-1 differs from the gold
output -- a REAL Mozc misconception becomes ``rejected`` while the gold
surface becomes ``chosen``.

Output: gzipped JSONL of ``{"reading", "chosen", "rejected", "left_ctx",
"source"}`` records ready for Stage 3 SimPO training
(default ``data/stage3_hard_negatives.jsonl.gz``).

Usage::

    python ml/train/harvest_hard_negatives.py --n-rows 30000 \
        --dict data/mozc.kdict \
        --cli target/release/kotoha-cli
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import httpx

try:
    from train.modal_train_kotoha import (
        build_contamination_set,
        is_contaminated,
        normalize_text,
    )
except ImportError:  # running as a script from ml/train/
    from modal_train_kotoha import (  # type: ignore[no-redef]
        build_contamination_set,
        is_contaminated,
        normalize_text,
    )

__all__ = [
    "DATASET_REPO",
    "DATASET_FILES",
    "DATASET_URL",
    "DEFAULT_KDICT",
    "DEFAULT_CLI",
    "DEFAULT_OUT",
    "KotohaJsonlConverter",
    "parse_jsonl_response",
    "keep_misconversion",
    "build_harvest_record",
    "write_harvest_jsonl",
    "stream_dataset_rows",
    "run_harvest",
    "main",
]

DATASET_REPO = "Miwa-Keita/zenz-v2.5-dataset"
DATASET_FILES = ("train_wikipedia.jsonl", "train_llm-jp-corpus-v3.jsonl")
DATASET_URL = "https://huggingface.co/datasets/" + DATASET_REPO + "/resolve/main/"

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_KDICT = str(REPO_ROOT / "data" / "mozc.kdict")
DEFAULT_CLI = str(REPO_ROOT / "target" / "release" / "kotoha-cli")
DEFAULT_OUT = str(REPO_ROOT / "data" / "stage3_hard_negatives.jsonl.gz")


# --------------------------------------------------------------------------
# Streaming dataset access (httpx range/streaming, ZERO bulk download)
# --------------------------------------------------------------------------


def _hf_headers(token: str | None) -> dict[str, str]:
    headers = {"User-Agent": "kotoha-hard-negative-harvester/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def stream_file_rows(
    file_name: str,
    *,
    token: str | None = None,
    connect_timeout: float = 30.0,
    read_timeout: float = 60.0,
) -> Iterator[dict[str, Any]]:
    """Stream JSONL rows from one dataset file via HTTP streaming."""
    url = DATASET_URL + file_name
    with httpx.Client(
        timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
        follow_redirects=True,
    ) as client:
        with client.stream("GET", url, headers=_hf_headers(token)) as response:
            response.raise_for_status()
            pending = b""
            for chunk in response.iter_bytes():
                pending += chunk
                *complete, pending = pending.split(b"\n")
                for raw in complete:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
            tail = pending.strip()
            if tail:
                try:
                    yield json.loads(tail)
                except json.JSONDecodeError:
                    pass


def stream_dataset_rows(
    n_rows: int,
    *,
    wiki_mix: float = 0.25,
    token: str | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield up to ``n_rows`` ``(source_file, row)`` pairs across the splits."""
    if n_rows <= 0:
        return
    quota_wiki = round(n_rows * wiki_mix)
    quotas = [
        ("train_wikipedia.jsonl", quota_wiki),
        ("train_llm-jp-corpus-v3.jsonl", n_rows - quota_wiki),
    ]
    for file_name, quota in quotas:
        if quota <= 0:
            continue
        got = 0
        for row in stream_file_rows(file_name, token=token):
            yield (file_name, row)
            got += 1
            if got >= quota:
                break


# --------------------------------------------------------------------------
# Persistent kotoha-cli --jsonl subprocess
# --------------------------------------------------------------------------


def parse_jsonl_response(line: str) -> dict[str, Any]:
    """Parse one ``{"output": ..., "error": ...}`` kotoha-cli --jsonl reply."""
    line = line.strip()
    if not line:
        raise ValueError("empty kotoha-cli response line")
    response = json.loads(line)
    if not isinstance(response, dict):
        raise ValueError(f"kotoha-cli response is not an object: {line!r}")
    return response


def keep_misconversion(gold: str, mozc_top: str) -> bool:
    """Keep the row when Mozc's top-1 differs from the gold surface."""
    return bool(mozc_top) and normalize_text(mozc_top) != normalize_text(gold)


def build_harvest_record(
    reading: str,
    gold: str,
    mozc_top: str,
    *,
    left_ctx: str = "",
    source: str = "",
) -> dict[str, Any]:
    """One SimPO-ready hard-negative record (gold as chosen, Mozc as rejected)."""
    return {
        "reading": reading,
        "chosen": gold,
        "rejected": mozc_top,
        "left_ctx": left_ctx,
        "source": source,
    }


class KotohaJsonlConverter:
    """ONE persistent ``kotoha-cli convert --jsonl`` subprocess.

    Feed readings line-by-line (newline-delimited JSON requests), read one
    JSON response line per request. Much faster than one-shot invocations
    because the compiled dictionary and lattice stay warm in memory.
    """

    def __init__(
        self,
        dict_path: str | Path,
        cli_path: str | Path = DEFAULT_CLI,
        *,
        nbest: int = 4,
        request_timeout: float = 30.0,
    ) -> None:
        self.dict_path = str(dict_path)
        self.cli_path = str(cli_path)
        self.nbest = nbest
        self.request_timeout = request_timeout
        # A stray LD_LIBRARY_PATH (e.g. from embedding harnesses) breaks the
        # dynamically linked libllama; the binary is self-contained without it.
        env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        self._proc = subprocess.Popen(
            [self.cli_path, "convert", "--dict", self.dict_path,
             "--jsonl", "--nbest", str(self.nbest)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", env=env,
        )

    def convert(self, reading: str) -> str:
        """Top-1 Mozc conversion of ``reading`` ("" on conversion error)."""
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("converter subprocess is not running")
        request = json.dumps({"input": reading}, ensure_ascii=False)
        self._proc.stdin.write(request + "\n")
        self._proc.stdin.flush()
        # One response line per request; read with a watchdog so a wedged
        # subprocess cannot hang the harvest forever.
        deadline = time.time() + self.request_timeout
        while True:
            if time.time() > deadline:
                raise TimeoutError(
                    f"kotoha-cli did not answer within {self.request_timeout}s"
                )
            line = self._proc.stdout.readline()
            if line == "":
                raise RuntimeError("kotoha-cli exited unexpectedly")
            break
        response = parse_jsonl_response(line)
        if response.get("error"):
            return ""
        return str(response.get("output") or "")

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        if self._proc.poll() is None:
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self._proc.kill()
                self._proc.wait(timeout=10)

    def __enter__(self) -> "KotohaJsonlConverter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def write_harvest_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> int:
    """Write records as gzipped JSONL. Returns the record count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


# --------------------------------------------------------------------------
# Harvest loop
# --------------------------------------------------------------------------


def run_harvest(
    *,
    n_rows: int = 30_000,
    dict_path: str | Path = DEFAULT_KDICT,
    cli_path: str | Path = DEFAULT_CLI,
    out_path: str | Path = DEFAULT_OUT,
    ajimee_path: str | Path | None = None,
    hard_path: str | Path | None = None,
    wiki_mix: float = 0.25,
    token: str | None = None,
    limit: int | None = None,
    progress_every: int = 2000,
) -> dict[str, Any]:
    """Stream rows, convert with Mozc, keep real misconversions, write gz JSONL."""
    banned = build_contamination_set(ajimee_path, hard_path)
    quota_wiki = round(n_rows * wiki_mix)
    quotas = [
        ("train_wikipedia.jsonl", quota_wiki),
        ("train_llm-jp-corpus-v3.jsonl", n_rows - quota_wiki),
    ]
    harvested: list[dict[str, Any]] = []
    streamed = 0
    contaminated = 0
    started = time.time()
    with KotohaJsonlConverter(dict_path, cli_path) as converter:
        for source, row in stream_dataset_rows(n_rows, wiki_mix=wiki_mix, token=token):
            streamed += 1
            reading = str(row.get("input") or "").strip()
            gold = str(row.get("output") or "").strip()
            left_ctx = str(row.get("left_context") or "").strip()
            if not reading or not gold:
                continue
            if is_contaminated(reading, gold, banned):
                contaminated += 1
                continue
            mozc_top = converter.convert(reading)
            if not keep_misconversion(gold, mozc_top):
                continue
            harvested.append(build_harvest_record(
                reading, gold, mozc_top, left_ctx=left_ctx, source=source,
            ))
            if limit is not None and len(harvested) >= limit:
                break
            if progress_every and streamed % progress_every == 0:
                rate = streamed / max(1e-9, time.time() - started)
                _hlog(streamed, len(harvested), rate)
    written = write_harvest_jsonl(harvested, out_path)
    return {
        "streamed": streamed,
        "contaminated_skipped": contaminated,
        "harvested": len(harvested),
        "written": written,
        "out_path": str(out_path),
        "seconds": round(time.time() - started, 1),
    }


def _hlog(streamed: int, harvested: int, rate: float) -> None:
    print(
        f"[harvest] streamed={streamed} harvested={harvested} "
        f"rate={rate:.0f} rows/s",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harvest REAL Mozc misconversions as SimPO hard negatives",
    )
    parser.add_argument("--n-rows", type=int, default=30_000)
    parser.add_argument("--dict", default=DEFAULT_KDICT)
    parser.add_argument("--cli", default=DEFAULT_CLI)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--ajimee-path", default=None)
    parser.add_argument("--hard-path", default=None)
    parser.add_argument("--wiki-mix", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after this many harvested pairs")
    parser.add_argument("--hf-token", default=None,
                        help="defaults to $HF_TOKEN")
    args = parser.parse_args(argv)

    summary = run_harvest(
        n_rows=args.n_rows,
        dict_path=args.dict,
        cli_path=args.cli,
        out_path=args.out,
        ajimee_path=args.ajimee_path,
        hard_path=args.hard_path,
        wiki_mix=args.wiki_mix,
        token=args.hf_token or os.environ.get("HF_TOKEN"),
        limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
