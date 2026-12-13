"""Zero-persistent-storage Modal trainer for the from-scratch Kotoha stack.

The launcher builds a cached image containing Rust, ``kotoha-cli``, PyTorch,
and the small Python training modules. Inputs and results move as in-memory
bytes or generator chunks; artifacts never touch Modal persistent storage.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from typing import Any, Iterable, Iterator, Mapping, Sequence

ML_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ML_ROOT.parent
REMOTE_ROOT = "/tmp/kotoha_scratch"
REMOTE_REPO = "/opt/kotoha"
REMOTE_TRAIN_DIR = f"{REMOTE_REPO}/ml/train"
REMOTE_CLI = f"{REMOTE_REPO}/target/release/kotoha-cli"
REMOTE_DICT = "/opt/kotoha/unified.kdict"
DAG_CHUNK_SIZE = 2000
DEFAULT_DAG_EXTRA_ARGS = ("--max-nodes", "180", "--max-slack", "12000")
EVAL_DEV_SHARD = "eval/dev.jsonl.zst"
CHUNK_SIZE = 16 * 1024 * 1024
HTTP_RANGE_SIZE = 8 * 1024 * 1024
SUPPORTED_GPUS = ("A100-80GB", "A100-40GB", "L40S")
DEFAULT_GPU = "A100-80GB"
DATASET_REPO = "sizumita/mitsume-v1-dataset"
DATASET_BASE_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main"
SHARD_PATTERNS = (
    "train/train_{index:03d}.jsonl.zst",
    "train/train_{index:05d}.jsonl.zst",
    "train/train_{index:03d}.zst",
    "train/train_{index:05d}.zst",
)
PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "shards": 1,
        "max_rows": 256,
        "lite_steps": 8,
        "charlm_steps": 8,
        "fusion_steps": 4,
        "batch_size": 2,
        "workers": 1,
    },
    "full": {
        "shards": 16,
        "max_rows": 500000,
        "lite_batch": 48,
        "charlm_batch": 96,
        "fusion_batch": 8,
        "lite_steps": 16000,
        "charlm_steps": 20000,
        "fusion_steps": 2000,
        "workers": 8,
    },
}


def normalize_gpu(name: str) -> str:
    normalized = name.strip().upper().replace("_", "-")
    aliases = {
        "A100": "A100-80GB",
        "A100-80G": "A100-80GB",
        "A100-40G": "A100-40GB",
        "L40": "L40S",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in SUPPORTED_GPUS:
        raise ValueError(f"unsupported gpu {name!r}; choose one of {', '.join(SUPPORTED_GPUS)}")
    return normalized


def normalize_stage(stage: str) -> str:
    normalized = stage.strip().lower()
    if normalized not in ("all", "lite", "charlm", "fusion"):
        raise ValueError("stage must be one of all, lite, charlm, fusion")
    return normalized


def preset_config(name: str) -> dict[str, Any]:
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose one of {', '.join(PRESETS)}")
    return {"name": name, **PRESETS[name]}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_file_chunks(path: str | Path, tag: str, chunk_size: int = CHUNK_SIZE) -> Iterator[tuple[str, bytes]]:
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            yield tag, chunk


def build_artifact_meta(files: Mapping[str, Mapping[str, Any]], metrics: Mapping[str, Any]) -> bytes:
    return json.dumps({"files": files, "metrics": metrics}, ensure_ascii=False).encode("utf-8")


def collect_artifacts(out_dir: str | Path, metrics_name: str = "metrics.json") -> Iterator[tuple[str, bytes]]:
    """Yield a manifest followed by chunk frames for every artifact present."""
    out_dir = Path(out_dir)
    metrics_path = out_dir / metrics_name
    if not metrics_path.is_file():
        raise FileNotFoundError(f"training wrote no metrics file at {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    files: dict[str, dict[str, Any]] = {}
    paths: dict[str, Path] = {}
    for path in sorted(out_dir.iterdir()):
        if path.suffix != ".gguf" or not path.is_file():
            continue
        key = path.stem.replace("-", "_")
        files[key] = {
            "filename": path.name,
            "sha256": file_sha256(path),
            "size": path.stat().st_size,
        }
        paths[key] = path
    files["metrics"] = {
        "filename": metrics_path.name,
        "sha256": file_sha256(metrics_path),
        "size": metrics_path.stat().st_size,
    }
    paths["metrics"] = metrics_path
    yield "sha256", build_artifact_meta(files, metrics)
    for key, path in paths.items():
        yield from iter_file_chunks(path, key)


def consume_artifact_stream(
    chunks: Iterable[tuple[str, bytes]],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Reassemble artifact chunks and verify every SHA-256 before writing."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] | None = None
    buffers: dict[str, bytearray] = {}
    for index, frame in enumerate(chunks):
        if not isinstance(frame, tuple) or len(frame) != 2:
            raise ValueError(f"stream frame {index}: expected a (tag, bytes) pair")
        tag, payload = frame
        if tag == "sha256":
            if manifest is not None:
                raise ValueError("duplicate sha256 manifest frame")
            manifest = json.loads(payload.decode("utf-8"))
            continue
        if manifest is None:
            raise ValueError(f"artifact frame {tag!r} arrived before the manifest")
        buffers.setdefault(tag, bytearray()).extend(payload)
    if manifest is None:
        raise ValueError("artifact stream ended without a sha256 manifest")

    written: dict[str, str] = {}
    metrics_payload: dict[str, Any] = manifest.get("metrics", {})
    for key, expected in manifest["files"].items():
        data = bytes(buffers.get(key, b""))
        if len(data) != expected["size"]:
            raise ValueError(f"{key}: size mismatch, got {len(data)}, expected {expected['size']}")
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected["sha256"]:
            raise ValueError(f"{key}: sha256 mismatch")
        filename = Path(expected["filename"]).name
        path = out_dir / filename
        path.write_bytes(data)
        written[key] = str(path)
        if key == "metrics":
            metrics_payload = json.loads(data.decode("utf-8"))
    if "metrics" not in written:
        raise ValueError("artifact stream did not contain the verified metrics.json payload")
    return {"files": written, "metrics_path": written["metrics"], "metrics": metrics_payload}


# ---------------------------------------------------------------------------
# Dataset acquisition and leak filtering (remote implementation)
# ---------------------------------------------------------------------------


def shard_candidates(index: int) -> list[str]:
    return [pattern.format(index=index) for pattern in SHARD_PATTERNS]


def resolve_shard_paths(shard_count: int, base_url: str = DATASET_BASE_URL) -> list[str]:
    """Resolve the dataset's shard naming scheme with lightweight HEAD probes."""
    import httpx

    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    resolved: list[str] = []
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        first_match: str | None = None
        for candidate in shard_candidates(0):
            response = client.head(f"{base_url}/{candidate}")
            if response.status_code == 200:
                first_match = next(
                    pattern for pattern in SHARD_PATTERNS if pattern.format(index=0) == candidate
                )
                break
        if first_match is None:
            raise FileNotFoundError(
                "could not resolve dataset shards; tried " + ", ".join(shard_candidates(0))
            )
        for index in range(shard_count):
            name = first_match.format(index=index)
            response = client.head(f"{base_url}/{name}")
            if response.status_code != 200:
                raise FileNotFoundError(f"dataset shard missing: {name}")
            resolved.append(name)
    return resolved


def iter_http_range_bytes(url: str, chunk_size: int = HTTP_RANGE_SIZE) -> Iterator[bytes]:
    """Stream one object through explicit byte ranges without transport compression."""
    import httpx

    headers = {"Accept-Encoding": "identity"}
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        head = client.head(url, headers=headers)
        size = None
        if head.status_code == 200 and head.headers.get("content-length", "").isdigit():
            size = int(head.headers["content-length"])
        if size is None:
            with client.stream("GET", url, headers={**headers, "Range": "bytes=0-"}) as response:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    yield chunk
            return
        start = 0
        while start < size:
            end = min(size, start + chunk_size) - 1
            range_headers = {**headers, "Range": f"bytes={start}-{end}"}
            with client.stream("GET", url, headers=range_headers) as response:
                if response.status_code != 206:
                    raise RuntimeError(
                        f"server did not honor byte range bytes={start}-{end}: HTTP {response.status_code}"
                    )
                for chunk in response.iter_bytes():
                    yield chunk
            start = end + 1


class _ChunkReader(io.RawIOBase):
    def __init__(self, chunks: Iterable[bytes]):
        self._iterator = iter(chunks)
        self._buffer = bytearray()
        self._done = False

    def readable(self) -> bool:
        return True

    def readinto(self, target: bytearray | memoryview) -> int:
        view = memoryview(target).cast("B")
        while len(self._buffer) < len(view) and not self._done:
            try:
                self._buffer.extend(next(self._iterator))
            except StopIteration:
                self._done = True
        size = min(len(view), len(self._buffer))
        if size:
            view[:size] = self._buffer[:size]
            del self._buffer[:size]
        return size


def iter_zstd_jsonl(chunks: Iterable[bytes]) -> Iterator[dict[str, Any]]:
    import zstandard

    decompressor = zstandard.ZstdDecompressor()
    reader = decompressor.stream_reader(_ChunkReader(chunks))
    text = io.TextIOWrapper(reader, encoding="utf-8", errors="strict")
    for line_number, line in enumerate(text, 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"JSONL line {line_number}: expected an object")
        yield row


def normalize_filter_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in normalized if char.isalnum())


class HarvestLeakFilter:
    """Exact and contained-string leak filter for benchmark contamination."""

    def __init__(self, strings: Iterable[str]):
        self.keys = {
            normalized
            for text in strings
            if (normalized := normalize_filter_text(str(text)))
        }

    def rejects(self, *texts: str) -> bool:
        probes = {normalize_filter_text(text) for text in texts if text}
        probes.discard("")
        for probe in probes:
            if probe in self.keys:
                return True
            if any(len(key) >= 4 and (key in probe or probe in key) for key in self.keys):
                return True
        return False

    def is_contaminated(self, *texts: str) -> bool:
        return self.rejects(*texts)


LeakFilter = HarvestLeakFilter


def load_banned_payload(payload: bytes) -> set[str]:
    if not payload:
        return set()
    value = json.loads(payload.decode("utf-8"))
    strings: set[str] = set()

    def visit(item: Any) -> None:
        if isinstance(item, str):
            normalized = normalize_filter_text(item)
            if normalized:
                strings.add(normalized)
        elif isinstance(item, Mapping):
            for child in item.values():
                visit(child)
        elif isinstance(item, Sequence) and not isinstance(item, (bytes, bytearray)):
            for child in item:
                visit(child)

    visit(value)
    if not strings:
        raise ValueError("banned string set is empty after JSON extraction")
    return strings


def row_texts(row: Mapping[str, Any]) -> tuple[str, str, str]:
    def text(key: str, *aliases: str) -> str:
        for name in (key, *aliases):
            value = row.get(name)
            if value is not None:
                return str(value)
        return ""

    reading = text("input", "reading", "kana")
    output = text("output", "surface", "target")
    context = text("left_context", "context")
    return reading, output, context


def harvest_rows_from_shard(
    shard_name: str,
    leak_filter: HarvestLeakFilter,
    max_rows: int,
    base_url: str = DATASET_BASE_URL,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    url = f"{base_url}/{shard_name}"
    for row in iter_zstd_jsonl(iter_http_range_bytes(url)):
        reading, output, context = row_texts(row)
        if not reading or not output:
            continue
        if leak_filter.rejects(reading, output, context, context + output, context + reading):
            continue
        rows.append({
            "input": reading,
            "output": output,
            "left_context": context,
            "app_domain": str(row.get("app_domain") or "generic"),
        })
        if len(rows) >= max_rows:
            break
    return rows


def harvest_source_rows(
    shard_names: Sequence[str],
    banned_payload: bytes,
    max_rows: int,
    workers: int,
) -> list[dict[str, Any]]:
    """Harvest shards in parallel, applying the benchmark leak filter in each worker."""
    leak_filter = HarvestLeakFilter(load_banned_payload(banned_payload))
    per_shard = max(1, math.ceil(max_rows / max(len(shard_names), 1)))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        shards = list(pool.map(
            lambda name: harvest_rows_from_shard(name, leak_filter, per_shard),
            shard_names,
        ))
    rows = [row for shard in shards for row in shard]
    return rows[:max_rows]


def _dag_request_row(row: Mapping[str, Any], *, include_targets: bool = True) -> dict[str, Any]:
    """Convert one harvested row to the CLI request schema.

    Training rows use ``targets`` so the CLI emits gold paths. Evaluation rows
    deliberately contain only the public inference fields; gold references stay
    in the Python-side source row and are merged back after DAG extraction.
    """
    context = str(row.get("left_context") or row.get("context") or "")
    if not include_targets:
        return {
            "input": str(row.get("input") or row.get("reading") or ""),
            "context": context,
            "app_domain": str(row.get("app_domain") or "generic"),
        }

    request = dict(row)
    if context and "context" not in request and "context_text" not in request:
        request["context"] = context
    output = str(row.get("output") or row.get("surface") or row.get("target") or "")
    request.pop("target", None)
    request.pop("expected", None)
    request.pop("expected_output", None)
    if output and "targets" not in request:
        request["targets"] = [output]
    return request


def _run_kotoha_dag_chunk(
    rows: Sequence[Mapping[str, Any]],
    *,
    binary: str,
    dict_path: str,
    extra_args: Sequence[str],
    include_targets: bool,
) -> list[tuple[Mapping[str, Any], dict[str, Any]]]:
    request_lines = "".join(
        json.dumps(_dag_request_row(row, include_targets=include_targets), ensure_ascii=False) + "\n"
        for row in rows
    )
    command = [binary, "dag", "--jsonl", "--dict", dict_path, *extra_args]

    def invoke(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(argv),
            input=request_lines,
            text=True,
            encoding="utf-8",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    process = invoke(command)
    stderr_lower = process.stderr.lower()
    if process.returncode != 0 and extra_args and (
        "unexpected argument" in stderr_lower or "unrecognized" in stderr_lower
    ):
        command = [binary, "dag", "--jsonl", "--dict", dict_path]
        process = invoke(command)
    if process.returncode != 0:
        raise RuntimeError(f"kotoha-cli dag exited {process.returncode}: {process.stderr[-2000:]}")
    emitted = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    if len(emitted) != len(rows):
        raise RuntimeError(f"kotoha-cli dag emitted {len(emitted)} rows for {len(rows)} inputs")
    merged: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for source, dag_row in zip(rows, emitted, strict=True):
        if not isinstance(dag_row, dict):
            raise RuntimeError("kotoha-cli dag emitted a non-object JSONL row")
        merged.append((source, dag_row))
    return merged


def run_kotoha_dag(
    rows: Iterable[Mapping[str, Any]],
    out_path: str | Path,
    *,
    binary: str = REMOTE_CLI,
    dict_path: str = REMOTE_DICT,
    workers: int = 1,
    chunk_size: int = DAG_CHUNK_SIZE,
    extra_args: Sequence[str] = DEFAULT_DAG_EXTRA_ARGS,
    drop_invalid: bool = True,
    include_targets: bool = True,
) -> Path:
    """Run the lattice-DAG emitter and stream normalized JSONL rows to disk.

    Input rows are consumed lazily in chunks of at most ``chunk_size``. At most
    ``workers`` chunk subprocesses and parsed chunk results are in flight, so a
    full corpus is never materialized as parsed DAG dictionaries. Training mode
    drops rows that have no gold path, overlong readings, or degenerate
    lattices; evaluation mode can keep them so they are scored as ordinary
    incorrect predictions.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    def write_merged(handle: Any, merged_rows: Iterable[tuple[Mapping[str, Any], dict[str, Any]]]) -> int:
        kept = 0
        for source, dag_row in merged_rows:
            nodes = _node_items(dag_row)
            reading = str(dag_row.get("reading") or source.get("input") or source.get("reading") or "")
            gold_ids = dag_row.get("gold_node_ids")
            if drop_invalid and (not gold_ids or len(reading) > 128 or len(nodes) < 2):
                continue
            combined = dict(dag_row)
            for key in ("input", "output", "left_context", "app_domain"):
                if key in source:
                    combined[key] = source.get(key, "")
                else:
                    combined.setdefault(key, "")
            handle.write(json.dumps(combined, ensure_ascii=False) + "\n")
            kept += 1
        return kept

    def invoke_chunk(chunk: Sequence[Mapping[str, Any]]) -> list[tuple[Mapping[str, Any], dict[str, Any]]]:
        return _run_kotoha_dag_chunk(
            chunk,
            binary=binary,
            dict_path=dict_path,
            extra_args=tuple(extra_args),
            include_targets=include_targets,
        )

    row_iterator = iter(rows)
    chunk_iterator = iter(lambda: tuple(islice(row_iterator, chunk_size)), ())
    worker_count = max(1, int(workers))
    with out_path.open("w", encoding="utf-8") as handle:
        if worker_count > 1:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                pending: deque[Any] = deque()

                def submit_next() -> bool:
                    try:
                        chunk = next(chunk_iterator)
                    except StopIteration:
                        return False
                    pending.append(pool.submit(invoke_chunk, chunk))
                    return True

                for _ in range(worker_count):
                    if not submit_next():
                        break
                while pending:
                    future = pending.popleft()
                    write_merged(handle, future.result())
                    submit_next()
        else:
            for chunk in chunk_iterator:
                write_merged(handle, invoke_chunk(chunk))
    return out_path


# ---------------------------------------------------------------------------
# Remote training implementation
# ---------------------------------------------------------------------------


def _read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _count_jsonl_lines(path: str | Path) -> int:
    """Count JSONL rows without parsing large DAG objects."""
    count = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def iter_shuffled_jsonl_batches(
    path: str | Path,
    batch_size: int,
    buffer_size: int = 2048,
    seed: int | None = None,
) -> Iterator[list[dict[str, Any]]]:
    """Yield deterministic shuffle-buffered JSONL batches across repeated epochs.

    The iterator owns at most ``buffer_size`` parsed rows internally, and even
    including the yielded batch the live rows produced by the stream remain
    bounded by that same capacity. Rows are randomly popped from a bounded
    reservoir-style shuffle buffer, which is then refilled from the stream.
    Because batch rows share that capacity, ``batch_size`` must not exceed
    ``buffer_size``.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if buffer_size < 1:
        raise ValueError("buffer_size must be positive")
    if batch_size > buffer_size:
        raise ValueError("batch_size must not exceed buffer_size")
    rng = random.Random(seed)
    pending: list[dict[str, Any]] = []
    first_epoch = True

    while True:
        stream = iter(_read_jsonl(path))
        stream_exhausted = False
        reservoir: list[dict[str, Any]] = []

        def fill_reservoir() -> None:
            nonlocal stream_exhausted
            target = buffer_size - len(pending)
            while len(reservoir) < target and not stream_exhausted:
                try:
                    reservoir.append(next(stream))
                except StopIteration:
                    stream_exhausted = True

        fill_reservoir()
        if not reservoir and not pending:
            if first_epoch:
                return
            return
        first_epoch = False

        while reservoir:
            while reservoir and len(pending) < batch_size:
                index = rng.randrange(len(reservoir))
                item = reservoir[index]
                reservoir[index] = reservoir[-1]
                reservoir.pop()
                pending.append(item)
            if len(pending) == batch_size:
                batch = pending
                pending = []
                yield batch
                fill_reservoir()


def _node_items(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    dag = record.get("dag") if isinstance(record.get("dag"), Mapping) else record
    nodes = dag.get("nodes", [])
    return list(nodes) if isinstance(nodes, Sequence) and not isinstance(nodes, (str, bytes)) else []


def _edge_items(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    dag = record.get("dag") if isinstance(record.get("dag"), Mapping) else record
    edges = dag.get("edges", [])
    return list(edges) if isinstance(edges, Sequence) and not isinstance(edges, (str, bytes)) else []


_HIRA_TO_KATA = {codepoint: codepoint + 0x60 for codepoint in range(0x3041, 0x3097)}
_HIRA_TO_KATA[ord("ゝ")] = ord("ヽ")
_HIRA_TO_KATA[ord("ゞ")] = ord("ヾ")


def hira_to_kata(text: str) -> str:
    """Convert hiragana to katakana with the Rust lattice's mark composition."""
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


def lattice_reading_for_model(record: Mapping[str, Any]) -> str:
    """Return the reading in the same character coordinate system as the DAG.

    ``kotoha-cli`` normalizes the lattice input to hiragana, while the neural
    encoder consumes katakana. The conversion is safe only when it is length
    preserving; composed voice marks can collapse two code points into one and
    would otherwise invalidate every ``start_char``/``end_char`` after them.
    """
    reading = str(record.get("reading") or record.get("input") or "")
    normalized = hira_to_kata(reading)
    return normalized if len(normalized) == len(reading) else reading


def explicit_gold_node_ids(record: Mapping[str, Any]) -> list[int]:
    ids = record.get("gold_node_ids")
    if ids is None and isinstance(record.get("dag"), Mapping):
        ids = record["dag"].get("gold_node_ids")
    return [int(item) for item in (ids or ())]


def gold_node_indices(record: Mapping[str, Any]) -> list[int]:
    """Ordered union of CLI gold IDs and legacy per-node ``gold`` markers."""
    nodes = _node_items(record)
    indices: list[int] = []
    seen: set[int] = set()
    for node_id in explicit_gold_node_ids(record):
        if 0 <= node_id < len(nodes) and node_id not in seen:
            seen.add(node_id)
            indices.append(node_id)
    for index, node in enumerate(nodes):
        if bool(node.get("gold", False)) and index not in seen:
            seen.add(index)
            indices.append(index)

    def position(index: int) -> tuple[int, int, int]:
        node = nodes[index]
        start = int(node.get("start", node.get("start_char", 0)))
        end = int(node.get("end", node.get("end_char", start + 1)))
        return start, end, index

    indices.sort(key=position)
    return indices


def collate_dag_records(records: Sequence[Mapping[str, Any]], tokenizer: Any) -> dict[str, Any]:
    """Normalize DAG JSON records into the padded tensor contract.

    The real ``kotoha-cli dag --jsonl`` schema uses ``start_char``,
    ``end_char``, ``word_cost``/``prefix_cost``/``suffix_cost``,
    ``is_unknown``, top-level ``gold_node_ids``, and edge ``conn_cost``.
    Legacy ``start``/``end``/``cost``/``gold`` keys remain accepted for unit
    fixtures and older harvested files.
    """
    import torch

    from ml.train.kotoha_bi_crf import PAD_ID, deterministic_surface_hashes

    encoded: list[
        tuple[list[int], list[int], list[Mapping[str, Any]], list[Mapping[str, Any]], list[int]]
    ] = []
    for record in records:
        reading = lattice_reading_for_model(record)
        ids, _start, positions = tokenizer.encode_lite_input(
            reading,
            str(record.get("left_context") or record.get("context") or ""),
            str(record.get("app_domain") or "generic"),
        )
        gold_ids = [int(item) for item in (record.get("gold_node_ids") or ())]
        encoded.append((ids, positions, _node_items(record), _edge_items(record), gold_ids))
    if not encoded:
        raise ValueError("cannot collate an empty DAG batch")

    batch = len(encoded)
    width = max(len(ids) for ids, _pos, _n, _e, _g in encoded)
    boundaries = max(len(pos) for _ids, pos, _n, _e, _g in encoded)
    node_count = max(len(nodes) for _ids, _pos, nodes, _e, _g in encoded)
    edge_count = max(len(edges) for _ids, _pos, _n, edges, _g in encoded)
    node_count = max(node_count, 1)
    edge_count = max(edge_count, 1)

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype)

    input_ids = torch.full((batch, width), PAD_ID, dtype=torch.long)
    attn_mask = torch.zeros((batch, width), dtype=torch.bool)
    read_pos = zeros((batch, boundaries), torch.long)
    node_start = zeros((batch, node_count), torch.long)
    node_end = zeros((batch, node_count), torch.long)
    node_valid = torch.zeros((batch, node_count), dtype=torch.bool)
    surf_h1 = zeros((batch, node_count), torch.long)
    surf_h2 = zeros((batch, node_count), torch.long)
    node_lid = zeros((batch, node_count), torch.long)
    node_rid = zeros((batch, node_count), torch.long)
    scalar = zeros((batch, node_count, 4), torch.float32)
    edge_src = zeros((batch, edge_count), torch.long)
    edge_dst = zeros((batch, edge_count), torch.long)
    edge_valid = torch.zeros((batch, edge_count), dtype=torch.bool)
    edge_cost = zeros((batch, edge_count), torch.float32)
    gold_node = torch.zeros((batch, node_count), dtype=torch.bool)
    gold_edge = torch.zeros((batch, edge_count), dtype=torch.bool)

    for item, (ids, positions, nodes, edges, gold_ids) in enumerate(encoded):
        input_ids[item, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn_mask[item, : len(ids)] = True
        read_pos[item, : len(positions)] = torch.tensor(positions, dtype=torch.long)
        if len(positions) < boundaries:
            read_pos[item, len(positions) :] = positions[-1]
        for node_index, node in enumerate(nodes[:node_count]):
            start = int(node.get("start", node.get("start_char", 0)))
            end = int(node.get("end", node.get("end_char", start + 1)))
            surface = str(node.get("surface") or node.get("text") or "")
            node_start[item, node_index] = start
            node_end[item, node_index] = end
            node_valid[item, node_index] = end > start
            surf_h1[item, node_index], surf_h2[item, node_index] = deterministic_surface_hashes(surface)
            node_lid[item, node_index] = int(node.get("lid", node.get("left_id", 0)))
            node_rid[item, node_index] = int(node.get("rid", node.get("right_id", 0)))
            cost = float(node.get(
                "cost",
                float(node.get("word_cost", 0.0))
                + float(node.get("prefix_cost", 0.0))
                + float(node.get("suffix_cost", 0.0)),
            ))
            is_unknown = 1.0 if node.get("is_unknown") else 0.0
            span_norm = (end - start) / 16.0
            script_flag = 1.0 if surface.isascii() else 0.0
            scalar[item, node_index] = torch.tensor(
                [cost, is_unknown, span_norm, script_flag], dtype=torch.float32,
            )
            gold_node[item, node_index] = bool(node.get("gold", False)) or node_index in gold_ids
        gold_pairs = set(zip(gold_ids, gold_ids[1:], strict=False))
        for edge_index, edge in enumerate(edges[:edge_count]):
            src = int(edge.get("src", edge.get("source", 0)))
            dst = int(edge.get("dst", edge.get("target", 0)))
            edge_src[item, edge_index] = src
            edge_dst[item, edge_index] = dst
            edge_valid[item, edge_index] = True
            edge_cost[item, edge_index] = float(edge.get("cost", edge.get("conn_cost", 0.0)))
            gold_edge[item, edge_index] = bool(edge.get("gold", False)) or (src, dst) in gold_pairs

    return {
        "input_ids": input_ids,
        "attn_mask": attn_mask,
        "read_pos": read_pos,
        "node_start_char": node_start,
        "node_end_char": node_end,
        "node_valid": node_valid,
        "node_surf_h1": surf_h1,
        "node_surf_h2": surf_h2,
        "node_lid": node_lid,
        "node_rid": node_rid,
        "node_scalar_feats": scalar,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_valid": edge_valid,
        "edge_conn_cost": edge_cost,
        "gold_node_mask": gold_node,
        "gold_edge_mask": gold_edge,
    }


def _batched_values(values: Sequence[Any], size: int) -> Iterator[tuple[Any, ...]]:
    for start in range(0, len(values), size):
        yield tuple(values[start : start + size])


def _training_texts(records: Iterable[Mapping[str, Any]]) -> Iterator[str]:
    for record in records:
        yield str(record.get("reading") or record.get("input") or "")
        yield str(record.get("surface") or record.get("output") or "")
        yield str(record.get("left_context") or record.get("context") or "")
        for node in _node_items(record):
            yield str(node.get("surface") or node.get("text") or "")


def _source_texts(path: str | Path) -> Iterator[str]:
    """Yield compact source-row text fields for tokenizer construction."""
    for record in _read_jsonl(path):
        yield str(record.get("input") or record.get("reading") or "")
        yield str(record.get("output") or record.get("surface") or "")
        yield str(record.get("left_context") or record.get("context") or "")


def _jsonl_has_text_field(path: str | Path, *keys: str) -> bool:
    for record in _read_jsonl(path):
        if any(str(record.get(key) or "") for key in keys):
            return True
    return False


def charlm_sequence_logprobs(
    model: Any,
    tokenizer: Any,
    surfaces: Sequence[Any],
    left_context: str | Sequence[str] = "",
    app_domain: str | Sequence[str] = "generic",
    direction: str = "fwd",
    device: Any = None,
    *,
    grad_enabled: bool = False,
) -> Any:
    """Score many candidate surfaces in one collated CharLM forward pass."""
    from ml.train.kotoha_charlm import batched_sequence_logprobs, build_sft_example

    if not surfaces:
        raise ValueError("surfaces must not be empty")
    if device is None:
        device = next(model.parameters()).device
    count = len(surfaces)

    def broadcast(value: str | Sequence[str]) -> list[str]:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == count:
            return [str(item) for item in value]
        return [str(value)] * count

    contexts = broadcast(left_context)
    domains = broadcast(app_domain)
    examples = []
    for index, item in enumerate(surfaces):
        if isinstance(item, Mapping):
            surface = str(item.get("surface") or item.get("output") or "")
            context = str(item.get("left_context") or item.get("context") or contexts[index])
            domain = str(item.get("app_domain") or item.get("domain") or domains[index])
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            parts = list(item)
            if not parts:
                raise ValueError("candidate sequence items must not be empty")
            surface = str(parts[0])
            context = str(parts[1]) if len(parts) > 1 else contexts[index]
            domain = str(parts[2]) if len(parts) > 2 else domains[index]
        else:
            surface = str(item)
            context = contexts[index]
            domain = domains[index]
        examples.append(build_sft_example(tokenizer, surface, context, domain, direction))
    return batched_sequence_logprobs(model, examples, device, grad_enabled=grad_enabled)


def charlm_sequence_logprob(
    model: Any,
    tokenizer: Any,
    surface: str,
    left_context: str,
    app_domain: str,
    direction: str,
    device: Any,
) -> float:
    """Length-unnormalized causal log probability of one candidate surface."""
    scores = charlm_sequence_logprobs(
        model,
        tokenizer,
        [surface],
        left_context,
        app_domain,
        direction,
        device,
    )
    return float(scores[0].detach().cpu())


def surface_for_path(record: Mapping[str, Any], node_indices: Sequence[int]) -> str:
    nodes = _node_items(record)
    parts: list[str] = []
    for index in node_indices:
        if index >= len(nodes):
            return ""
        parts.append(str(nodes[index].get("surface") or nodes[index].get("text") or ""))
    return "".join(parts)


def _edge_index_by_pair(record: Mapping[str, Any]) -> dict[tuple[int, int], int]:
    return {
        (
            int(edge.get("src", edge.get("source", -1))),
            int(edge.get("dst", edge.get("target", -1))),
        ): edge_index
        for edge_index, edge in enumerate(_edge_items(record))
    }


def extract_fusion_candidate_rows(
    records: Sequence[Mapping[str, Any]],
    lite: Any,
    tokenizer: Any,
    device: Any,
    k: int = 8,
    *,
    include_gold: bool = True,
    require_reference: bool = True,
) -> list[dict[str, Any]]:
    """Extract pruned lattice competitor tuples without flattening them to scores."""
    if not records:
        return []
    batch = collate_dag_records(records, tokenizer)
    paths_per_row = lite.pruned_kbest(batch, k=k, temp=1.25, threshold=-8.0)
    rows: list[dict[str, Any]] = []
    for item, record in enumerate(records):
        nodes = _node_items(record)
        edge_count = len(_edge_items(record))
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add_candidate(surface: str, node_ids: Sequence[int], edge_ids: Sequence[int]) -> None:
            if not surface or surface in seen:
                return
            if any(node_id < 0 or node_id >= len(nodes) for node_id in node_ids):
                return
            if any(edge_id < 0 or edge_id >= max(edge_count, 1) for edge_id in edge_ids):
                return
            seen.add(surface)
            candidates.append({
                "surface": surface,
                "nodes": tuple(int(node_id) for node_id in node_ids),
                "edges": tuple(int(edge_id) for edge_id in edge_ids),
            })

        for path in paths_per_row[item]:
            surface = surface_for_path(record, path["nodes"])
            add_candidate(surface, path["nodes"], path["edges"])

        reference = str(record.get("output") or record.get("surface") or "")
        if include_gold:
            gold_nodes = gold_node_indices(record)
            gold_surface = surface_for_path(record, gold_nodes)
            edge_by_pair = _edge_index_by_pair(record)
            gold_edges = [
                edge_by_pair[(left, right)]
                for left, right in zip(gold_nodes, gold_nodes[1:], strict=False)
                if (left, right) in edge_by_pair
            ]
            add_candidate(gold_surface, gold_nodes, gold_edges)

        if reference and (include_gold or require_reference):
            reference_index = next(
                (index for index, candidate in enumerate(candidates) if candidate["surface"] == reference),
                None,
            )
            if reference_index is not None:
                candidates.insert(0, candidates.pop(reference_index))
            elif require_reference:
                continue
        if require_reference and (not reference or len(candidates) < 2):
            continue
        if len(candidates) < 1:
            continue
        rows.append({"record": record, "candidates": candidates})
    return rows


def _candidate_path_scores(
    unary: Any,
    trans: Any,
    candidate_rows: Sequence[Mapping[str, Any]],
    device: Any,
) -> Any:
    """Gather padded node/edge IDs into flat float32 path potentials."""
    import torch

    total = sum(len(row["candidates"]) for row in candidate_rows)
    if total == 0:
        return torch.empty(0, dtype=torch.float32, device=device)
    max_nodes = max(
        1,
        max(
            (len(candidate["nodes"]) for row in candidate_rows for candidate in row["candidates"]),
            default=0,
        ),
    )
    max_edges = max(
        1,
        max(
            (len(candidate["edges"]) for row in candidate_rows for candidate in row["candidates"]),
            default=0,
        ),
    )
    batch_index: list[int] = []
    node_index = torch.zeros((total, max_nodes), dtype=torch.long)
    node_mask = torch.zeros((total, max_nodes), dtype=torch.bool)
    edge_index = torch.zeros((total, max_edges), dtype=torch.long)
    edge_mask = torch.zeros((total, max_edges), dtype=torch.bool)
    flat = 0
    for row_index, row in enumerate(candidate_rows):
        for candidate in row["candidates"]:
            batch_index.append(row_index)
            node_ids = list(candidate["nodes"])
            edge_ids = list(candidate["edges"])
            if node_ids:
                node_index[flat, : len(node_ids)] = torch.tensor(node_ids, dtype=torch.long).clamp(
                    min=0, max=max(unary.shape[1] - 1, 0),
                )
                node_mask[flat, : len(node_ids)] = True
            if edge_ids:
                edge_index[flat, : len(edge_ids)] = torch.tensor(edge_ids, dtype=torch.long).clamp(
                    min=0, max=max(trans.shape[1] - 1, 0),
                )
                edge_mask[flat, : len(edge_ids)] = True
            flat += 1

    batch_index_tensor = torch.tensor(batch_index, dtype=torch.long, device=device)
    node_index = node_index.to(device)
    node_mask = node_mask.to(device)
    edge_index = edge_index.to(device)
    edge_mask = edge_mask.to(device)
    unary_f = unary.float()
    trans_f = trans.float()
    node_values = unary_f[batch_index_tensor.unsqueeze(1), node_index]
    node_scores = (node_values * node_mask.to(node_values.dtype)).sum(dim=1)
    if trans.shape[1]:
        edge_values = trans_f[batch_index_tensor.unsqueeze(1), edge_index]
        edge_scores = (edge_values * edge_mask.to(edge_values.dtype)).sum(dim=1)
    else:
        edge_scores = torch.zeros_like(node_scores)
    return node_scores + edge_scores


def _candidate_sequence_items(
    candidate_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, str]], list[int]]:
    items: list[dict[str, str]] = []
    counts: list[int] = []
    for row in candidate_rows:
        record = row["record"]
        context = str(record.get("left_context") or record.get("context") or "")
        domain = str(record.get("app_domain") or "generic")
        counts.append(len(row["candidates"]))
        for candidate in row["candidates"]:
            items.append({
                "surface": str(candidate["surface"]),
                "left_context": context,
                "app_domain": domain,
            })
    return items, counts


def build_fusion_batch(
    records: Sequence[Mapping[str, Any]],
    lite: Any,
    fwd: Any,
    rev: Any,
    tokenizer: Any,
    device: Any,
    k: int = 8,
    *,
    candidate_rows: Sequence[Mapping[str, Any]] | None = None,
    grad_enabled: bool = False,
) -> tuple[Any, Any, Any, Any, Any] | None:
    """Build listwise lattice rewards with one batched forward per CharLM."""
    import torch

    if candidate_rows is None:
        candidate_rows = extract_fusion_candidate_rows(records, lite, tokenizer, device, k=k)
    candidate_rows = [row for row in candidate_rows if len(row["candidates"]) >= 2]
    if not candidate_rows:
        return None
    width = min(len(row["candidates"]) for row in candidate_rows)
    if width < 2:
        return None
    aligned_rows = [
        {"record": row["record"], "candidates": list(row["candidates"][:width])}
        for row in candidate_rows
    ]
    valid_records = [row["record"] for row in aligned_rows]
    batch = collate_dag_records(valid_records, tokenizer)
    context = contextlib.nullcontext() if grad_enabled else torch.no_grad()
    with context:
        output = lite(batch)
        crf_flat = _candidate_path_scores(output.unary, output.trans, aligned_rows, device)
        sequence_items, _counts = _candidate_sequence_items(aligned_rows)
        fwd_flat = charlm_sequence_logprobs(
            fwd, tokenizer, sequence_items, direction="fwd", device=device,
            grad_enabled=grad_enabled,
        )
        rev_flat = charlm_sequence_logprobs(
            rev, tokenizer, sequence_items, direction="rev", device=device,
            grad_enabled=grad_enabled,
        )
    rows = len(aligned_rows)
    lengths = torch.tensor(
        [
            [float(max(len(str(candidate["surface"])), 1)) for candidate in row["candidates"]]
            for row in aligned_rows
        ],
        dtype=torch.float32,
        device=device,
    )
    gold_indices = []
    for row in aligned_rows:
        reference = str(row["record"].get("output") or row["record"].get("surface") or "")
        gold_indices.append(next(
            (
                index
                for index, candidate in enumerate(row["candidates"])
                if candidate["surface"] == reference and reference
            ),
            0,
        ))
    return (
        crf_flat.reshape(rows, width),
        fwd_flat.reshape(rows, width),
        rev_flat.reshape(rows, width),
        lengths,
        torch.tensor(gold_indices, dtype=torch.long, device=device),
    )


def cosine_warmup_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> float:
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if not 0 <= min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if not 0 < warmup_ratio < 1:
        raise ValueError("warmup_ratio must be in (0, 1)")
    warmup_steps = max(1, math.ceil(total_steps * warmup_ratio))
    if step < warmup_steps:
        return float(step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps + 1) / decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def cosine_warmup_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> float:
    return base_lr * cosine_warmup_multiplier(
        step,
        total_steps,
        warmup_ratio=warmup_ratio,
        min_lr_ratio=min_lr_ratio,
    )


def make_cosine_scheduler(optimizer: Any, total_steps: int) -> Any:
    import torch

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_warmup_multiplier(step, total_steps),
    )


def bf16_autocast(device: Any) -> Any:
    import torch

    if torch.device(device).type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def cleanup_device_memory(device: Any) -> None:
    import torch

    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def stage_batch_size(preset: Mapping[str, Any], stage: str) -> int:
    return int(preset.get(f"{stage}_batch", preset.get("batch_size", 8)))


def lite_top1_accuracy(
    records: Sequence[Mapping[str, Any]],
    lite: Any,
    tokenizer: Any,
    device: Any,
    batch_size: int = 16,
) -> float | None:
    import torch

    references = [str(record.get("output") or record.get("surface") or "") for record in records]
    total = sum(bool(reference) for reference in references)
    if not total:
        return None
    was_training = lite.training
    lite.eval()
    correct = 0
    try:
        for chunk in _batched_values(tuple(records), max(1, batch_size)):
            try:
                batch = collate_dag_records(chunk, tokenizer)
                with torch.no_grad(), bf16_autocast(device):
                    decoded = lite.viterbi_decode(batch)
            except (ValueError, IndexError, RuntimeError):
                continue
            for record, prediction in zip(chunk, decoded, strict=False):
                reference = str(record.get("output") or record.get("surface") or "")
                if reference and surface_for_path(record, prediction["nodes"]) == reference:
                    correct += 1
    finally:
        if was_training:
            lite.train()
    return correct / total


def standard_top1_accuracy(
    records: Sequence[Mapping[str, Any]],
    lite: Any,
    fwd: Any,
    rev: Any,
    fusion: Any,
    tokenizer: Any,
    device: Any,
    batch_size: int = 8,
    k: int = 8,
) -> float | None:
    import torch

    references = [str(record.get("output") or record.get("surface") or "") for record in records]
    total = sum(bool(reference) for reference in references)
    if not total:
        return None
    states = (lite.training, fwd.training, rev.training)
    lite.eval()
    fwd.eval()
    rev.eval()
    correct = 0
    try:
        for chunk in _batched_values(tuple(records), max(1, batch_size)):
            try:
                candidate_rows = extract_fusion_candidate_rows(
                    chunk,
                    lite,
                    tokenizer,
                    device,
                    k=k,
                    include_gold=False,
                    require_reference=False,
                )
            except (ValueError, IndexError, RuntimeError):
                continue
            if not candidate_rows:
                continue
            valid_records = [row["record"] for row in candidate_rows]
            batch = collate_dag_records(valid_records, tokenizer)
            with torch.no_grad(), bf16_autocast(device):
                output = lite(batch)
                crf_flat = _candidate_path_scores(output.unary, output.trans, candidate_rows, device)
                sequence_items, counts = _candidate_sequence_items(candidate_rows)
                fwd_flat = charlm_sequence_logprobs(
                    fwd, tokenizer, sequence_items, direction="fwd", device=device,
                )
                rev_flat = charlm_sequence_logprobs(
                    rev, tokenizer, sequence_items, direction="rev", device=device,
                )
                weights = fusion.positive().detach().float()
            offset = 0
            for row, count in zip(candidate_rows, counts, strict=True):
                stop = offset + count
                crf_scores = crf_flat[offset:stop]
                fwd_scores = fwd_flat[offset:stop]
                rev_scores = rev_flat[offset:stop]
                lengths = torch.tensor(
                    [float(max(len(str(candidate["surface"])), 1)) for candidate in row["candidates"]],
                    dtype=torch.float32,
                    device=device,
                )
                combined = (
                    weights[0] * crf_scores
                    + weights[1] * fwd_scores / lengths.pow(weights[6])
                    + weights[2] * rev_scores / lengths.pow(weights[6])
                )
                chosen = int(torch.argmax(combined).item())
                reference = str(row["record"].get("output") or row["record"].get("surface") or "")
                if reference and row["candidates"][chosen]["surface"] == reference:
                    correct += 1
                offset = stop
    finally:
        if states[0]:
            lite.train()
        if states[1]:
            fwd.train()
        if states[2]:
            rev.train()
    return correct / total


def harvest_eval_rows(
    banned_payload: bytes,
    max_rows: int = 500,
    base_url: str = DATASET_BASE_URL,
) -> list[dict[str, Any]]:
    leak_filter = HarvestLeakFilter(load_banned_payload(banned_payload))
    rows: list[dict[str, Any]] = []
    url = f"{base_url}/{EVAL_DEV_SHARD}"
    for row in iter_zstd_jsonl(iter_http_range_bytes(url)):
        reading, output, context = row_texts(row)
        if not reading or not output:
            continue
        if leak_filter.rejects(reading, output, context, context + output, context + reading):
            continue
        rows.append({
            "input": reading,
            "output": output,
            "left_context": context,
            "app_domain": str(row.get("app_domain") or "generic"),
        })
        if len(rows) >= max_rows:
            break
    return rows


def train_scratch_pipeline(
    dag_path: str | Path,
    out_dir: str | Path,
    preset: Mapping[str, Any],
    stage: str,
    eval_dag_path: str | Path | None = None,
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train Lite, both CharLMs, and fusion from harvested DAG records."""
    import torch

    from ml.train.kotoha_bi_crf import BiLatticeCRF, LiteConfig, export_lite_gguf
    from ml.train.kotoha_charlm import (
        FusionParams,
        FwdConfig,
        KotohaCharLM,
        RevConfig,
        build_sft_example,
        collate_sft_examples,
        export_standard_gguf,
        fusion_loss,
    )

    record_count = _count_jsonl_lines(dag_path)
    if not record_count:
        raise RuntimeError("no DAG records survived harvesting and leak filtering")
    eval_records = list(_read_jsonl(eval_dag_path)) if eval_dag_path else []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(preset.get("seed", 3407))
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    lite_batch = stage_batch_size(preset, "lite")
    charlm_batch = stage_batch_size(preset, "charlm")
    fusion_batch_size = stage_batch_size(preset, "fusion")

    # Build the vocabulary from compact source rows when available. Parsing
    # full DAG rows is only a fallback for direct local use of this function.
    from ml.train.kotoha_bi_crf import KotohaCharTokenizer

    if source_path is not None:
        vocab_texts = _source_texts(source_path)
        charlm_path: str | Path = source_path
    else:
        vocab_texts = _training_texts(_read_jsonl(dag_path))
        charlm_path = dag_path
    tokenizer = KotohaCharTokenizer.build_vocab_from_texts(vocab_texts, max_vocab=6144)
    shuffle_buffer = int(preset.get("shuffle_buffer", 2048))
    metrics: dict[str, Any] = {
        "records": record_count,
        "device": str(device),
        "vocab_size": tokenizer.vocab_size,
        "eval_rows": len(eval_records),
        "lite_dev_top1_acc": None,
        "standard_dev_top1_acc": None,
        "stages": {},
    }

    def write_metrics() -> None:
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    lite_config = LiteConfig(vocab_size=tokenizer.vocab_size)
    lite = BiLatticeCRF(lite_config).to(device)
    lite.train()
    optimizer = torch.optim.AdamW(lite.parameters(), lr=3e-4, weight_decay=0.01)
    lite_steps = int(preset["lite_steps"])
    scheduler = make_cosine_scheduler(optimizer, lite_steps)
    losses: list[float] = []
    lite_batches = iter_shuffled_jsonl_batches(
        dag_path,
        lite_batch,
        buffer_size=shuffle_buffer,
        seed=seed,
    )
    for step in range(lite_steps):
        batch_records = next(lite_batches)
        batch = collate_dag_records(batch_records, tokenizer)
        with bf16_autocast(device):
            output = lite(batch)
            loss = output.loss.float()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lite.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach().cpu()))
    del lite_batches
    metrics["stages"]["lite"] = {
        "steps": lite_steps,
        "batch_size": lite_batch,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "lr_final": optimizer.param_groups[0]["lr"],
    }
    if eval_records:
        metrics["lite_dev_top1_acc"] = lite_top1_accuracy(
            eval_records, lite, tokenizer, device, batch_size=16,
        )
    optimizer.zero_grad(set_to_none=True)
    lite_path = out_dir / "kotoha-lite.gguf"
    export_lite_gguf(lite, tokenizer, lite_path)
    del optimizer, scheduler, losses
    cleanup_device_memory(device)
    if stage == "lite":
        write_metrics()
        return metrics

    fwd = KotohaCharLM(FwdConfig(vocab_size=tokenizer.vocab_size)).to(device)
    rev = KotohaCharLM(RevConfig(vocab_size=tokenizer.vocab_size)).to(device)
    if not _jsonl_has_text_field(charlm_path, "output", "surface"):
        raise RuntimeError("no CharLM examples were harvested")
    charlm_metrics: dict[str, Any] = {}
    charlm_steps = int(preset["charlm_steps"])
    for direction, model in (("fwd", fwd), ("rev", rev)):
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
        char_scheduler = make_cosine_scheduler(opt, charlm_steps)
        direction_losses: list[float] = []
        charlm_batches = iter_shuffled_jsonl_batches(
            charlm_path,
            charlm_batch,
            buffer_size=shuffle_buffer,
            seed=seed,
        )
        for step in range(charlm_steps):
            batch_records = next(charlm_batches)
            chosen = []
            for record in batch_records:
                surface = str(record.get("output") or record.get("surface") or "")
                if not surface:
                    continue
                context = str(record.get("left_context") or record.get("context") or "")
                domain = str(record.get("app_domain") or "generic")
                chosen.append(build_sft_example(tokenizer, surface, context, domain, direction))
            if not chosen:
                continue
            ids, labels, mask = collate_sft_examples(chosen)
            ids = ids.to(device)
            labels = labels.to(device)
            mask = mask.to(device)
            with bf16_autocast(device):
                loss = model.sft_loss(ids, labels, mask).float()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            char_scheduler.step()
            direction_losses.append(float(loss.detach().cpu()))
        del charlm_batches
        charlm_metrics[direction] = {
            "steps": charlm_steps,
            "batch_size": charlm_batch,
            "initial_loss": direction_losses[0] if direction_losses else None,
            "final_loss": direction_losses[-1] if direction_losses else None,
            "lr_final": opt.param_groups[0]["lr"],
        }
        opt.zero_grad(set_to_none=True)
        del opt, char_scheduler, direction_losses
        cleanup_device_memory(device)
    metrics["stages"]["charlm"] = charlm_metrics
    cleanup_device_memory(device)
    if stage == "charlm":
        standard_path = out_dir / "kotoha-standard.gguf"
        export_standard_gguf(lite, fwd, rev, FusionParams(), tokenizer, standard_path)
        write_metrics()
        return metrics

    fusion = FusionParams().to(device)
    fusion_steps = int(preset["fusion_steps"])

    for parameter in lite.parameters():
        parameter.requires_grad_(False)
    lite_head_params = []
    for name, parameter in lite.named_parameters():
        if name in {"unary_v", "unary_scale", "conn_scale"} or name.startswith(("trans_u.", "trans_v.")):
            parameter.requires_grad_(True)
            lite_head_params.append(parameter)
    backbone_params = list(lite_head_params)
    for model in (fwd, rev):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for layer in list(model.layers)[-2:]:
            for parameter in layer.parameters():
                parameter.requires_grad_(True)
                backbone_params.append(parameter)
        for parameter in model.lm_head.parameters():
            parameter.requires_grad_(True)
            backbone_params.append(parameter)

    def unique_parameters(parameters: Iterable[Any]) -> list[Any]:
        unique: list[Any] = []
        seen: set[int] = set()
        for parameter in parameters:
            if id(parameter) not in seen:
                seen.add(id(parameter))
                unique.append(parameter)
        return unique

    backbone_params = unique_parameters(backbone_params)
    fusion_params = unique_parameters(fusion.parameters())
    trainable_params = unique_parameters([*fusion_params, *backbone_params])
    fusion_opt = torch.optim.AdamW(
        [
            {"params": fusion_params, "lr": 5e-3, "weight_decay": 0.0},
            {"params": backbone_params, "lr": 1.5e-5, "weight_decay": 0.01},
        ],
    )
    fusion_scheduler = make_cosine_scheduler(fusion_opt, fusion_steps)
    fusion_losses: list[float] = []
    fusion_k = int(preset.get("fusion_k", 8))
    fusion_batches = iter_shuffled_jsonl_batches(
        dag_path,
        fusion_batch_size,
        buffer_size=shuffle_buffer,
        seed=seed + 1,
    )
    cleanup_device_memory(device)

    for step in range(fusion_steps):
        batch_records = next(fusion_batches)
        try:
            with bf16_autocast(device):
                fusion_batch = build_fusion_batch(
                    batch_records,
                    lite,
                    fwd,
                    rev,
                    tokenizer,
                    device,
                    k=fusion_k,
                    grad_enabled=True,
                )
                if fusion_batch is None:
                    continue
                crf_scores, fwd_logprobs, rev_logprobs, lengths, gold_idx = fusion_batch
                loss = fusion_loss(crf_scores, fwd_logprobs, rev_logprobs, lengths, gold_idx, fusion).float()
        except (ValueError, IndexError, RuntimeError):
            continue
        fusion_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        fusion_opt.step()
        fusion_scheduler.step()
        fusion_losses.append(float(loss.detach().cpu()))
        del fusion_batch, crf_scores, fwd_logprobs, rev_logprobs, lengths, gold_idx, loss
    del fusion_batches
    if not fusion_losses:
        raise RuntimeError("no valid lattice-listwise fusion batches could be extracted")
    metrics["stages"]["fusion"] = {
        "steps": len(fusion_losses),
        "batch_size": fusion_batch_size,
        "candidate_rows": "streamed",
        "stream_buffer": shuffle_buffer,
        "initial_loss": fusion_losses[0] if fusion_losses else None,
        "final_loss": fusion_losses[-1] if fusion_losses else None,
        "fusion_lr_final": fusion_opt.param_groups[0]["lr"],
        "backbone_lr_final": fusion_opt.param_groups[1]["lr"],
    }
    fusion_opt.zero_grad(set_to_none=True)
    del fusion_opt, fusion_scheduler, trainable_params
    cleanup_device_memory(device)
    if eval_records:
        metrics["standard_dev_top1_acc"] = standard_top1_accuracy(
            eval_records,
            lite,
            fwd,
            rev,
            fusion,
            tokenizer,
            device,
            batch_size=8,
            k=fusion_k,
        )

    standard_path = out_dir / "kotoha-standard.gguf"
    export_standard_gguf(lite, fwd, rev, fusion, tokenizer, standard_path)
    write_metrics()
    cleanup_device_memory(device)
    return metrics


def run_remote_impl(payload: Mapping[str, Any]) -> Iterator[tuple[str, bytes]]:
    """Container entry point: harvest, train, and stream verified artifacts."""
    remote_root = Path(REMOTE_ROOT)
    remote_root.mkdir(parents=True, exist_ok=True)
    preset = preset_config(str(payload["preset"]))
    stage = normalize_stage(str(payload.get("stage", "all")))
    shard_names = resolve_shard_paths(int(preset["shards"]))
    banned_payload = bytes(payload.get("banned_payload", b""))
    if not banned_payload:
        raise RuntimeError("refusing to harvest without banned_strings.json leak-filter payload")
    rows = harvest_source_rows(
        shard_names,
        banned_payload,
        int(preset["max_rows"]),
        int(preset["workers"]),
    )
    if not rows:
        raise RuntimeError("dataset harvest produced no rows")
    source_path = remote_root / "source_rows.jsonl"
    with source_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    eval_rows = harvest_eval_rows(banned_payload, max_rows=500)
    if not eval_rows:
        raise RuntimeError(f"held-out evaluation shard {EVAL_DEV_SHARD} produced no rows")
    eval_dag_path = run_kotoha_dag(
        eval_rows,
        remote_root / "dev_dags.jsonl",
        workers=min(4, int(preset["workers"])),
        drop_invalid=False,
        include_targets=False,
    )
    dag_path = run_kotoha_dag(
        rows,
        remote_root / "train_dags.jsonl",
        workers=int(preset["workers"]),
        include_targets=True,
    )
    row_count = len(rows)
    del rows, eval_rows
    gc.collect()
    out_dir = remote_root / "out"
    metrics = train_scratch_pipeline(
        dag_path,
        out_dir,
        preset,
        stage,
        eval_dag_path=eval_dag_path,
        source_path=source_path,
    )
    metrics["harvest"] = {
        "dataset": DATASET_REPO,
        "shards": shard_names,
        "rows": row_count,
        "eval_rows": metrics.get("eval_rows"),
        "range_bytes": HTTP_RANGE_SIZE,
        "transport_encoding": "identity",
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    yield from collect_artifacts(out_dir)


# ---------------------------------------------------------------------------
# Modal image and functions. The guarded import keeps dry-run tests local-only.
# ---------------------------------------------------------------------------

try:  # pragma: no cover - Modal is optional in local test environments
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]


if modal is not None:  # pragma: no cover - exercised by live Modal runs
    rustup = "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"
    mozc_dir = "/opt/mozc-oss"
    _image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install(
            "build-essential", "cmake", "git", "curl", "ca-certificates",
            "pkg-config", "libssl-dev", "libsqlite3-dev", "unzip",
        )
        .run_commands(rustup)
        .env({
            "PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "PYTHONPATH": REMOTE_REPO,
            "TOKENIZERS_PARALLELISM": "false",
        })
        .pip_install("torch", "numpy", "httpx", "zstandard")
        .add_local_dir(str(REPO_ROOT / "crates"), f"{REMOTE_REPO}/crates", copy=True)
        .add_local_file(str(REPO_ROOT / "Cargo.toml"), f"{REMOTE_REPO}/Cargo.toml", copy=True)
        .add_local_file(str(REPO_ROOT / "Cargo.lock"), f"{REMOTE_REPO}/Cargo.lock", copy=True)
        .add_local_file(str(ML_ROOT / "train" / "__init__.py"), f"{REMOTE_TRAIN_DIR}/__init__.py", copy=True)
        .add_local_file(str(ML_ROOT / "train" / "kotoha_bi_crf.py"), f"{REMOTE_TRAIN_DIR}/kotoha_bi_crf.py", copy=True)
        .add_local_file(str(ML_ROOT / "train" / "kotoha_charlm.py"), f"{REMOTE_TRAIN_DIR}/kotoha_charlm.py", copy=True)
        .add_local_file(str(Path(__file__).resolve()), f"{REMOTE_TRAIN_DIR}/modal_kotoha_scratch.py", copy=True)
        .run_commands(
            f"cd {REMOTE_REPO} && /root/.cargo/bin/cargo build --release --no-default-features -p kotoha-cli",
            "git clone --depth 1 https://github.com/google/mozc /opt/mozc-src",
            "mkdir -p /opt/sudachi && curl -fL -o /tmp/small_lex.zip http://sudachi.s3-website-ap-northeast-1.amazonaws.com/sudachidict-raw/20261015/small_lex.zip && curl -fL -o /tmp/core_lex.zip http://sudachi.s3-website-ap-northeast-1.amazonaws.com/sudachidict-raw/20261015/core_lex.zip && curl -fL -o /tmp/notcore_lex.zip http://sudachi.s3-website-ap-northeast-1.amazonaws.com/sudachidict-raw/20261015/notcore_lex.zip && unzip -q /tmp/small_lex.zip -d /opt/sudachi && unzip -q /tmp/core_lex.zip -d /opt/sudachi && unzip -q /tmp/notcore_lex.zip -d /opt/sudachi && rm -f /tmp/*_lex.zip",
            f"mkdir -p {mozc_dir} && cp /opt/mozc-src/src/data/dictionary_oss/* {mozc_dir}/ && cp /opt/mozc-src/src/data/rules/boundary.def /opt/mozc-src/src/data/rules/segmenter.def {mozc_dir}/",
            f"test -f {mozc_dir}/id.def && test -f {mozc_dir}/connection_single_column.txt && {REMOTE_CLI} compile --mozc-dir {mozc_dir} --sudachi-dir /opt/sudachi --out {REMOTE_DICT}",
        )
    )
    _app = modal.App("kotoha-scratch-trainer", image=_image)

    def _remote_entry(payload: dict[str, Any]) -> Iterator[tuple[str, bytes]]:
        yield from run_remote_impl(payload)

    train_a100_80 = _app.function(
        name="train_a100_80",
        gpu="A100-80GB", timeout=8 * 60 * 60, cpu=8, memory=65536,
        max_containers=1, is_generator=True,
    )(_remote_entry)
    train_a100_40 = _app.function(
        name="train_a100_40",
        gpu="A100-40GB", timeout=8 * 60 * 60, cpu=8, memory=65536,
        max_containers=1, is_generator=True,
    )(_remote_entry)
    train_l40s = _app.function(
        name="train_l40s",
        gpu="L40S", timeout=8 * 60 * 60, cpu=8, memory=49152,
        max_containers=1, is_generator=True,
    )(_remote_entry)

    @_app.local_entrypoint()
    def modal_entrypoint(
        preset: str = "smoke",
        stage: str = "all",
        gpu: str = DEFAULT_GPU,
        out_dir: str = str(REPO_ROOT / "data" / "models" / "scratch"),
        banned_path: str = str(REPO_ROOT / "data" / "banned_strings.json"),
    ) -> None:
        execute_run(preset=preset, stage=stage, gpu=gpu, out_dir=out_dir, banned_path=banned_path)


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    preset = preset_config(args.preset)
    return {
        "preset": preset,
        "stage": normalize_stage(args.stage),
        "gpu": normalize_gpu(args.gpu),
        "out_dir": args.out_dir,
        "dataset": DATASET_REPO,
        "http": {
            "range_chunk_bytes": HTTP_RANGE_SIZE,
            "accept_encoding": "identity",
            "compression": "zstandard",
        },
        "modal": {
            "image": "debian-slim + rust/cargo + torch + numpy + httpx + zstandard + mozc/sudachi unified dictionary",
            "crate_build": "cargo build --release --no-default-features -p kotoha-cli",
            "dictionary": REMOTE_DICT,
            "persistent_storage": "none",
            "artifact_stream": "remote_gen, 16 MiB chunks, sha256 manifest",
        },
        "eval": {"shard": EVAL_DEV_SHARD, "max_rows": 500},
        "banned_path": args.banned_path,
    }


def execute_run(
    *,
    preset: str,
    stage: str,
    gpu: str,
    out_dir: str,
    banned_path: str,
) -> dict[str, str]:  # pragma: no cover - requires Modal credentials and a GPU
    if modal is None:
        raise RuntimeError("the 'modal' package is not installed locally")
    gpu_name = normalize_gpu(gpu)
    banned_file = Path(banned_path)
    if not banned_file.is_file():
        raise RuntimeError(f"banned strings file not found: {banned_file}")
    banned_payload = banned_file.read_bytes()
    if not banned_payload:
        raise RuntimeError(f"banned strings file is empty: {banned_file}")
    payload = {
        "preset": preset,
        "stage": stage,
        "banned_payload": banned_payload,
    }
    function = {
        "A100-80GB": train_a100_80,
        "A100-40GB": train_a100_40,
        "L40S": train_l40s,
    }[gpu_name]
    with modal.enable_output(), _app.run():
        result = consume_artifact_stream(function.remote_gen(payload), out_dir)
    summary = {
        "written": {**result["files"], "metrics": result["metrics_path"]},
        "records": result["metrics"].get("records"),
        "gpu": gpu_name,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return result["files"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=tuple(PRESETS), default="smoke")
    parser.add_argument("--stage", choices=("all", "lite", "charlm", "fusion"), default="all")
    parser.add_argument("--gpu", default=DEFAULT_GPU, help=f"one of {', '.join(SUPPORTED_GPUS)}")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "models" / "scratch"))
    parser.add_argument("--banned-path", default=str(REPO_ROOT / "data" / "banned_strings.json"))
    parser.add_argument("--dry-run", action="store_true", help="print the execution plan and exit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = build_plan(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0
    try:
        execute_run(
            preset=args.preset,
            stage=args.stage,
            gpu=args.gpu,
            out_dir=args.out_dir,
            banned_path=args.banned_path,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
