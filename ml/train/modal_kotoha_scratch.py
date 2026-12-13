"""Zero-persistent-storage Modal trainer for the from-scratch Kotoha stack.

The launcher builds a cached image containing Rust, ``kotoha-cli``, PyTorch,
and the small Python training modules. Inputs and results move as in-memory
bytes or generator chunks; artifacts never touch Modal persistent storage.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable, Iterator, Mapping, Sequence

ML_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ML_ROOT.parent
REMOTE_ROOT = "/tmp/kotoha_scratch"
REMOTE_REPO = "/opt/kotoha"
REMOTE_TRAIN_DIR = f"{REMOTE_REPO}/ml/train"
REMOTE_CLI = f"{REMOTE_REPO}/target/release/kotoha-cli"
REMOTE_DICT = "/opt/kotoha/mozc.kdict"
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
        "shards": 64,
        "max_rows": 100000,
        "lite_steps": 4000,
        "charlm_steps": 4000,
        "fusion_steps": 1200,
        "batch_size": 8,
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


def run_kotoha_dag(
    rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    *,
    binary: str = REMOTE_CLI,
    dict_path: str = REMOTE_DICT,
) -> Path:
    """Run the lattice-DAG emitter and write one normalized JSON object per line."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    request_lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    command = [binary, "dag", "--jsonl", "--dict", dict_path]
    process = subprocess.run(
        command,
        input=request_lines,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(f"kotoha-cli dag exited {process.returncode}: {process.stderr[-2000:]}")
    emitted = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    if len(emitted) != len(rows):
        raise RuntimeError(f"kotoha-cli dag emitted {len(emitted)} rows for {len(rows)} inputs")
    merged: list[dict[str, Any]] = []
    for source, dag_row in zip(rows, emitted, strict=True):
        if not isinstance(dag_row, dict):
            raise RuntimeError("kotoha-cli dag emitted a non-object JSONL row")
        combined = dict(dag_row)
        for key in ("input", "output", "left_context", "app_domain"):
            combined.setdefault(key, source.get(key, ""))
        merged.append(combined)
    out_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in merged),
        encoding="utf-8",
    )
    return out_path


# ---------------------------------------------------------------------------
# Remote training implementation
# ---------------------------------------------------------------------------


def _read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _node_items(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    dag = record.get("dag") if isinstance(record.get("dag"), Mapping) else record
    nodes = dag.get("nodes", [])
    return list(nodes) if isinstance(nodes, Sequence) and not isinstance(nodes, (str, bytes)) else []


def _edge_items(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    dag = record.get("dag") if isinstance(record.get("dag"), Mapping) else record
    edges = dag.get("edges", [])
    return list(edges) if isinstance(edges, Sequence) and not isinstance(edges, (str, bytes)) else []


def collate_dag_records(records: Sequence[Mapping[str, Any]], tokenizer: Any) -> dict[str, Any]:
    """Normalize DAG JSON records into the padded tensor contract.

    Accepted node keys are ``start``/``end``/``surface``/``lid``/``rid`` plus
    optional ``cost``, ``features``, and ``gold``. Edges use ``src``/``dst``
    plus optional ``cost`` and ``gold``. This is also the documented JSON shape
    consumed by this trainer when a future CLI emitter adds richer fields.
    """
    import torch

    from ml.train.kotoha_bi_crf import PAD_ID, deterministic_surface_hashes

    encoded: list[tuple[list[int], list[int], list[Mapping[str, Any]], list[Mapping[str, Any]]]] = []
    for record in records:
        reading = str(record.get("reading") or record.get("input") or "")
        ids, _start, positions = tokenizer.encode_lite_input(
            reading,
            str(record.get("left_context") or record.get("context") or ""),
            str(record.get("app_domain") or "generic"),
        )
        encoded.append((ids, positions, _node_items(record), _edge_items(record)))
    if not encoded:
        raise ValueError("cannot collate an empty DAG batch")

    batch = len(encoded)
    width = max(len(ids) for ids, _pos, _n, _e in encoded)
    boundaries = max(len(pos) for _ids, pos, _n, _e in encoded)
    node_count = max(len(nodes) for _ids, _pos, nodes, _e in encoded)
    edge_count = max(len(edges) for _ids, _pos, _n, edges in encoded)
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

    for item, (ids, positions, nodes, edges) in enumerate(encoded):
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
            features = node.get("features")
            if isinstance(features, Sequence) and not isinstance(features, (str, bytes)):
                values = [float(value) for value in list(features)[:4]]
            else:
                values = []
            cost = float(node.get("cost", values[0] if values else 0.0))
            auxiliary = values[1:4] if len(values) >= 4 else values[:3]
            values = [cost, *auxiliary]
            values = (values + [float(end - start), 0.0, 0.0])[:4]
            scalar[item, node_index] = torch.tensor(values, dtype=torch.float32)
            gold_node[item, node_index] = bool(node.get("gold", False))
        for edge_index, edge in enumerate(edges[:edge_count]):
            edge_src[item, edge_index] = int(edge.get("src", edge.get("source", 0)))
            edge_dst[item, edge_index] = int(edge.get("dst", edge.get("target", 0)))
            edge_valid[item, edge_index] = True
            edge_cost[item, edge_index] = float(edge.get("cost", edge.get("conn_cost", 0.0)))
            gold_edge[item, edge_index] = bool(edge.get("gold", False))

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


def _training_texts(records: Sequence[Mapping[str, Any]]) -> Iterator[str]:
    for record in records:
        yield str(record.get("reading") or record.get("input") or "")
        yield str(record.get("surface") or record.get("output") or "")
        yield str(record.get("left_context") or record.get("context") or "")
        for node in _node_items(record):
            yield str(node.get("surface") or node.get("text") or "")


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
    import torch

    from ml.train.kotoha_charlm import build_sft_example

    input_ids, labels = build_sft_example(
        tokenizer, surface, left_context, app_domain, direction,
    )
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    label_tensor = torch.tensor([labels], dtype=torch.long, device=device)
    mask = torch.ones_like(ids, dtype=torch.bool, device=device)
    with torch.no_grad():
        logits = model(ids, mask).float()
        logprobs = torch.log_softmax(logits, dim=-1)
        valid = label_tensor.ne(-100)
        gathered = logprobs.gather(
            2,
            label_tensor.clamp_min(0).unsqueeze(-1),
        ).squeeze(-1)
        return float((gathered * valid).sum().detach().cpu())


def surface_for_path(record: Mapping[str, Any], node_indices: Sequence[int]) -> str:
    nodes = _node_items(record)
    parts: list[str] = []
    for index in node_indices:
        if index >= len(nodes):
            return ""
        parts.append(str(nodes[index].get("surface") or nodes[index].get("text") or ""))
    return "".join(parts)


def build_fusion_batch(
    records: Sequence[Mapping[str, Any]],
    lite: Any,
    fwd: Any,
    rev: Any,
    tokenizer: Any,
    device: Any,
    k: int = 8,
) -> tuple[Any, Any, Any, Any, Any] | None:
    """Extract exact lattice-path rewards and CharLM logprobs for one batch."""
    import torch

    batch = collate_dag_records(records, tokenizer)
    with torch.no_grad():
        output = lite(batch)
    paths_per_row = lite.pruned_kbest(batch, k=k, temp=1.25, threshold=-8.0)
    crf_rows: list[list[float]] = []
    fwd_rows: list[list[float]] = []
    rev_rows: list[list[float]] = []
    len_rows: list[list[float]] = []
    gold_indices: list[int] = []

    unary = output.unary.detach().cpu()
    trans = output.trans.detach().cpu()
    for item, record in enumerate(records):
        reference = str(record.get("output") or record.get("surface") or "")
        candidates: list[tuple[str, float]] = []
        seen: set[str] = set()
        for path in paths_per_row[item]:
            surface = surface_for_path(record, path["nodes"])
            if not surface or surface in seen:
                continue
            seen.add(surface)
            node_score = sum(float(unary[item, node]) for node in path["nodes"])
            edge_score = sum(float(trans[item, edge]) for edge in path["edges"])
            candidates.append((surface, node_score + edge_score))

        # The gold segmentation is always a valid competitor, even when the
        # pruned approximate candidate set did not contain it.
        gold_nodes = [
            index for index, node in enumerate(_node_items(record)) if bool(node.get("gold", False))
        ]
        gold_nodes.sort(key=lambda index: (
            int(_node_items(record)[index].get("start", _node_items(record)[index].get("start_char", 0))),
            int(_node_items(record)[index].get("end", _node_items(record)[index].get("end_char", 0))),
        ))
        gold_surface = surface_for_path(record, gold_nodes) or reference
        if gold_surface and gold_surface not in seen:
            node_score = sum(float(unary[item, node]) for node in gold_nodes)
            edge_scores = 0.0
            edges = _edge_items(record)
            edge_by_pair = {
                (int(edge.get("src", edge.get("source", -1))), int(edge.get("dst", edge.get("target", -1)))): edge_index
                for edge_index, edge in enumerate(edges)
            }
            for left, right in zip(gold_nodes, gold_nodes[1:], strict=False):
                edge_index = edge_by_pair.get((left, right))
                if edge_index is not None:
                    edge_scores += float(trans[item, edge_index])
            candidates.append((gold_surface, node_score + edge_scores))
            seen.add(gold_surface)

        if not reference or len(candidates) < 2:
            continue
        by_surface = {surface: index for index, (surface, _score) in enumerate(candidates)}
        gold_index = by_surface.get(reference)
        if gold_index is None:
            if not gold_surface or gold_surface != reference:
                continue
            gold_index = by_surface.get(gold_surface)
        if gold_index is None:
            continue

        context = str(record.get("left_context") or record.get("context") or "")
        domain = str(record.get("app_domain") or "generic")
        candidates.sort(key=lambda pair: 0 if pair[0] == reference else 1)
        gold_index = 0
        crf_rows.append([score for _surface, score in candidates])
        fwd_rows.append([
            charlm_sequence_logprob(fwd, tokenizer, surface, context, domain, "fwd", device)
            for surface, _score in candidates
        ])
        rev_rows.append([
            charlm_sequence_logprob(rev, tokenizer, surface, context, domain, "rev", device)
            for surface, _score in candidates
        ])
        len_rows.append([float(max(len(surface), 1)) for surface, _score in candidates])
        gold_indices.append(gold_index)

    if not crf_rows:
        return None
    width = min(len(row) for row in crf_rows)
    if width < 2:
        return None
    crf_rows = [row[:width] for row in crf_rows]
    fwd_rows = [row[:width] for row in fwd_rows]
    rev_rows = [row[:width] for row in rev_rows]
    len_rows = [row[:width] for row in len_rows]
    return (
        torch.tensor(crf_rows, dtype=torch.float32, device=device),
        torch.tensor(fwd_rows, dtype=torch.float32, device=device),
        torch.tensor(rev_rows, dtype=torch.float32, device=device),
        torch.tensor(len_rows, dtype=torch.float32, device=device),
        torch.tensor(gold_indices, dtype=torch.long, device=device),
    )


def train_scratch_pipeline(
    dag_path: str | Path,
    out_dir: str | Path,
    preset: Mapping[str, Any],
    stage: str,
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
    )

    records = list(_read_jsonl(dag_path))
    if not records:
        raise RuntimeError("no DAG records survived harvesting and leak filtering")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(preset.get("seed", 3407))
    random.seed(seed)
    torch.manual_seed(seed)
    batch_size = int(preset["batch_size"])

    # Frequency order is deterministic because record order is deterministic.
    from ml.train.kotoha_bi_crf import KotohaCharTokenizer

    tokenizer = KotohaCharTokenizer.build_vocab_from_texts(_training_texts(records), max_vocab=6144)
    metrics: dict[str, Any] = {
        "records": len(records),
        "device": str(device),
        "vocab_size": tokenizer.vocab_size,
        "stages": {},
    }

    lite_config = LiteConfig(vocab_size=tokenizer.vocab_size)
    lite = BiLatticeCRF(lite_config).to(device)
    optimizer = torch.optim.AdamW(lite.parameters(), lr=3e-4, weight_decay=0.01)
    losses: list[float] = []
    lite_steps = int(preset["lite_steps"])
    for step in range(lite_steps):
        offset = (step * batch_size) % len(records)
        batch_records = [records[(offset + index) % len(records)] for index in range(batch_size)]
        batch = collate_dag_records(batch_records, tokenizer)
        output = lite(batch)
        optimizer.zero_grad(set_to_none=True)
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(lite.parameters(), 1.0)
        optimizer.step()
        losses.append(float(output.loss.detach().cpu()))
    metrics["stages"]["lite"] = {
        "steps": lite_steps,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
    }
    lite_path = out_dir / "kotoha-lite.gguf"
    export_lite_gguf(lite, tokenizer, lite_path)
    if stage == "lite":
        (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return metrics

    fwd = KotohaCharLM(FwdConfig(vocab_size=tokenizer.vocab_size)).to(device)
    rev = KotohaCharLM(RevConfig(vocab_size=tokenizer.vocab_size)).to(device)
    examples: dict[str, list[tuple[list[int], list[int]]]] = {"fwd": [], "rev": []}
    for record in records:
        surface = str(record.get("surface") or record.get("output") or "")
        context = str(record.get("left_context") or record.get("context") or "")
        domain = str(record.get("app_domain") or "generic")
        if surface:
            examples["fwd"].append(build_sft_example(tokenizer, surface, context, domain, "fwd"))
            examples["rev"].append(build_sft_example(tokenizer, surface, context, domain, "rev"))
    charlm_metrics: dict[str, Any] = {}
    charlm_steps = int(preset["charlm_steps"])
    for direction, model in (("fwd", fwd), ("rev", rev)):
        if not examples[direction]:
            raise RuntimeError("no CharLM examples were harvested")
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
        direction_losses: list[float] = []
        for step in range(charlm_steps):
            offset = (step * batch_size) % len(examples[direction])
            chosen = [examples[direction][(offset + index) % len(examples[direction])] for index in range(batch_size)]
            ids, labels, mask = collate_sft_examples(chosen)
            ids = ids.to(device)
            labels = labels.to(device)
            mask = mask.to(device)
            loss = model.sft_loss(ids, labels, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            direction_losses.append(float(loss.detach().cpu()))
        charlm_metrics[direction] = {
            "steps": charlm_steps,
            "initial_loss": direction_losses[0] if direction_losses else None,
            "final_loss": direction_losses[-1] if direction_losses else None,
        }
    metrics["stages"]["charlm"] = charlm_metrics
    if stage == "charlm":
        standard_path = out_dir / "kotoha-standard.gguf"
        export_standard_gguf(lite, fwd, rev, FusionParams(), tokenizer, standard_path)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return metrics

    fusion = FusionParams().to(device)
    fusion_opt = torch.optim.AdamW(fusion.parameters(), lr=1e-2)
    fusion_losses: list[float] = []
    fusion_steps = int(preset["fusion_steps"])
    from ml.train.kotoha_charlm import fusion_loss

    # Freeze the trained scalar models and optimize only the small fusion
    # coefficient vector on exact lattice paths. Candidate extraction is cached
    # in round-robin batches; every row contains the reference surface plus at
    # least one competitor whenever the underlying DAG is well formed.
    fusion_batches = []
    scan_limit = min(len(records), max(batch_size * 16, fusion_steps * batch_size))
    for start in range(0, scan_limit, batch_size):
        batch_records = records[start : start + batch_size]
        try:
            fusion_batch = build_fusion_batch(batch_records, lite, fwd, rev, tokenizer, device)
        except (ValueError, IndexError, RuntimeError):
            continue
        if fusion_batch is not None:
            fusion_batches.append(fusion_batch)
    if not fusion_batches:
        raise RuntimeError("no valid lattice-listwise fusion batches could be extracted")
    for step in range(fusion_steps):
        crf_scores, fwd_logprobs, rev_logprobs, lengths, gold_idx = fusion_batches[step % len(fusion_batches)]
        loss = fusion_loss(crf_scores, fwd_logprobs, rev_logprobs, lengths, gold_idx, fusion)
        fusion_opt.zero_grad(set_to_none=True)
        loss.backward()
        fusion_opt.step()
        fusion_losses.append(float(loss.detach().cpu()))
    metrics["stages"]["fusion"] = {
        "steps": len(fusion_losses),
        "initial_loss": fusion_losses[0] if fusion_losses else None,
        "final_loss": fusion_losses[-1] if fusion_losses else None,
    }

    standard_path = out_dir / "kotoha-standard.gguf"
    export_standard_gguf(lite, fwd, rev, fusion, tokenizer, standard_path)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
    source_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    dag_path = run_kotoha_dag(rows, remote_root / "train_dags.jsonl")
    out_dir = remote_root / "out"
    metrics = train_scratch_pipeline(dag_path, out_dir, preset, stage)
    metrics["harvest"] = {
        "dataset": DATASET_REPO,
        "shards": shard_names,
        "rows": len(rows),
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
            "pkg-config", "libssl-dev", "unzip",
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
            f"cd {REMOTE_REPO} && /root/.cargo/bin/cargo build --release -p kotoha-cli",
            "git clone --depth 1 https://github.com/google/mozc /opt/mozc-src",
            "curl -L https://github.com/WorksApplications/SudachiDict/releases/download/v20260428/sudachi-dictionary-20260428-full.zip -o /tmp/sudachi.zip && unzip -q /tmp/sudachi.zip -d /opt/sudachi",
            f"mkdir -p {mozc_dir} && cp /opt/mozc-src/src/data/dictionary_oss/* {mozc_dir}/ && cp /opt/mozc-src/src/data/rules/boundary.def /opt/mozc-src/src/data/rules/segmenter.def {mozc_dir}/",
            f"test -f {mozc_dir}/id.def && test -f {mozc_dir}/connection_single_column.txt && {REMOTE_CLI} compile --mozc-dir {mozc_dir} --out {REMOTE_DICT}",
        )
    )
    _app = modal.App("kotoha-scratch-trainer", image=_image)

    def _remote_entry(payload: dict[str, Any]) -> Iterator[tuple[str, bytes]]:
        yield from run_remote_impl(payload)

    train_a100_80 = _app.function(
        gpu="A100-80GB", timeout=8 * 60 * 60, cpu=8, memory=65536,
        max_containers=1, is_generator=True,
    )(_remote_entry)
    train_a100_40 = _app.function(
        gpu="A100-40GB", timeout=8 * 60 * 60, cpu=8, memory=65536,
        max_containers=1, is_generator=True,
    )(_remote_entry)
    train_l40s = _app.function(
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
            "image": "debian-slim + rust/cargo + torch + numpy + httpx + zstandard",
            "crate_build": "cargo build --release -p kotoha-cli",
            "persistent_storage": "none",
            "artifact_stream": "remote_gen, 16 MiB chunks, sha256 manifest",
        },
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
