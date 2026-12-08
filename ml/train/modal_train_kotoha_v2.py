"""Zero-Volume Modal A100/L4 wrapper for ``colab_train_kotoha_v2.py``.

This module is the Volume-FREE (no Modal persistent storage) Modal launcher
for the standalone v2 trainer: it ships ``colab_train_kotoha_v2.py`` inside
the container image, passes ``banned_strings.json`` (~88 KB) and
``stage3_hard_negatives.jsonl.gz`` (~1.9 MB) as in-memory ``bytes`` arguments
(no buckets, no mounts, no persistent storage of any kind), runs the full
3-stage curriculum on a Modal A100-40GB or L4, and streams the quantized GGUF
artifacts plus the metrics JSON back through ``.remote_gen()`` in 16 MB chunks.
The local side reassembles the stream and verifies every artifact's SHA-256
before writing it under ``--out-dir``.

The heavy lifting lives entirely inside ``colab_train_kotoha_v2.py``; this
wrapper only guarantees that:

* the Modal image pre-builds ``llama-quantize`` + ``llama-completion`` at
  ``/opt/llama.cpp`` (CPU, no curl) and exports ``LLAMA_CPP_DIR=/opt/llama.cpp``,
  so the GGUF export inside the run hits the "already built" fast path and
  costs zero wall-clock time,
* ``torch`` / ``transformers`` / ``accelerate`` / ``sentencepiece`` /
  ``gguf`` / ``httpx`` / ``mistral-common`` / ``protobuf`` are baked into the
  image layer, so container startup is a warm cache hit,
* two GPU flavours are available: ``train_a100`` (default, ``gpu="A100-40GB"``)
  and ``train_l4`` (``gpu="L4"``), both with ``timeout=7200`` (2 hours),
  ``cpu=8`` and ``memory=32768``.

Local usage::

    python ml/train/modal_train_kotoha_v2.py --preset v2_a100_6m
    python ml/train/modal_train_kotoha_v2.py --preset v2_smoke --gpu L4 \
        --max-minutes 30 --tag smoke-l4

    # Validate the plan without installing modal or touching the network:
    python ml/train/modal_train_kotoha_v2.py --preset v2_smoke --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

__all__ = [
    "LLAMA_CPP_DIR",
    "REMOTE_DIR",
    "REMOTE_SCRIPT",
    "SUPPORTED_GPUS",
    "DEFAULT_GPU",
    "CHUNK_SIZE",
    "normalize_gpu",
    "normalize_artifact_tag",
    "artifact_gguf_filename",
    "artifact_metrics_filename",
    "build_remote_argv",
    "file_sha256",
    "build_artifact_meta",
    "iter_file_chunks",
    "consume_artifact_stream",
    "run_remote_impl",
    "collect_artifacts",
    "build_parser",
    "main",
]

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

ML_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ML_ROOT.parent
LOCAL_SCRIPT = Path(__file__).resolve().parent / "colab_train_kotoha_v2.py"
DEFAULT_BANNED = REPO_ROOT / "data" / "banned_strings.json"
DEFAULT_STAGE3 = REPO_ROOT / "data" / "stage3_hard_negatives.jsonl.gz"
DEFAULT_OUT_DIR = str(REPO_ROOT / "data" / "models")

LLAMA_CPP_GIT = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_DIR = "/opt/llama.cpp"

#: In-container workspace; the two data files land next to the trainer copy.
REMOTE_DIR = "/tmp/kotoha_v2"
REMOTE_SCRIPT = "/opt/kotoha_v2/colab_train_kotoha_v2.py"

SUPPORTED_GPUS = ("A100-40GB", "L4")
DEFAULT_GPU = "A100-40GB"

#: Modal function resources shared by both GPU flavours.
MODAL_TIMEOUT = 7200  # 2 hours
MODAL_CPU = 8
MODAL_MEMORY = 32768  # MiB

#: Chunk size for the ``.remote_gen()`` artifact stream (16 MB).
CHUNK_SIZE = 16 * 1024 * 1024

#: Filename prefix hardcoded by ``colab_train_kotoha_v2.py``.
ARTIFACT_PREFIX = "kotoha-lfm2-350m"


def normalize_gpu(name: str) -> str:
    """Validate + canonicalize a ``--gpu`` value (case-insensitive)."""
    for supported in SUPPORTED_GPUS:
        if name.strip().upper() in (supported.upper(), supported.upper().split("-")[0]):
            return supported
    raise ValueError(
        f"unsupported gpu {name!r}; choose one of {', '.join(SUPPORTED_GPUS)}"
    )


# --------------------------------------------------------------------------
# Pure helpers (unit-tested offline, no modal import required)
# --------------------------------------------------------------------------


def normalize_artifact_tag(tag: str) -> str:
    """Strip the trainer's hardcoded artifact prefix when users include it.

    ``colab_train_kotoha_v2.py`` blindly writes
    ``kotoha-lfm2-350m-{tag}-Q4_K_M.gguf``. Passing ``--tag v2`` therefore
    produces the canonical ``kotoha-lfm2-350m-v2-Q4_K_M.gguf``, while passing
    ``--tag kotoha-lfm2-350m-v2`` would double the prefix. The wrapper
    canonicalizes the tag before forwarding it so both spellings produce the
    same non-double-prefixed artifacts.
    """
    normalized = tag.strip()
    prefix = f"{ARTIFACT_PREFIX}-"
    while normalized.startswith(prefix):
        normalized = normalized[len(prefix):]
    if not normalized:
        raise ValueError("artifact tag must not be empty")
    return normalized


def artifact_gguf_filename(tag: str, kind: str) -> str:
    """Canonical local/remote GGUF filename for ``Q4_K_M`` or ``Q8_0``."""
    return f"{ARTIFACT_PREFIX}-{normalize_artifact_tag(tag)}-{kind}.gguf"


def artifact_metrics_filename(tag: str) -> str:
    """Canonical local/remote metrics JSON filename."""
    return f"{ARTIFACT_PREFIX}-{normalize_artifact_tag(tag)}-metrics.json"


def build_remote_argv(
    *,
    preset: str,
    max_minutes: float,
    tag: str,
    stage1_eval_every: int | None = None,
    base_model: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build the CLI argv for the in-container ``colab_train_kotoha_v2.py`` run.

    Every path the trainer needs is pinned under ``REMOTE_DIR`` so the run is
    hermetic: data files land next to it via ``--content-dir`` and the out /
    work dirs never escape the ephemeral container filesystem.
    """
    argv = [
        "python3", REMOTE_SCRIPT,
        "--content-dir", REMOTE_DIR,
        "--out-dir", f"{REMOTE_DIR}/out",
        "--work-dir", f"{REMOTE_DIR}/work",
        "--preset", preset,
        "--max-minutes", str(max_minutes),
        "--tag", normalize_artifact_tag(tag),
    ]
    if stage1_eval_every is not None:
        argv += ["--stage1-eval-every", str(stage1_eval_every)]
    if base_model:
        argv += ["--base-model", base_model]
    argv += list(extra_args)
    return argv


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
    """Manifest frame: artifact names + SHA-256 + sizes + training metrics."""
    return json.dumps(
        {"files": files, "metrics": metrics}, ensure_ascii=False,
    ).encode("utf-8")


def iter_file_chunks(
    path: str | Path,
    tag: str,
    chunk_size: int = CHUNK_SIZE,
) -> Iterator[tuple[str, bytes]]:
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

    The stream starts with one ``("sha256", manifest_json_bytes)`` frame and
    then carries ``("q4", chunk_bytes)`` / ``("q8", chunk_bytes)`` frames.
    Artifact filenames come from the verified manifest; the metrics JSON is
    written to the canonical non-double-prefixed filename for ``tag``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] | None = None
    buffers: dict[str, bytearray] = {}
    for index, frame in enumerate(chunks):
        if not isinstance(frame, tuple) or len(frame) != 2:
            raise ValueError(f"stream frame {index}: expected (tag, bytes) tuple")
        kind, payload = frame
        if kind == "sha256":
            if meta is not None:
                raise ValueError("stream frame 0: duplicate sha256 manifest frame")
            meta = json.loads(payload.decode("utf-8"))
            continue
        if kind not in ("q4", "q8"):
            raise ValueError(f"stream frame {index}: unexpected tag {kind!r}")
        if meta is None:
            raise ValueError(f"stream frame {index}: {kind!r} arrived before sha256 manifest")
        buffers.setdefault(kind, bytearray()).extend(payload)
    if meta is None:
        raise ValueError("stream ended without a sha256 manifest frame")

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
        filename = Path(expected["filename"]).name
        path = out_dir / filename
        path.write_bytes(data)
        written[kind] = str(path)

    metrics = meta.get("metrics", {})
    metrics_path = out_dir / artifact_metrics_filename(tag)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return {"files": written, "metrics_path": str(metrics_path), "metrics": metrics}


def collect_artifacts(out_dir: str | Path, tag: str) -> Iterator[tuple[str, bytes]]:
    """Stream the trainer's output files as a sha256-manifest + chunk frames.

    The small metrics JSON travels inside the manifest, while the two GGUFs
    are streamed in ``CHUNK_SIZE`` byte frames. Missing GGUFs are omitted from
    the manifest (a nonzero trainer exit normally raises before this point).
    """
    out_dir = Path(out_dir)
    metrics_path = out_dir / artifact_metrics_filename(tag)
    trainer_metrics_path = out_dir / f"{ARTIFACT_PREFIX}-{tag}-metrics.json"
    if (
        not metrics_path.is_file()
        and trainer_metrics_path != metrics_path
        and trainer_metrics_path.is_file()
    ):
        metrics_path = trainer_metrics_path
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"trainer finished but wrote no metrics JSON at {metrics_path}"
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    files: dict[str, dict[str, Any]] = {}
    paths: dict[str, Path] = {}
    for kind, qtype in (("q4", "Q4_K_M"), ("q8", "Q8_0")):
        path = out_dir / artifact_gguf_filename(tag, qtype)
        trainer_path = out_dir / f"{ARTIFACT_PREFIX}-{tag}-{qtype}.gguf"
        if not path.is_file() and trainer_path != path and trainer_path.is_file():
            path = trainer_path
        if path.is_file():
            files[kind] = {
                "filename": artifact_gguf_filename(tag, qtype),
                "sha256": file_sha256(path),
                "size": path.stat().st_size,
            }
            paths[kind] = path

    yield ("sha256", build_artifact_meta(files, metrics))
    for kind in ("q4", "q8"):
        if kind in paths:
            yield from iter_file_chunks(paths[kind], kind)


# --------------------------------------------------------------------------
# Container-side implementation (also exercised locally by tests)
# --------------------------------------------------------------------------


def run_remote_impl(
    banned_bytes: bytes,
    stage3_bytes: bytes,
    argv: Sequence[str],
    *,
    remote_dir: str | Path = REMOTE_DIR,
) -> Iterator[tuple[str, bytes]]:
    """Write inputs, run the trainer subprocess, then stream artifacts home.

    stdout/stderr stream straight through to the container log in real time so
    the Modal web dashboard shows live training progress. A nonzero exit code
    raises ``RuntimeError`` instead of silently returning partial artifacts.
    """
    remote_dir = Path(remote_dir)
    remote_dir.mkdir(parents=True, exist_ok=True)
    (remote_dir / "banned_strings.json").write_bytes(banned_bytes)
    (remote_dir / "stage3_hard_negatives.jsonl.gz").write_bytes(stage3_bytes)

    argv = list(argv)
    if "--tag" in argv:
        tag_index = argv.index("--tag") + 1
        argv[tag_index] = normalize_artifact_tag(argv[tag_index])

    print(f"[kotoha-v2-modal] launching: {' '.join(argv)}", flush=True)
    process = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(
            f"colab_train_kotoha_v2.py exited with code {returncode}"
        )

    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else "v2"
    yield from collect_artifacts(remote_dir / "out", tag)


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
            "torch>=2.5", "transformers>=4.55", "accelerate", "sentencepiece",
            "gguf", "httpx", "mistral-common", "protobuf", "numpy",
        )
        .run_commands(
            f"git clone --depth 1 {LLAMA_CPP_GIT} {LLAMA_CPP_DIR}",
            f"cmake -S {LLAMA_CPP_DIR} -B {LLAMA_CPP_DIR}/build "
            "-DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -G Ninja",
            f'cmake --build {LLAMA_CPP_DIR}/build --target llama-quantize '
            'llama-completion -j"$(nproc)"',
        )
        .env({"LLAMA_CPP_DIR": LLAMA_CPP_DIR, "TOKENIZERS_PARALLELISM": "false"})
        .add_local_file(str(LOCAL_SCRIPT), REMOTE_SCRIPT, copy=True)
    )
    _app = modal.App("kotoha-lfm2-v2-trainer", image=_image)

    def _remote_entry(
        banned_bytes: bytes,
        stage3_bytes: bytes,
        argv: list[str],
    ) -> Iterator[tuple[str, bytes]]:
        yield from run_remote_impl(banned_bytes, stage3_bytes, argv)

    train_a100 = _app.function(
        gpu="A100-40GB", timeout=MODAL_TIMEOUT,
        cpu=MODAL_CPU, memory=MODAL_MEMORY, max_containers=1,
        is_generator=True,
    )(_remote_entry)

    train_l4 = _app.function(
        gpu="L4", timeout=MODAL_TIMEOUT,
        cpu=MODAL_CPU, memory=MODAL_MEMORY, max_containers=1,
        is_generator=True,
    )(_remote_entry)

    @_app.local_entrypoint()
    def modal_entrypoint(
        preset: str = "v2_a100_6m",
        max_minutes: float = 110.0,
        stage1_eval_every: int = 0,
        tag: str = "v2",
        gpu: str = DEFAULT_GPU,
        out_dir: str = DEFAULT_OUT_DIR,
        banned_path: str = str(DEFAULT_BANNED),
        hard_negatives: str = str(DEFAULT_STAGE3),
    ) -> None:
        """``modal run ml/train/modal_train_kotoha_v2.py`` entrypoint."""
        _execute_run(
            preset=preset,
            max_minutes=max_minutes,
            stage1_eval_every=stage1_eval_every or None,
            tag=tag,
            gpu=gpu,
            out_dir=out_dir,
            banned_path=banned_path,
            hard_negatives=hard_negatives,
        )


# --------------------------------------------------------------------------
# Local orchestration
# --------------------------------------------------------------------------


def _execute_run(
    *,
    preset: str,
    max_minutes: float,
    stage1_eval_every: int | None,
    tag: str,
    gpu: str,
    out_dir: str,
    banned_path: str,
    hard_negatives: str,
) -> dict[str, str]:  # pragma: no cover - requires modal + a live GPU
    """Shared driver for the argparse CLI and the modal local entrypoint."""
    gpu_name = normalize_gpu(gpu)
    banned_bytes = Path(banned_path).read_bytes()
    stage3_bytes = Path(hard_negatives).read_bytes()
    argv = build_remote_argv(
        preset=preset,
        max_minutes=max_minutes,
        tag=tag,
        stage1_eval_every=stage1_eval_every,
    )
    function = train_a100 if gpu_name == "A100-40GB" else train_l4
    with modal.enable_output(), _app.run():
        chunks = function.remote_gen(banned_bytes, stage3_bytes, argv)
        result = consume_artifact_stream(chunks, out_dir, tag)

    metrics = result["metrics"]
    written = dict(result["files"])
    written["metrics"] = result["metrics_path"]
    summary = {
        "written": written,
        "best_checkpoint": metrics.get("best_checkpoint"),
        "wall_minutes": metrics.get("wall_minutes"),
        "gpu": gpu_name,
        "sizes_mb": {
            kind: round(Path(path).stat().st_size / 1e6, 1)
            for kind, path in result["files"].items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-Volume Modal A100/L4 wrapper for colab_train_kotoha_v2.py",
    )
    parser.add_argument("--preset", default="v2_a100_6m",
                        help="trainer preset forwarded to colab_train_kotoha_v2.py")
    parser.add_argument("--max-minutes", type=float, default=110.0,
                        help="soft wall-clock budget inside the container (default 110)")
    parser.add_argument("--stage1-eval-every", type=int, default=None,
                        help="override the Stage 1 periodic dev-eval row interval")
    parser.add_argument("--tag", default="v2", help="artifact tag (default: v2)")
    parser.add_argument("--gpu", default=DEFAULT_GPU,
                        help=f"one of {', '.join(SUPPORTED_GPUS)} (default: {DEFAULT_GPU})")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--banned-path", default=str(DEFAULT_BANNED),
                        help="local banned_strings.json passed into the container as bytes")
    parser.add_argument("--hard-negatives", default=str(DEFAULT_STAGE3),
                        help="local stage3_hard_negatives.jsonl.gz passed in as bytes")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and exit without touching Modal")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        gpu_name = normalize_gpu(args.gpu)
        remote_tag = normalize_artifact_tag(args.tag)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    remote_argv = build_remote_argv(
        preset=args.preset,
        max_minutes=args.max_minutes,
        tag=args.tag,
        stage1_eval_every=args.stage1_eval_every,
    )
    plan = {
        "preset": args.preset,
        "tag": args.tag,
        "remote_tag": remote_tag,
        "gpu": gpu_name,
        "out_dir": args.out_dir,
        "max_minutes": args.max_minutes,
        "stage1_eval_every": args.stage1_eval_every,
        "modal": {
            "timeout": MODAL_TIMEOUT,
            "cpu": MODAL_CPU,
            "memory": MODAL_MEMORY,
            "llama_cpp_dir": LLAMA_CPP_DIR,
            "persistent_storage": "none (zero volumes, chunked .remote_gen() stream)",
        },
        "banned_path": args.banned_path,
        "hard_negatives": args.hard_negatives,
        "remote_argv": remote_argv[1:],  # drop the interpreter for readability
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

    for label, path in (("banned strings", args.banned_path),
                        ("stage 3 hard negatives", args.hard_negatives)):
        if not Path(path).is_file():
            print(f"error: {label} file not found: {path}", file=sys.stderr)
            return 2

    _execute_run(
        preset=args.preset,
        max_minutes=args.max_minutes,
        stage1_eval_every=args.stage1_eval_every,
        tag=args.tag,
        gpu=gpu_name,
        out_dir=args.out_dir,
        banned_path=args.banned_path,
        hard_negatives=args.hard_negatives,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
