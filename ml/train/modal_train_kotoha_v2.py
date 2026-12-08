"""Zero-Volume Modal A100/L4 wrapper for ``colab_train_kotoha_v2.py``.

This module is the Volume-FREE (no Modal persistent storage) Modal launcher
for the standalone v2 trainer: it ships ``colab_train_kotoha_v2.py`` inside
the container image, passes ``banned_strings.json`` (~88 KB) and
``stage3_hard_negatives.jsonl.gz`` (~1.9 MB) as in-memory ``bytes`` arguments
(no buckets, no mounts, no persistent storage of any kind), runs the full
3-stage curriculum on a Modal A100-40GB or L4, and returns the quantized
GGUF artifacts plus the metrics JSON directly as ``bytes`` in a plain dict,
which the local side writes to ``--out-dir``.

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
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    "LLAMA_CPP_DIR",
    "REMOTE_DIR",
    "REMOTE_SCRIPT",
    "SUPPORTED_GPUS",
    "DEFAULT_GPU",
    "normalize_gpu",
    "build_remote_argv",
    "run_remote_impl",
    "collect_artifacts",
    "write_artifacts",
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
        "--tag", tag,
    ]
    if stage1_eval_every is not None:
        argv += ["--stage1-eval-every", str(stage1_eval_every)]
    if base_model:
        argv += ["--base-model", base_model]
    argv += list(extra_args)
    return argv


def collect_artifacts(out_dir: str | Path, tag: str) -> dict[str, Any]:
    """Read the trainer's output files back into memory as ``bytes``.

    Returns the dict shape the Modal function ships home: ``metrics_json`` is
    required, the GGUFs are ``None`` when the run died before quantizing them
    (a nonzero exit still raises before this point in normal operation, so
    ``None`` mainly protects partial exports).
    """
    out_dir = Path(out_dir)
    metrics_path = out_dir / f"kotoha-lfm2-350m-{tag}-metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"trainer finished but wrote no metrics JSON at {metrics_path}"
        )
    artifacts: dict[str, Any] = {
        "tag": tag,
        "metrics_json": metrics_path.read_bytes(),
    }
    for key, kind in (("q4_gguf", "Q4_K_M"), ("q8_gguf", "Q8_0")):
        path = out_dir / f"kotoha-lfm2-350m-{tag}-{kind}.gguf"
        artifacts[key] = path.read_bytes() if path.is_file() else None
    return artifacts


def write_artifacts(result: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Local side: write the returned artifact dict to ``out_dir``.

    Writes ``kotoha-lfm2-350m-<tag>-Q4_K_M.gguf``,
    ``kotoha-lfm2-350m-<tag>-Q8_0.gguf`` (when present) and
    ``kotoha-lfm2-350m-<tag>-metrics.json``. Returns ``{kind: path}``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = result["tag"]
    written: dict[str, str] = {}
    for key, kind in (("q4_gguf", "Q4_K_M"), ("q8_gguf", "Q8_0")):
        payload = result.get(key)
        if payload:
            path = out_dir / f"kotoha-lfm2-350m-{tag}-{kind}.gguf"
            path.write_bytes(payload)
            written[kind] = str(path)
    metrics_payload = result.get("metrics_json")
    if metrics_payload:
        metrics_path = out_dir / f"kotoha-lfm2-350m-{tag}-metrics.json"
        metrics_path.write_bytes(metrics_payload)
        written["metrics"] = str(metrics_path)
    return written


# --------------------------------------------------------------------------
# Container-side implementation (also exercised locally by tests)
# --------------------------------------------------------------------------


def run_remote_impl(
    banned_bytes: bytes,
    stage3_bytes: bytes,
    argv: Sequence[str],
    *,
    remote_dir: str | Path = REMOTE_DIR,
) -> dict[str, Any]:
    """Write the data files, run the trainer as a subprocess, collect artifacts.

    stdout/stderr stream straight through to the container log in real time so
    the Modal web dashboard shows live training progress. A nonzero exit code
    raises ``RuntimeError`` instead of silently returning partial artifacts.
    """
    remote_dir = Path(remote_dir)
    remote_dir.mkdir(parents=True, exist_ok=True)
    (remote_dir / "banned_strings.json").write_bytes(banned_bytes)
    (remote_dir / "stage3_hard_negatives.jsonl.gz").write_bytes(stage3_bytes)

    print(f"[kotoha-v2-modal] launching: {' '.join(argv)}", flush=True)
    process = subprocess.Popen(
        list(argv),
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
    return collect_artifacts(remote_dir / "out", tag)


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
    ) -> dict[str, Any]:
        return run_remote_impl(banned_bytes, stage3_bytes, argv)

    train_a100 = _app.function(
        gpu="A100-40GB", timeout=MODAL_TIMEOUT,
        cpu=MODAL_CPU, memory=MODAL_MEMORY, max_containers=1,
    )(_remote_entry)

    train_l4 = _app.function(
        gpu="L4", timeout=MODAL_TIMEOUT,
        cpu=MODAL_CPU, memory=MODAL_MEMORY, max_containers=1,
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
        result = function.remote(banned_bytes, stage3_bytes, argv)
    written = write_artifacts(result, out_dir)

    metrics = json.loads(result["metrics_json"].decode("utf-8"))
    summary = {
        "written": written,
        "best_checkpoint": metrics.get("best_checkpoint"),
        "wall_minutes": metrics.get("wall_minutes"),
        "gpu": gpu_name,
        "sizes_mb": {
            key: round(len(result[key]) / 1e6, 1) if result.get(key) else None
            for key in ("q4_gguf", "q8_gguf")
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
        "gpu": gpu_name,
        "out_dir": args.out_dir,
        "max_minutes": args.max_minutes,
        "stage1_eval_every": args.stage1_eval_every,
        "modal": {
            "timeout": MODAL_TIMEOUT,
            "cpu": MODAL_CPU,
            "memory": MODAL_MEMORY,
            "llama_cpp_dir": LLAMA_CPP_DIR,
            "persistent_storage": "none (zero volumes, bytes in / bytes out)",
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
