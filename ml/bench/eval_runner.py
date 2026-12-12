"""Evaluation runner for the Kotoha benchmark suites.

Examples
--------
``uv run python -m bench.eval_runner --suite all --backend llama_zenz \\
    --model /path/to/zenz-v3.2-small-Q5_K_M.gguf --ngl 0 --threads 4 \\
    --ajimee-path /path/to/evaluation_items.json --out results/cpu_small.json``

``uv run python -m bench.eval_runner --suite all --backend kotoha_cli \\
    --binary ../target/release/kotoha-cli --extra-arg=--dict \\
    --extra-arg=../data/mozc.kdict --extra-arg=--model \\
    --extra-arg=../data/models/kotoha-ultra-310m-v1-s3-Q8_0.gguf \\
    --extra-arg=--mode --extra-arg=speculative --extra-arg=--ngl 0``

The runner loads one backend for the whole run (so model load happens once),
warms it up, scores every item, then prints an overall line plus a subgroup
breakdown (``ajimee_no_ctx`` / ``ajimee_with_ctx`` and one row per
kotoha_hard category) and optionally writes the same numbers to JSON.

The written JSON carries the provenance of the conversions that produced it:

``config``
    the backend the run actually used. For ``kotoha_cli`` this includes the
    binary, ``--extra-arg`` list, ``--send-metadata``, and effective mode,
    flagged ``cli-arg`` when the run passed it or ``cli-default`` when the
    Kotoha CLI default applied. Neural modes include the model and the
    effective ``--ngl`` / ``--threads`` with their sources. Lattice mode sets
    those neural fields to null. The runner's own ``--ngl`` / ``--threads`` /
    ``--device`` describe ``llama-server``.
``datasets``
    resolved path, SHA-256 and item count of every corpus file read.
``exact``
    the exact-match hit count behind ``acc_at_1``, per overall and subgroup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .backends import Backend, create_backend
from .datasets import HARD_SUITE_PATH, BenchItem, SUITES, load_suite, resolve_ajimee_path
from .metrics import aggregate_metrics, score_item

__all__ = [
    "run_suite",
    "run",
    "main",
    "format_markdown_table",
    "backend_provenance",
    "file_sha256",
    "suite_dataset_path",
]

METRIC_KEYS = ("acc_at_1", "cer", "count", "p50_ms", "p95_ms", "mean_ms", "ms_per_char")

#: ``kotoha-cli convert`` defaults, used when ``--extra-arg`` omits the flag.
KOTOHA_CLI_NGL_DEFAULT = 99
KOTOHA_CLI_THREADS_DEFAULT = 4


@dataclass
class SuiteRun:
    """Scored results for one suite."""

    name: str
    overall: dict[str, Any]
    subgroups: dict[str, dict[str, Any]]
    items: list[dict[str, Any]]


def _extra_flag_value(extra_args: Sequence[str], flag: str) -> str | None:
    """Value given for ``flag`` in ``--extra-arg``, as ``--flag v`` or ``--flag=v``.

    The trailing value wins when a flag is repeated, matching clap's behaviour
    in the Kotoha CLI. A flag with no following value is reported as absent.
    """
    value: str | None = None
    index = 0
    while index < len(extra_args):
        item = extra_args[index]
        if item == flag:
            if index + 1 >= len(extra_args):
                return None
            value = extra_args[index + 1]
            index += 2
            continue
        prefix = f"{flag}="
        if item.startswith(prefix):
            value = item[len(prefix):]
        index += 1
    return value


def _extra_int_flag(extra_args: Sequence[str], flag: str, default: int) -> tuple[int, str]:
    """Effective integer value of ``flag`` plus where it came from."""
    raw = _extra_flag_value(extra_args, flag)
    if raw is None:
        return default, "cli-default"
    try:
        return int(raw), "cli-arg"
    except ValueError as error:
        raise ValueError(f"{flag} needs an integer value, got {raw!r}") from error


def backend_provenance(args: argparse.Namespace) -> dict[str, Any]:
    """Report the configuration the selected backend actually ran with.

    ``llama_zenz`` answers through ``llama-server``, so the runner's own
    ``--model`` / ``--ngl`` / ``--threads`` / ``--device`` describe it directly.
    ``kotoha_cli`` spawns the Kotoha CLI, whose stage settings come from
    ``--extra-arg`` values or from that CLI's own defaults; the runner's
    ``llama-server`` settings must not be reported as if they applied.
    """
    if args.backend == "kotoha_cli":
        extra_args = list(args.extra_args or ())
        model = _extra_flag_value(extra_args, "--model")
        ngl, ngl_source = _extra_int_flag(extra_args, "--ngl", KOTOHA_CLI_NGL_DEFAULT)
        threads, threads_source = _extra_int_flag(
            extra_args, "--threads", KOTOHA_CLI_THREADS_DEFAULT
        )
        mode = _extra_flag_value(extra_args, "--mode")
        mode_source = "cli-arg" if mode is not None else "cli-default"
        if mode is None:
            mode = "speculative" if model else "lattice"
        if mode == "lattice":
            model = None
            ngl, ngl_source = None, None
            threads, threads_source = None, None
        return {
            "binary": str(args.binary) if args.binary else None,
            "model": model,
            "model_name": Path(model).name if model else None,
            "mode": mode,
            "mode_source": mode_source,
            "dict": _extra_flag_value(extra_args, "--dict"),
            "extra_args": extra_args,
            "send_metadata": bool(args.send_metadata),
            "ngl": ngl,
            "ngl_source": ngl_source,
            "threads": threads,
            "threads_source": threads_source,
            "device": None,
        }
    return {
        "model": str(args.model) if args.model else None,
        "model_name": Path(args.model).name if args.model else None,
        "ngl": args.ngl,
        "threads": args.threads,
        "device": args.device,
    }


def suite_dataset_path(suite: str, ajimee_path: str | Path | None = None) -> Path:
    """Corpus file behind ``suite``, using the loader's own resolution."""
    if suite == "ajimee":
        return resolve_ajimee_path(ajimee_path)
    return HARD_SUITE_PATH


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, read in chunks so large corpora stay cheap."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _aggregate_with_exact(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics plus the exact-match hit count behind ``acc_at_1``."""
    metrics = aggregate_metrics(rows)
    metrics["exact"] = sum(1 for row in rows if row["exact_match"])
    return metrics


def _score_items(items: Sequence[BenchItem], scores: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate overall, plus one aggregate per subgroup, in stable order."""
    overall = _aggregate_with_exact(scores)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item, score in zip(items, scores):
        grouped.setdefault(item.subgroup, []).append(score)
    subgroups = {name: _aggregate_with_exact(rows) for name, rows in grouped.items()}
    return {"overall": overall, "subgroups": subgroups}


def run_suite(backend: Backend, items: Sequence[BenchItem]) -> SuiteRun:
    """Convert and score every item of one suite."""
    scores: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for item in items:
        prediction = backend.predict(
            item.input,
            item.context_text,
            id=item.id,
            history=item.history,
            app_domain=item.app_domain,
        )
        exact, distance, ref_len = score_item(prediction.text, item.expected_output)
        score = {
            "exact_match": exact,
            "edit_distance": distance,
            "ref_len": ref_len,
            "latency_ms": prediction.latency_ms,
        }
        scores.append(score)
        records.append(
            {
                "id": item.id,
                "category": item.category,
                "subgroup": item.subgroup,
                "input": item.input,
                "context_text": item.context_text,
                "expected_output": list(item.expected_output),
                "prediction": prediction.text,
                **score,
            }
        )
    aggregated = _score_items(items, scores)
    return SuiteRun(
        name=items[0].suite if items else "empty",
        overall=aggregated["overall"],
        subgroups=aggregated["subgroups"],
        items=records,
    )


def _fmt(value: Any, digits: int) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def format_markdown_table(rows: Iterable[dict[str, Any]]) -> str:
    """Render result rows as a GitHub-flavoured markdown table."""
    header = (
        "| Suite | Subgroup | N | Acc@1 | CER | p50 ms | p95 ms | ms/char |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    body = []
    for row in rows:
        body.append(
            "| {suite} | {subgroup} | {count} | {acc} | {cer} | {p50} | {p95} | {msc} |".format(
                suite=row["suite"],
                subgroup=row["subgroup"],
                count=_fmt(row["count"], 0),
                acc=_fmt(row["acc_at_1"], 3),
                cer=_fmt(row["cer"], 4),
                p50=_fmt(row["p50_ms"], 1),
                p95=_fmt(row["p95_ms"], 1),
                msc=_fmt(row["ms_per_char"], 2),
            )
        )
    return header + "\n" + "\n".join(body)


def _flat_rows(runs: Sequence[SuiteRun]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        rows.append({"suite": run.name, "subgroup": "overall", **run.overall})
        for name, metrics in run.subgroups.items():
            rows.append({"suite": run.name, "subgroup": name, **metrics})
    return rows


def _print_report(runs: Sequence[SuiteRun], config: dict[str, Any]) -> None:
    print()
    print("=" * 78)
    if config["backend"] == "kotoha_cli":
        print(f"backend=kotoha_cli binary={config['binary']} "
              f"model={config['model_name'] or '-'} mode={config['mode']} "
              f"ngl={config['ngl']} threads={config['threads']}")
    else:
        print(f"backend={config['backend']} model={config['model_name']} "
              f"ngl={config['ngl']} threads={config['threads']}")
    print("=" * 78)
    header = f"{'suite':<12} {'subgroup':<22} {'n':>4} {'acc@1':>7} {'cer':>8} {'p50':>8} {'p95':>8} {'ms/ch':>7}"
    print(header)
    print("-" * len(header))
    for row in _flat_rows(runs):
        print(
            f"{row['suite']:<12} {row['subgroup']:<22} {_fmt(row['count'], 0):>4} "
            f"{_fmt(row['acc_at_1'], 3):>7} {_fmt(row['cer'], 4):>8} "
            f"{_fmt(row['p50_ms'], 1):>8} {_fmt(row['p95_ms'], 1):>8} "
            f"{_fmt(row['ms_per_char'], 2):>7}"
        )
    print()


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a full evaluation described by parsed CLI ``args``."""
    suites = list(SUITES) if args.suite == "all" else [args.suite]

    loaded: list[tuple[str, list[BenchItem]]] = []
    datasets: dict[str, dict[str, Any]] = {}
    for suite in suites:
        items = load_suite(suite, ajimee_path=args.ajimee_path)
        if args.limit is not None:
            items = items[: args.limit]
        if not items:
            raise RuntimeError(f"suite {suite!r} produced no items")
        dataset_path = suite_dataset_path(suite, args.ajimee_path)
        datasets[suite] = {
            "path": str(dataset_path),
            "sha256": file_sha256(dataset_path),
            "items": len(items),
        }
        loaded.append((suite, items))

    backend = create_backend(
        args.backend,
        model=args.model,
        ngl=args.ngl,
        threads=args.threads,
        device=args.device,
        binary=args.binary,
        send_metadata=args.send_metadata,
        extra_args=args.extra_args,
    )

    config = {
        "backend": args.backend,
        **backend_provenance(args),
        "suite": args.suite,
        "limit": args.limit,
        "warmup_rounds": args.warmup,
        "python": sys.version.split()[0],
    }

    started = time.perf_counter()
    runs: list[SuiteRun] = []
    startup_ms: float | None = None
    with backend as active:
        active.warmup(args.warmup)
        startup_ms = getattr(active, "startup_ms", None)
        for suite, items in loaded:
            print(f"[run] {suite}: {len(items)} items", file=sys.stderr, flush=True)
            runs.append(run_suite(active, items))
    wall_s = time.perf_counter() - started

    _print_report(runs, config)
    rows = _flat_rows(runs)
    if args.markdown:
        print(format_markdown_table(rows))
        print()

    payload = {
        "config": config,
        "datasets": datasets,
        "startup_ms": startup_ms,
        "wall_s": wall_s,
        "suites": {
            run.name: {
                "overall": run.overall,
                "subgroups": run.subgroups,
                "items": run.items,
            }
            for run in runs
        },
        "rows": rows,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[saved] {out_path}", file=sys.stderr)

    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench.eval_runner",
        description="Evaluate Japanese IME conversion accuracy and latency.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--suite", choices=[*SUITES, "all"], default="all",
                        help="benchmark suite to run")
    parser.add_argument("--backend", choices=["llama_zenz", "kotoha_cli"], default="llama_zenz",
                        help="conversion backend")
    parser.add_argument("--model", default=None, help="GGUF model path (llama_zenz)")
    parser.add_argument("--binary", default=None, help="Kotoha CLI binary (kotoha_cli)")
    parser.add_argument("--ngl", type=int, default=0, help="GPU layers offloaded")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for generation")
    parser.add_argument("--device", default=None, help="llama-server device selector, e.g. Vulkan0")
    parser.add_argument("--limit", type=int, default=None, help="cap items per suite")
    parser.add_argument("--warmup", type=int, default=5, help="untimed warmup conversions")
    parser.add_argument("--ajimee-path", default=None,
                        help="path to AJIMEE-Bench evaluation_items.json")
    parser.add_argument("--send-metadata", action="store_true",
                        help="send history/app_domain to the kotoha_cli backend")
    parser.add_argument("--extra-arg", action="append", default=[], dest="extra_args",
                        metavar="ARG",
                        help="extra argument for the kotoha_cli subprocess; repeatable")
    parser.add_argument("--out", default=None, help="write full results JSON here")
    parser.add_argument("--markdown", action="store_true", help="print a markdown result table")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.backend == "llama_zenz" and not args.model:
        print("error: --model is required for --backend llama_zenz", file=sys.stderr)
        return 2
    if args.backend == "kotoha_cli" and not args.binary:
        print("error: --binary is required for --backend kotoha_cli", file=sys.stderr)
        return 2
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
