"""Evaluation runner for the Kotoha benchmark suites.

Examples
--------
``uv run python -m bench.eval_runner --suite all --backend llama_zenz \\
    --model /path/to/zenz-v3.2-small-Q5_K_M.gguf --ngl 0 --threads 4 \\
    --ajimee-path /path/to/evaluation_items.json --out results/cpu_small.json``

``uv run python -m bench.eval_runner --suite all --backend kotoha_cli \\
    --binary ../target/release/kotoha-cli --extra-arg=--dict \\
    --extra-arg=/path/to/mozc.kdict``

The runner loads one backend for the whole run (so model load happens once),
warms it up, scores every item, then prints an overall line plus a subgroup
breakdown (``ajimee_no_ctx`` / ``ajimee_with_ctx`` and one row per
kotoha_hard category) and optionally writes the same numbers to JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .backends import Backend, create_backend
from .datasets import BenchItem, SUITES, load_suite
from .metrics import aggregate_metrics, score_item

__all__ = ["run_suite", "run", "main", "format_markdown_table"]

METRIC_KEYS = ("acc_at_1", "cer", "count", "p50_ms", "p95_ms", "mean_ms", "ms_per_char")


@dataclass
class SuiteRun:
    """Scored results for one suite."""

    name: str
    overall: dict[str, Any]
    subgroups: dict[str, dict[str, Any]]
    items: list[dict[str, Any]]


def _score_items(items: Sequence[BenchItem], scores: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate overall, plus one aggregate per subgroup, in stable order."""
    overall = aggregate_metrics(scores)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item, score in zip(items, scores):
        grouped.setdefault(item.subgroup, []).append(score)
    subgroups = {name: aggregate_metrics(rows) for name, rows in grouped.items()}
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
    for suite in suites:
        items = load_suite(suite, ajimee_path=args.ajimee_path)
        if args.limit is not None:
            items = items[: args.limit]
        if not items:
            raise RuntimeError(f"suite {suite!r} produced no items")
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
        "model": str(args.model) if args.model else None,
        "model_name": Path(args.model).name if args.model else (args.binary or ""),
        "ngl": args.ngl,
        "threads": args.threads,
        "device": args.device,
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
