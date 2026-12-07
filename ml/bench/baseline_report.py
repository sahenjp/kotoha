"""Render baseline result JSONs as the markdown table used in BASELINES.md.

Usage::

    uv run python -m bench.baseline_report ml/results/baseline_*.json

Only model *file names* are printed, never absolute paths, so the generated
markdown can be committed without leaking local directory layout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .eval_runner import format_markdown_table

__all__ = ["run_label", "render", "main"]


def run_label(config: dict[str, Any]) -> str:
    """Human-readable label for one run, e.g. ``zenz-v3.2-small-Q5_K_M (Vulkan, ngl 99)``."""
    model = config.get("model_name") or config.get("binary") or "unknown"
    ngl = config.get("ngl")
    device = config.get("device")
    if ngl:
        hardware = f"{device or 'GPU'}, ngl {ngl}"
    else:
        hardware = f"CPU, {config.get('threads')} threads"
    return f"{model} ({hardware})"


def _ordered_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Rows in report order: overall first, then subgroups as recorded."""
    rows = list(result.get("rows", []))
    overall = [row for row in rows if row["subgroup"] == "overall"]
    others = [row for row in rows if row["subgroup"] != "overall"]
    return overall + others


def render(results: Sequence[dict[str, Any]], title: str) -> str:
    """Build the full markdown document body for a set of runs."""
    lines: list[str] = [f"## {title}", ""]
    for result in results:
        config = result.get("config", {})
        lines.append(f"### {run_label(config)}")
        lines.append("")
        meta = [
            f"backend `{config.get('backend')}`",
            f"ngl {config.get('ngl')}",
            f"threads {config.get('threads')}",
        ]
        if config.get("device"):
            meta.append(f"device `{config.get('device')}`")
        if config.get("warmup_rounds") is not None:
            meta.append(f"warmup {config.get('warmup_rounds')} conversions")
        if result.get("startup_ms") is not None:
            meta.append(f"server startup {result['startup_ms']:.0f} ms")
        if result.get("wall_s") is not None:
            meta.append(f"run wall {result['wall_s']:.1f} s")
        lines.append(" · ".join(meta))
        lines.append("")
        lines.append(format_markdown_table(_ordered_rows(result)))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render baseline JSON results as markdown")
    parser.add_argument("results", nargs="+", help="result JSON files")
    parser.add_argument("--title", default="Results")
    args = parser.parse_args(argv)
    payloads = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.results]
    sys.stdout.write(render(payloads, args.title))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
