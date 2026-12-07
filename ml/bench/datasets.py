"""Dataset loading for the Kotoha evaluation harness.

Two suites are supported:

``ajimee``
    The 200 official AJIMEE-Bench evaluation items. The corpus is not vendored
    into this repository (and must not be); point ``--ajimee-path`` at the
    ``evaluation_items.json`` file, or set ``AJIMEE_BENCH_PATH``, or place it at
    ``data/ajimee_bench/evaluation_items.json`` in the repo root.

``kotoha_hard``
    A 60-item hard suite committed at ``ml/datasets/kotoha_hard.json`` covering
    homophone disambiguation, code-mixed developer Japanese, user history
    retention and interference, and app-domain register.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    "BenchItem",
    "SUITES",
    "load_suite",
    "load_ajimee",
    "load_kotoha_hard",
    "resolve_ajimee_path",
]


ML_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ML_ROOT.parent
HARD_SUITE_PATH = ML_ROOT / "datasets" / "kotoha_hard.json"

SUITES = ("ajimee", "kotoha_hard")

CATEGORY_ORDER = (
    "homophone_context",
    "code_mix",
    "history_retention",
    "history_interference",
    "app_domain",
)


@dataclass(frozen=True)
class BenchItem:
    """One benchmark item, normalised across suites."""

    id: str
    context_text: str
    input: str
    expected_output: tuple[str, ...]
    suite: str
    category: str = ""
    history: tuple[dict[str, str], ...] = ()
    app_domain: str = "generic"
    subgroup: str = ""

    def __post_init__(self) -> None:
        if not self.expected_output:
            raise ValueError(f"{self.id}: expected_output must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "suite": self.suite,
            "category": self.category,
            "subgroup": self.subgroup,
            "context_text": self.context_text,
            "input": self.input,
            "expected_output": list(self.expected_output),
            "history": list(self.history),
            "app_domain": self.app_domain,
        }


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def resolve_ajimee_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Locate the AJIMEE-Bench items file.

    Order: explicit argument, ``AJIMEE_BENCH_PATH`` env var, repo-root
    ``data/ajimee_bench/evaluation_items.json``.
    """
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    env_path = os.environ.get("AJIMEE_BENCH_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.append(REPO_ROOT / "data" / "ajimee_bench" / "evaluation_items.json")

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        "AJIMEE-Bench items not found. Pass --ajimee-path or set AJIMEE_BENCH_PATH. "
        f"Tried: {tried}"
    )


def load_ajimee(path: str | os.PathLike[str] | None = None) -> list[BenchItem]:
    """Load the AJIMEE-Bench suite.

    Items are split into two subgroups that mirror how the benchmark is usually
    reported: ``ajimee_no_ctx`` for items with no preceding context and
    ``ajimee_with_ctx`` for items the reference solution conditions on.
    """
    raw = _read_json(resolve_ajimee_path(path))
    if not isinstance(raw, list):
        raise ValueError("AJIMEE-Bench items file must contain a JSON array")

    items: list[BenchItem] = []
    for entry in raw:
        context_text = str(entry.get("context_text") or "")
        expected = entry.get("expected_output") or []
        if isinstance(expected, str):
            expected = [expected]
        subgroup = "ajimee_with_ctx" if context_text else "ajimee_no_ctx"
        items.append(
            BenchItem(
                id=str(entry.get("index", len(items))),
                context_text=context_text,
                input=str(entry.get("input") or ""),
                expected_output=tuple(str(text) for text in expected),
                suite="ajimee",
                category="",
                history=(),
                app_domain="generic",
                subgroup=subgroup,
            )
        )
    return items


def load_kotoha_hard(path: str | os.PathLike[str] | None = None) -> list[BenchItem]:
    """Load the committed 60-item kotoha_hard suite (validating its schema)."""
    raw = _read_json(Path(path).expanduser() if path else HARD_SUITE_PATH)
    if not isinstance(raw, list):
        raise ValueError("kotoha_hard.json must contain a JSON array")

    items: list[BenchItem] = []
    seen: set[str] = set()
    for entry in raw:
        item_id = str(entry["id"])
        if item_id in seen:
            raise ValueError(f"duplicate kotoha_hard id: {item_id}")
        seen.add(item_id)
        category = str(entry["category"])
        if category not in CATEGORY_ORDER:
            raise ValueError(f"{item_id}: unknown category {category!r}")
        expected = entry.get("expected_output") or []
        if isinstance(expected, str):
            expected = [expected]
        items.append(
            BenchItem(
                id=item_id,
                context_text=str(entry.get("context_text") or ""),
                input=str(entry.get("input") or ""),
                expected_output=tuple(str(text) for text in expected),
                suite="kotoha_hard",
                category=category,
                history=tuple(
                    {"reading": str(pair["reading"]), "surface": str(pair["surface"])}
                    for pair in entry.get("history") or []
                ),
                app_domain=str(entry.get("app_domain") or "generic"),
                subgroup=category,
            )
        )
    return items


def load_suite(
    name: str,
    *,
    ajimee_path: str | os.PathLike[str] | None = None,
    hard_path: str | os.PathLike[str] | None = None,
) -> list[BenchItem]:
    """Load one suite by name, or every suite when ``name == "all"``."""
    loaders = {
        "ajimee": lambda: load_ajimee(ajimee_path),
        "kotoha_hard": lambda: load_kotoha_hard(hard_path),
    }
    if name == "all":
        items: list[BenchItem] = []
        for suite in SUITES:
            items.extend(loaders[suite]())
        return items
    try:
        return loaders[name]()
    except KeyError as error:
        raise ValueError(f"unknown suite {name!r}; choose from {SUITES + ('all',)}") from error
