"""Prompt construction for Zenz-family models.

Zenz v2/v3 models are raw completion models, not chat models. Their prompt
contract is a small set of private-use area sentinels:

``\uEE02``  begins the (already converted) preceding context
``\uEE00``  begins the katakana reading to convert
``\uEE01``  ends the input; generation starts here

So a context-conditioned request is ``CTX_BEGIN + context + INPUT_BEGIN +
reading + INPUT_END``, and a context-free request is just ``INPUT_BEGIN +
reading + INPUT_END``.
"""

from __future__ import annotations

from typing import Final, Sequence

__all__ = [
    "INPUT_BEGIN",
    "INPUT_END",
    "CONTEXT_BEGIN",
    "STOP_TOKENS",
    "build_prompt",
    "build_prompt_for_item",
    "n_predict_for",
]

INPUT_BEGIN: Final = "\uEE00"
INPUT_END: Final = "\uEE01"
CONTEXT_BEGIN: Final = "\uEE02"

STOP_TOKENS: Final[tuple[str, ...]] = (INPUT_BEGIN, INPUT_END, CONTEXT_BEGIN, "\n", "</s>")


def build_prompt(reading: str, context_text: str = "") -> str:
    """Build the zenz-v3 prompt for ``reading`` (katakana) with optional context."""
    if context_text:
        return f"{CONTEXT_BEGIN}{context_text}{INPUT_BEGIN}{reading}{INPUT_END}"
    return f"{INPUT_BEGIN}{reading}{INPUT_END}"


def build_prompt_for_item(item: object) -> str:
    """Build the prompt for a :class:`bench.datasets.BenchItem`-like object."""
    context_text = getattr(item, "context_text", "") or ""
    reading = getattr(item, "input", "") or ""
    return build_prompt(reading, context_text)


def n_predict_for(reading: str, floor: int = 32) -> int:
    """Token budget for one conversion: ``max(len(reading) * 2, 32)``."""
    return max(len(reading) * 2, floor)
