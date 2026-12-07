"""Exact scoring metrics for Japanese IME conversion benchmarks.

All functions are pure Python (no numpy needed) so the scores stay auditable and
reproducible. Character distance is a plain Levenshtein edit distance over
Unicode code points, which is the same measure AJIMEE-Bench's reference
``utils.py`` gets from ``Levenshtein.distance``.

A scored item is a mapping (or any object) with these fields:

``exact_match``   bool   prediction is one of the acceptable references
``edit_distance`` int    min edit distance over the references
``ref_len``       int    length of the reference that achieved that minimum
``latency_ms``    float  wall-clock conversion latency for the item
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

__all__ = [
    "char_edit_distance",
    "score_item",
    "item_cer",
    "aggregate_metrics",
    "percentile",
]


def char_edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between ``a`` and ``b`` in characters.

    Two-row dynamic programme, O(len(a) * len(b)) time and O(min) memory.
    Treated as substitutions/deletions/insertions all cost 1, matching the
    ``Levenshtein`` package behaviour used by the reference implementation.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Keep the row as short as possible.
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    current = [0] * (len(b) + 1)
    for i, ca in enumerate(a, start=1):
        current[0] = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current[j] = min(
                previous[j] + 1,  # deletion
                current[j - 1] + 1,  # insertion
                previous[j - 1] + cost,  # substitution
            )
        previous, current = current, previous
    return previous[len(b)]


def score_item(
    prediction: str, expected_outputs: Sequence[str]
) -> tuple[bool, int, int]:
    """Score one prediction against the acceptable references.

    Returns ``(exact_match, min_edit_dist, ref_len)`` where ``ref_len`` is the
    length of the reference that produced ``min_edit_dist``. Ties are broken by
    the reference listed first, so scores are deterministic.
    """
    references = [ref for ref in expected_outputs]
    if not references:
        raise ValueError("expected_outputs must contain at least one reference")
    exact_match = prediction in references
    best_distance: int | None = None
    best_ref_len = len(references[0])
    for ref in references:
        distance = char_edit_distance(prediction, ref)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_ref_len = len(ref)
    assert best_distance is not None
    return exact_match, best_distance, best_ref_len


def item_cer(edit_distance: int, ref_len: int) -> float:
    """Character error rate for a single item.

    Follows the reference definition (distance / reference length) and reports
    ``1.0`` for an empty reference, which is the pessimistic convention when a
    reference carries no characters to compare against.
    """
    if ref_len <= 0:
        return 1.0
    return edit_distance / ref_len


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile of ``values`` (``q`` in ``[0, 100]``)."""
    if not values:
        raise ValueError("percentile of empty sequence")
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be within [0, 100]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * (q / 100.0)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return float(ordered[lower]) + (ordered[upper] - ordered[lower]) * fraction


def _field(result: Mapping[str, Any] | Any, *names: str) -> Any:
    for name in names:
        if isinstance(result, Mapping) and name in result:
            return result[name]
        if not isinstance(result, Mapping) and hasattr(result, name):
            return getattr(result, name)
    raise KeyError(f"result is missing any of {names!r}")


def aggregate_metrics(results: Sequence[Mapping[str, Any] | Any]) -> dict[str, Any]:
    """Aggregate per-item scores into benchmark-level metrics.

    Returns ``acc_at_1``, ``cer``, ``count``, ``p50_ms``, ``p95_ms``,
    ``mean_ms`` and ``ms_per_char``. ``cer`` is micro-averaged (total edits over
    total reference characters), which avoids letting very short items dominate.
    ``ms_per_char`` is total latency over total reference characters for the
    same reason.

    An empty ``results`` sequence yields ``count = 0`` and ``None`` for every
    metric that cannot be computed.
    """
    count = len(results)
    if count == 0:
        return {
            "acc_at_1": None,
            "cer": None,
            "count": 0,
            "p50_ms": None,
            "p95_ms": None,
            "mean_ms": None,
            "ms_per_char": None,
        }

    exact = 0
    total_edits = 0
    total_ref_len = 0
    total_ms = 0.0
    latencies: list[float] = []

    for result in results:
        if bool(_field(result, "exact_match")):
            exact += 1
        total_edits += int(_field(result, "edit_distance", "min_edit_dist"))
        total_ref_len += int(_field(result, "ref_len"))
        latency = float(_field(result, "latency_ms", "ms"))
        total_ms += latency
        latencies.append(latency)

    return {
        "acc_at_1": exact / count,
        "cer": (total_edits / total_ref_len) if total_ref_len > 0 else None,
        "count": count,
        "p50_ms": percentile(latencies, 50.0),
        "p95_ms": percentile(latencies, 95.0),
        "mean_ms": total_ms / count,
        "ms_per_char": (total_ms / total_ref_len) if total_ref_len > 0 else None,
    }
