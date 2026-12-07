"""Kotoha 3-Stage Training Data Pipeline.

Builds the training corpora for the Kotoha kana-kanji conversion model across
three curriculum stages:

Stage 1 -- Kana-kanji conversion
    Single-turn conversion with optional app domain, RAG hints and left
    context, plus synthetic mixed EN/JP injections (``ギットでコミットする``
    -> ``gitでコミットする``).

Stage 2 -- Document-ordered multi-turn conversion
    Multi-turn documents where previously converted text becomes left context.
    Includes curated *correction-retention* pairs (``カナエ`` -> ``佳苗`` then
    ``かなえさんに連絡`` -> ``佳苗さんに連絡``) and *negative-interference*
    pairs (``カナエ`` -> ``佳苗`` then ``ゆめをかなえる`` -> ``夢を叶える``).

Stage 3 -- Mozc hard-negative preference pairs
    Harvests REAL Mozc top-K misconversions via ``kotoha-cli convert --nbest
    K`` and emits ``{"prompt", "chosen", "rejected"}`` JSONL records for
    SimPO / DPO lattice hard-negative preference training.

Kotoha v1 prompt format::

    <app:{domain}><rag:{rag}><ctx>{left_ctx}<in>{reading}<out>{target}

The format is fully reversible via :func:`parse_kotoha_prompt`.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

__all__ = [
    "PROMPT_IN_TAG",
    "PROMPT_OUT_TAG",
    "KotohaPrompt",
    "format_kotoha_prompt",
    "parse_kotoha_prompt",
    "validate_prompt_budget",
    "trim_left_ctx",
    "enforce_stage3_budget",
    "build_stage1_record",
    "CODE_MIX_INJECTIONS",
    "build_stage1_code_mix_records",
    "build_stage2_history_records",
    "CORRECTION_RETENTION_EXAMPLES",
    "NEGATIVE_INTERFERENCE_EXAMPLES",
    "build_stage2_curated_examples",
    "harvest_mozc_hard_negatives",
    "kotoha_cli_converter",
    "write_jsonl",
    "read_jsonl",
]


# --------------------------------------------------------------------------
# Kotoha v1 prompt format
# --------------------------------------------------------------------------

PROMPT_IN_TAG = "<in>"
PROMPT_OUT_TAG = "<out>"


@dataclass(frozen=True)
class KotohaPrompt:
    """The structured fields of a Kotoha v1 prompt."""

    domain: str = "generic"
    rag: str = ""
    left_ctx: str = ""
    reading: str = ""
    target: str = ""

    def format(self) -> str:
        return format_kotoha_prompt(
            domain=self.domain, rag=self.rag, left_ctx=self.left_ctx,
            reading=self.reading, target=self.target,
        )


def format_kotoha_prompt(
    *,
    domain: str = "generic",
    rag: str = "",
    left_ctx: str = "",
    reading: str,
    target: str = "",
) -> str:
    """Render the Kotoha v1 prompt.

    ``<rag:...>`` is omitted entirely when ``rag`` is empty so that prompts
    stay minimal for context-free requests. ``target`` is appended after the
    ``<out>`` tag; for inference-time prompts leave it empty.
    """
    parts = [f"<app:{domain}>"]
    if rag:
        parts.append(f"<rag:{rag}>")
    parts.append(f"<ctx>{left_ctx}{PROMPT_IN_TAG}{reading}{PROMPT_OUT_TAG}")
    if target:
        parts.append(target)
    return "".join(parts)


_PROMPT_RE = re.compile(
    r"^<app:(?P<domain>[^>]*)>(?:<rag:(?P<rag>[^>]*)>)?"
    r"<ctx>(?P<left_ctx>.*?)<in>(?P<reading>.*?)<out>(?P<target>.*)$",
    re.DOTALL,
)


def parse_kotoha_prompt(prompt: str) -> KotohaPrompt:
    """Parse a Kotoha v1 prompt back into its fields.

    Raises ``ValueError`` for anything that is not a well-formed Kotoha v1
    prompt. Domain/rag values must not contain ``>`` (guaranteed by the
    grammar); the regex enforces this by construction.
    """
    match = _PROMPT_RE.match(prompt)
    if match is None:
        raise ValueError(f"not a valid Kotoha v1 prompt: {prompt!r}")
    return KotohaPrompt(
        domain=match.group("domain"),
        rag=match.group("rag") or "",
        left_ctx=match.group("left_ctx"),
        reading=match.group("reading"),
        target=match.group("target"),
    )


def _default_token_len(text: str) -> int:
    """Default token estimator.

    Japanese IME corpora are dominated by CJK characters that major
    tokenizers encode at roughly one token per character (and the Zenz-family
    character tokenizers exactly so), so character count is a conservative
    token-budget proxy that needs no tokenizer dependency. Pass a real
    ``token_len`` callable for exact budgets.
    """
    return len(text)


def trim_left_ctx(
    left_ctx: str,
    *,
    budget_tokens: int,
    prompt_overhead_tokens: int,
    token_len: Callable[[str], int] = _default_token_len,
) -> str:
    """Trim ``left_ctx`` from the LEFT so the whole prompt fits the budget.

    Keeps the most recent (rightmost) context, which is what matters for
    conversion. Trims on character boundaries that keep whole lines intact
    when the context is multi-line.
    """
    overhead = prompt_overhead_tokens + token_len(left_ctx)
    if overhead <= budget_tokens:
        return left_ctx
    # Binary search the SMALLEST trim point whose suffix still fits.
    fits = lambda mid: prompt_overhead_tokens + token_len(left_ctx[mid:]) <= budget_tokens
    lo, hi = 0, len(left_ctx)
    while lo < hi:
        mid = (lo + hi) // 2
        if fits(mid):
            hi = mid
        else:
            lo = mid + 1
    trimmed = left_ctx[lo:]
    # Re-align to a line boundary so history turns stay whole documents.
    if lo > 0 and "\n" in trimmed:
        trimmed = trimmed[trimmed.index("\n") + 1:]
    return trimmed


def validate_prompt_budget(
    prompt: str,
    *,
    budget_tokens: int,
    token_len: Callable[[str], int] = _default_token_len,
) -> bool:
    """Check that a formatted prompt fits within ``budget_tokens``."""
    return token_len(prompt) <= budget_tokens


def enforce_stage3_budget(
    prompt: str,
    *,
    budget_tokens: int,
    token_len: Callable[[str], int] = _default_token_len,
) -> str:
    """Trim ``left_ctx`` / ``rag`` from the LEFT until the prompt fits.

    Stage 3 records carry non-empty targets after ``<out>``, so the same
    budget discipline as Stage 1/2 applies: context is trimmed first, then
    the RAG hint, and ``ValueError`` is raised if the prompt still does not
    fit the budget.
    """
    parsed = parse_kotoha_prompt(prompt)
    overhead = token_len(
        f"<app:{parsed.domain}>{'<rag:' + parsed.rag + '>' if parsed.rag else ''}"
        f"<ctx>{PROMPT_IN_TAG}{parsed.reading}{PROMPT_OUT_TAG}"
    )
    ctx = trim_left_ctx(
        parsed.left_ctx, budget_tokens=budget_tokens,
        prompt_overhead_tokens=overhead, token_len=token_len,
    )
    trimmed = format_kotoha_prompt(
        domain=parsed.domain, rag=parsed.rag, left_ctx=ctx, reading=parsed.reading,
    )
    if validate_prompt_budget(trimmed, budget_tokens=budget_tokens, token_len=token_len):
        return trimmed
    # Context alone could not fit; trim the RAG hint from the left too. The
    # overhead must include the ``<rag:...>`` wrapper itself, not just the rag
    # payload, otherwise even an empty hint could not fit the budget.
    rag_overhead = token_len(
        f"<app:{parsed.domain}><rag:><ctx>{ctx}"
        f"{PROMPT_IN_TAG}{parsed.reading}{PROMPT_OUT_TAG}"
    )
    rag = trim_left_ctx(
        parsed.rag, budget_tokens=budget_tokens,
        prompt_overhead_tokens=rag_overhead, token_len=token_len,
    )
    trimmed = format_kotoha_prompt(
        domain=parsed.domain, rag=rag, left_ctx=ctx, reading=parsed.reading,
    )
    if not validate_prompt_budget(trimmed, budget_tokens=budget_tokens, token_len=token_len):
        raise ValueError(
            f"stage 3 prompt for reading {parsed.reading!r} exceeds token budget "
            f"{budget_tokens} even after trimming context/rag"
        )
    return trimmed


# --------------------------------------------------------------------------
# Stage 1: kana-kanji conversion (+ mixed EN/JP synthetic injection)
# --------------------------------------------------------------------------


def build_stage1_record(
    *,
    reading: str,
    target: str,
    domain: str = "generic",
    rag: str = "",
    left_ctx: str = "",
    budget_tokens: int = 512,
    token_len: Callable[[str], int] = _default_token_len,
) -> dict[str, Any]:
    """Build one Stage 1 SFT record with strict token-budget trimming.

    The returned record has ``prompt`` (formatted up to and including the
    ``<out>`` tag), ``completion`` (the gold conversion) and echoes the
    structured fields for debugging.
    """
    trimmed_ctx = trim_left_ctx(
        left_ctx, budget_tokens=budget_tokens,
        prompt_overhead_tokens=token_len(f"<app:{domain}>{'<rag:' + rag + '>' if rag else ''}<ctx><in>{reading}<out>"),
        token_len=token_len,
    )
    prompt = format_kotoha_prompt(
        domain=domain, rag=rag, left_ctx=trimmed_ctx, reading=reading,
    )
    if not validate_prompt_budget(prompt, budget_tokens=budget_tokens, token_len=token_len):
        raise ValueError(
            f"prompt for reading {reading!r} exceeds budget even after trimming"
        )
    return {
        "stage": 1,
        "prompt": prompt,
        "completion": target,
        "domain": domain,
        "rag": rag,
        "reading": reading,
        "left_ctx": trimmed_ctx,
    }


#: Synthetic mixed EN/JP injections: (katakana reading, ASCII-mixed target).
#: Realistic IME behaviour: the user types katakana readings of technical
#: loanwords and expects the English spelling preserved in output.
CODE_MIX_INJECTIONS: list[tuple[str, str]] = [
    ("ギットでコミットする", "gitでコミットする"),
    ("ラストでコンパイルする", "Rustでコンパイルする"),
    ("パイソンでスクリプトをかく", "Pythonでスクリプトを書く"),
    ("タイプスクリプトでリファクタする", "TypeScriptでリファクタする"),
    ("ジラでチケットをきる", "Jiraでチケットを切る"),
    ("エディタでディバッグする", "エディタでデバッグする"),
    ("ドッカーコンテナをたてる", "Dockerコンテナを立てる"),
    ("カレントディレクトリにもどる", "カレントディレクトリに戻る"),
    ("プルリクエストをなげる", "プルリクエストを投げる"),
    ("キューブフローのステータスをみる", "Kubernetesのステータスを見る"),
]


def build_stage1_code_mix_records(
    *,
    domain: str = "code",
    rag: str = "",
    budget_tokens: int = 512,
    token_len: Callable[[str], int] = _default_token_len,
    injections: Sequence[tuple[str, str]] = CODE_MIX_INJECTIONS,
) -> list[dict[str, Any]]:
    """Stage 1 records for the mixed EN/JP code-mixing capability."""
    return [
        build_stage1_record(
            reading=reading, target=target, domain=domain, rag=rag,
            budget_tokens=budget_tokens, token_len=token_len,
        )
        for reading, target in injections
    ]


# --------------------------------------------------------------------------
# Stage 2: document-ordered multi-turn conversion
# --------------------------------------------------------------------------


def build_stage2_history_records(
    *,
    history: Sequence[tuple[str, str]],
    followup_reading: str,
    followup_target: str,
    domain: str = "generic",
    rag: str = "",
    budget_tokens: int = 1024,
    token_len: Callable[[str], int] = _default_token_len,
    separator: str = "\n",
) -> list[dict[str, Any]]:
    """Build document-ordered multi-turn Stage 2 records.

    ``history`` is an ordered list of ``(reading, target)`` turns already
    converted in the same document. Each turn is emitted as its own record
    whose left context contains the concatenation of all *previous* gold
    targets, so the model learns to condition on the running document. The
    final record carries ``followup_reading`` / ``followup_target``.
    """
    records: list[dict[str, Any]] = []
    targets_so_far: list[str] = []
    turns: list[tuple[str, str]] = [tuple(turn) for turn in history]
    turns.append((followup_reading, followup_target))
    for i, (reading, target) in enumerate(turns):
        is_followup = i == len(turns) - 1
        records.append(
            build_stage1_record(
                reading=reading,
                target=target,
                domain=domain,
                rag=rag,
                left_ctx=separator.join(targets_so_far),
                budget_tokens=budget_tokens,
                token_len=token_len,
            )
        )
        records[-1]["stage"] = 2
        records[-1]["turn"] = i
        if is_followup:
            records[-1]["is_followup"] = True
        targets_so_far.append(target)
    return records


#: Curated correction-retention pairs: an earlier correction must be retained.
#: ``カナエ`` was corrected to ``佳苗`` (a person's name); a later generic
#: conversion of ``かなえさんに連絡`` MUST reuse ``佳苗``, not ``叶え``.
CORRECTION_RETENTION_EXAMPLES: list[dict[str, Any]] = [
    {
        "history": [("かなえ", "佳苗")],
        "followup_reading": "かなえさんにれんらくする",
        "followup_target": "佳苗さんに連絡する",
        "domain": "chat",
    },
    {
        "history": [("わたなべ", "渡邊")],
        "followup_reading": "わたなべさまへおれいもうしあげます",
        "followup_target": "渡邊様へお礼申し上げます",
        "domain": "mail",
    },
]

#: Curated negative-interference pairs: an earlier correction must NOT
#: override a later generic homophone. ``カナエ`` -> ``佳苗`` in history must
#: not prevent ``ゆめをかなえる`` -> ``夢を叶える``; ``アライ`` -> ``荒井``
#: must not prevent ``ふくをあらい`` -> ``服を洗い``.
NEGATIVE_INTERFERENCE_EXAMPLES: list[dict[str, Any]] = [
    {
        "history": [("カナエ", "佳苗")],
        "followup_reading": "ゆめをかなえる",
        "followup_target": "夢を叶える",
        "domain": "generic",
    },
    {
        "history": [("アライ", "荒井")],
        "followup_reading": "ふくをあらい",
        "followup_target": "服を洗い",
        "domain": "generic",
    },
    {
        "history": [("きこう", "気孔")],
        "followup_reading": "きこうにはいぞんしない",
        "followup_target": "機構に依存しない",
        "domain": "generic",
    },
]

#: Clipboard / RAG-flavoured Stage 2 examples demonstrating ``<rag:...>``.
RAG_EXAMPLES: list[dict[str, Any]] = [
    {
        "history": [],
        "followup_reading": "かれにいっておいて",
        "followup_target": "彼に言っておいて",
        "domain": "chat",
        "rag": "clipboard:彼は営業部のリーダーです",
    },
    {
        "history": [("しつもんがあります", "質問があります")],
        "followup_reading": "このきじゅつのいみはなんですか",
        "followup_target": "この記述の意味は何ですか",
        "domain": "code",
        "rag": "clipboard:def fuse_lattice(entries):",
    },
]


def build_stage2_curated_examples(
    *,
    budget_tokens: int = 1024,
    token_len: Callable[[str], int] = _default_token_len,
) -> dict[str, list[dict[str, Any]]]:
    """Expand the curated Stage 2 suites into full record lists."""
    expanded: dict[str, list[dict[str, Any]]] = {
        "correction_retention": [],
        "negative_interference": [],
        "rag": [],
    }
    for example in CORRECTION_RETENTION_EXAMPLES:
        expanded["correction_retention"].extend(
            build_stage2_history_records(
                history=example["history"],
                followup_reading=example["followup_reading"],
                followup_target=example["followup_target"],
                domain=example["domain"],
                budget_tokens=budget_tokens,
                token_len=token_len,
            )
        )
    for example in NEGATIVE_INTERFERENCE_EXAMPLES:
        expanded["negative_interference"].extend(
            build_stage2_history_records(
                history=example["history"],
                followup_reading=example["followup_reading"],
                followup_target=example["followup_target"],
                domain=example["domain"],
                budget_tokens=budget_tokens,
                token_len=token_len,
            )
        )
    for example in RAG_EXAMPLES:
        expanded["rag"].extend(
            build_stage2_history_records(
                history=example["history"],
                followup_reading=example["followup_reading"],
                followup_target=example["followup_target"],
                domain=example["domain"],
                rag=example["rag"],
                budget_tokens=budget_tokens,
                token_len=token_len,
            )
        )
    return expanded


# --------------------------------------------------------------------------
# Stage 3: Mozc hard-negative preference harvesting
# --------------------------------------------------------------------------

#: Convert ``reading`` with at most ``nbest`` ranked candidates, best first.
ConvertFn = Callable[[str, int], list[str]]


def kotoha_cli_converter(
    dict_path: str | Path,
    cli_path: str | Path = "kotoha-cli",
    *,
    timeout_seconds: float = 30.0,
) -> ConvertFn:
    """Build a :data:`ConvertFn` backed by the real ``kotoha-cli`` binary.

    Invokes ``kotoha-cli convert --dict <DICT> --nbest K <reading>`` and
    parses the ranked tab-separated output lines
    (``rank\\ttext\\tcost=...\\tsegments=...``).
    """
    cli = str(cli_path)
    dictionary = str(dict_path)

    def convert(reading: str, nbest: int) -> list[str]:
        if nbest < 1:
            raise ValueError(f"nbest must be >= 1, got {nbest}")
        proc = subprocess.run(
            [cli, "convert", "--dict", dictionary, "--nbest", str(nbest), reading],
            capture_output=True, text=True, timeout=timeout_seconds,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"kotoha-cli failed for {reading!r}: {proc.stderr.strip()}")
        # ``--nbest 1`` prints the bare top conversion with no rank columns;
        # ``--nbest K`` (K > 1) prints ranked tab-separated lines
        # (``rank\ttext\tcost=...\tsegments=...``). Parse both.
        candidates: list[str] = []
        ranked = False
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            cols = line.split("\t")
            if len(cols) >= 2 and cols[0].isdigit():
                ranked = True
                candidates.append(cols[1])
            elif not ranked:
                candidates.append(line.strip())
        return list(dict.fromkeys(candidates))[:nbest]

    return convert


def harvest_mozc_hard_negatives(
    pairs: Iterable[tuple[str, str]],
    *,
    convert_fn: ConvertFn,
    nbest: int = 8,
    domain: str = "generic",
    rag: str = "",
    left_ctx: str = "",
    budget_tokens: int = 512,
    token_len: Callable[[str], int] = _default_token_len,
) -> list[dict[str, Any]]:
    """Harvest REAL Mozc misconversions as SimPO/DPO preference pairs.

    For each ``(reading, gold)`` pair, ask the converter for its top-K
    candidates and pick the highest-ranked candidate that differs from the
    gold target. If Mozc produces no alternative candidate at all the pair is
    skipped -- there is nothing to prefer against.
    """
    harvested: list[dict[str, Any]] = []
    for reading, gold in pairs:
        candidates = convert_fn(reading, nbest)
        rejected = next((c for c in candidates if c != gold), None)
        if rejected is None:
            continue
        prompt = enforce_stage3_budget(
            format_kotoha_prompt(
                domain=domain, rag=rag, left_ctx=left_ctx, reading=reading,
            ),
            budget_tokens=budget_tokens, token_len=token_len,
        )
        harvested.append({
            "stage": 3,
            "prompt": prompt,
            "chosen": gold,
            "rejected": rejected,
            "reading": reading,
            "mozc_candidates": candidates[:nbest],
        })
    return harvested


# --------------------------------------------------------------------------
# JSONL I/O
# --------------------------------------------------------------------------


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> int:
    """Write records as UTF-8 JSON Lines. Returns the record count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSON Lines file into a list of dicts (empty lines skipped)."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
