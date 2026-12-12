"""Train and serve a compact neural reranker for Mozc n-best candidates.

Run from the repository root with ``python -m ml.train.kotoha_nano``.  The
model is a weight-shared dual encoder: the left context and reading are
encoded once, every candidate surface is encoded in parallel, and a light
cross-attention interaction head produces one listwise logit per candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ml.bench.datasets import SUITES, load_suite
from ml.bench.eval_runner import file_sha256, suite_dataset_path
from ml.bench.metrics import aggregate_metrics
from ml.train.colab_train_kotoha_v2 import normalize_text
from ml.train.scratch_ranker import (
    ROOT,
    Lattice,
    LeakFilter,
    atomic_output,
    batched,
    benchmark_strings,
    compact,
    file_stamp,
    log,
    open_text,
    positive_int,
    read_jsonl,
    reading_key,
    score_prediction,
    source_rows,
)

NBEST = 32
MAX_CONTEXT_CHARS = 64
MAX_READING_CHARS = 96
MAX_SURFACE_CHARS = 96
MAX_CONTEXT_TOKENS = 192
MAX_READING_TOKENS = 192
MAX_SURFACE_TOKENS = 192
MAX_VOCAB = 8192
D_MODEL = 512
NHEAD = 8
CONTEXT_LAYERS = 6
CANDIDATE_LAYERS = 4
DIM_FEEDFORWARD = 1536
DROPOUT = 0.1
CACHE_VERSION = 1
CHECKPOINT_VERSION = 1

PAD, UNK, BOS, SEP, TARGET, EOS = range(6)
SPECIALS = ("<pad>", "<unk>", "<bos>", "<sep>", "<target>", "<eos>")
BYTE_TOKENS = tuple(f"<byte{index}>" for index in range(256))
BASE_TOKENS = (*SPECIALS, *BYTE_TOKENS)
DEFAULT_TRAIN_DATA = ROOT / "data" / "scratch" / "train_clean.jsonl"


def candidate_entries(
    values: Any, nbest: int = NBEST, *, parallel_costs: list[Any] | None = None
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Normalize a JSON candidate array into surfaces and lattice costs.

    The current ``kotoha-cli`` JSONL protocol emits plain strings.  This also
    accepts objects with ``surface``/``text`` and an optional numeric ``cost``
    so a future protocol or a prepared cache can carry real path costs.  When
    a cost is absent, the zero-based rank is expressed on the lattice-cost
    scale (``rank * 1000``), making ``-cost / 1000`` the usual rank prior.
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("expected a sequence of lattice candidates")
    surfaces: list[str] = []
    costs: list[float] = []
    seen: set[str] = set()
    for index, entry in enumerate(values):
        cost: float | None = None
        if isinstance(entry, str):
            surface = entry
        elif isinstance(entry, dict):
            raw_surface = entry.get("surface", entry.get("text"))
            if not isinstance(raw_surface, str):
                raise TypeError("candidate objects need a string surface or text field")
            surface = raw_surface
            raw_cost = entry.get("cost")
            if isinstance(raw_cost, (int, float)) and math.isfinite(float(raw_cost)):
                cost = float(raw_cost)
        else:
            raise TypeError("candidates must be strings or objects")
        if not surface or surface in seen:
            continue
        # Parallel costs refer to the original list, including skipped entries.
        if parallel_costs is not None and index < len(parallel_costs):
            cost = float(parallel_costs[index])
        seen.add(surface)
        output_rank = len(surfaces)
        surfaces.append(surface)
        costs.append(cost if cost is not None else 1000.0 * output_rank)
        if len(surfaces) >= nbest:
            break
    return tuple(surfaces), tuple(costs)


def candidate_list(values: Any, nbest: int = NBEST) -> tuple[str, ...]:
    return candidate_entries(values, nbest)[0]


@dataclass(frozen=True)
class Example:
    input: str
    output: Any
    left_context: str
    candidates: tuple[str, ...]
    costs: tuple[float, ...] = ()

    @property
    def split_key(self) -> str:
        return compact(self.input) or reading_key(self.input)

    @property
    def references(self) -> tuple[str, ...]:
        if isinstance(self.output, str):
            return (self.output,)
        if isinstance(self.output, Sequence):
            return tuple(str(text) for text in self.output)
        return (str(self.output),)

    @property
    def output_key(self) -> str:
        first = self.references[0] if self.references else ""
        return compact(first) or reading_key(first)

    @property
    def output_keys(self) -> frozenset[str]:
        return frozenset(compact(text) or reading_key(text) for text in self.references)

    def normalized_costs(self) -> tuple[float, ...]:
        if len(self.costs) >= len(self.candidates):
            return self.costs[: len(self.candidates)]
        return tuple(
            self.costs[index] if index < len(self.costs) else 1000.0 * index
            for index in range(len(self.candidates))
        )


def encodable(reading: str, candidates: Sequence[str]) -> bool:
    return (
        len(candidates) > 1
        and bool(reading_key(reading))
        and all(bool(normalize_text(candidate)) for candidate in candidates)
    )


@dataclass(frozen=True)
class Encoded:
    context: tuple[int, ...]
    candidates: tuple[tuple[int, ...], ...]
    costs: tuple[float, ...]

    @property
    def length(self) -> int:
        return len(self.context) + max(map(len, self.candidates), default=0)


class Vocabulary:
    """Character vocabulary with deterministic UTF-8 byte fallback pieces."""

    def __init__(self, tokens: Sequence[str]):
        self.tokens = tuple(tokens)
        self.ids = {token: index for index, token in enumerate(self.tokens)}
        self.byte_ids = tuple(self.ids.get(token, UNK) for token in BYTE_TOKENS)
        self.chars = self.tokens

    @classmethod
    def fit(cls, training: Iterable[Example]) -> Vocabulary:
        counts: Counter[str] = Counter()
        for row in training:
            counts.update(reading_key(row.input)[:MAX_READING_CHARS])
            counts.update(normalize_text(row.left_context)[-MAX_CONTEXT_CHARS:])
            for candidate in row.candidates:
                counts.update(normalize_text(candidate)[:MAX_SURFACE_CHARS])
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        capacity = MAX_VOCAB - len(BASE_TOKENS)
        chars = [char for char, count in ranked[:capacity] if count >= 2]
        return cls((*BASE_TOKENS, *chars))

    def pieces(self, text: str, limit: int) -> tuple[int, ...]:
        pieces: list[int] = []
        for char in text:
            index = self.ids.get(char)
            if index is not None and len(char) == 1:
                pieces.append(index)
            else:
                pieces.extend(self.byte_ids[byte] for byte in char.encode("utf-8"))
            if len(pieces) >= limit:
                return tuple(pieces[:limit])
        return tuple(pieces)

    def encode(
        self,
        reading: str,
        context: str,
        candidates: Sequence[str],
        costs: Sequence[float] = (),
    ) -> Encoded:
        context_text = normalize_text(context)[-MAX_CONTEXT_CHARS:]
        reading_text = reading_key(reading)[:MAX_READING_CHARS]
        context_tokens = (
            BOS,
            *self.pieces(context_text, MAX_CONTEXT_TOKENS),
            SEP,
            *self.pieces(reading_text, MAX_READING_TOKENS),
            TARGET,
        )
        target_tokens = tuple(
            (
                BOS,
                *self.pieces(normalize_text(candidate)[:MAX_SURFACE_CHARS], MAX_SURFACE_TOKENS),
                EOS,
            )
            for candidate in candidates
        )
        normalized_costs = tuple(
            float(costs[index]) if index < len(costs) else 1000.0 * index
            for index in range(len(candidates))
        )
        return Encoded(context_tokens, target_tokens, normalized_costs)


def padded_long(sequences: Sequence[Sequence[int]], device: torch.device) -> Tensor:
    if not sequences:
        return torch.empty((0, 1), dtype=torch.long, device=device)
    width = max(1, max(map(len, sequences)))
    return torch.tensor(
        [tuple(sequence) + (PAD,) * (width - len(sequence)) for sequence in sequences],
        dtype=torch.long,
        device=device,
    )


@dataclass
class Batch:
    context: Tensor
    candidates: Tensor
    owners: Tensor
    slots: Tensor
    costs: Tensor
    nbest: int = NBEST

    @classmethod
    def pack(
        cls,
        rows: Sequence[Encoded],
        device: torch.device,
        nbest: int = NBEST,
    ) -> Batch:
        contexts = [row.context for row in rows]
        candidates: list[tuple[int, ...]] = []
        owners: list[int] = []
        slots: list[int] = []
        costs: list[float] = []
        for owner, row in enumerate(rows):
            for rank, target in enumerate(row.candidates[:nbest]):
                candidates.append(target)
                owners.append(owner)
                slots.append(owner * nbest + rank)
                costs.append(row.costs[rank] if rank < len(row.costs) else 1000.0 * rank)
        return cls(
            padded_long(contexts, device),
            padded_long(candidates, device),
            torch.tensor(owners, dtype=torch.long, device=device),
            torch.tensor(slots, dtype=torch.long, device=device),
            torch.tensor(costs, dtype=torch.float32, device=device),
            nbest,
        )

    def dense(self, scores: Tensor) -> Tensor:
        size = (self.context.shape[0], self.nbest)
        dense = scores.new_full((size[0] * size[1],), -torch.inf)
        if self.slots.numel():
            dense = dense.scatter(0, self.slots, scores)
        return dense.view(size)


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return (values * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)


def final_token(values: Tensor, mask: Tensor) -> Tensor:
    lengths = mask.long().sum(dim=1).clamp_min(1) - 1
    index = lengths.view(-1, 1, 1).expand(-1, 1, values.shape[-1])
    return values.gather(1, index).squeeze(1)


def sinusoidal(length: int, width: int, device: torch.device) -> Tensor:
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    divisors = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / width)
    )
    result = torch.zeros((1, length, width), device=device, dtype=torch.float32)
    result[0, :, 0::2] = torch.sin(positions * divisors)
    result[0, :, 1::2] = torch.cos(positions * divisors[: result[0, :, 1::2].shape[1]])
    return result


class KotohaNanoReranker(nn.Module):
    """Weight-shared dual-encoder reranker with a cross-attention head.

    With the default shape and the fixed 8192-piece embedding table this has
    approximately 21.7M parameters.  The candidate encoder reuses the first
    ``candidate_layers`` of the six-layer bidirectional trunk, which preserves
    the dual-encoder speed advantage without exceeding the parameter budget.
    """

    def __init__(
        self,
        vocab_size: int = MAX_VOCAB,
        d_model: int = D_MODEL,
        nhead: int = NHEAD,
        context_layers: int = CONTEXT_LAYERS,
        candidate_layers: int = CANDIDATE_LAYERS,
        dim_feedforward: int = DIM_FEEDFORWARD,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        if candidate_layers < 1 or candidate_layers > context_layers:
            raise ValueError("candidate_layers must be within 1..context_layers")
        self.config = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "nhead": nhead,
            "context_layers": context_layers,
            "candidate_layers": candidate_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
        }
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.segment = nn.Embedding(2, d_model)
        self.input_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model,
                nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(context_layers)
        )
        self.context_layers = context_layers
        self.candidate_layers = candidate_layers
        self.context_norm = nn.LayerNorm(d_model)
        self.candidate_norm = nn.LayerNorm(d_model)
        self.cross_attention = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.interaction_norm = nn.LayerNorm(5 * d_model)
        self.head = nn.Sequential(
            nn.Linear(5 * d_model, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        self.lattice_prior = nn.Parameter(torch.tensor(0.35))

    def embed(self, tokens: Tensor, segment: int) -> Tensor:
        if self.training:
            known = tokens >= len(BASE_TOKENS)
            drop = (torch.rand(tokens.shape, device=tokens.device) < 0.01) & known
            tokens = tokens.masked_fill(drop, UNK)
        positions = sinusoidal(tokens.shape[1], self.embedding.embedding_dim, tokens.device)
        kind = torch.full_like(tokens, segment)
        values = self.embedding(tokens) + self.segment(kind) + positions.to(self.embedding.weight.dtype)
        return self.input_dropout(values)

    def encode_tokens(self, tokens: Tensor, segment: int, layers: int, norm: nn.LayerNorm) -> Tensor:
        padding = tokens.eq(PAD)
        values = self.embed(tokens, segment)
        for layer in tuple(self.layers)[:layers]:
            values = layer(values, src_key_padding_mask=padding)
        return norm(values)

    def forward(self, batch: Batch) -> Tensor:
        candidate_count = batch.candidates.shape[0]
        if candidate_count == 0:
            return torch.empty((0,), dtype=torch.float32, device=batch.context.device)

        context_states = self.encode_tokens(
            batch.context, 0, self.context_layers, self.context_norm
        )
        candidate_states = self.encode_tokens(
            batch.candidates, 1, self.candidate_layers, self.candidate_norm
        )
        context_visible = batch.context.ne(PAD)
        candidate_visible = batch.candidates.ne(PAD)
        memory = context_states.index_select(0, batch.owners)
        memory_padding = batch.context.eq(PAD).index_select(0, batch.owners)
        crossed, _ = self.cross_attention(
            candidate_states,
            memory,
            memory,
            key_padding_mask=memory_padding,
            need_weights=False,
        )

        context_vector = final_token(context_states, context_visible).index_select(0, batch.owners)
        candidate_vector = final_token(candidate_states, candidate_visible)
        cross_vector = final_token(crossed, candidate_visible)
        cross_mean = masked_mean(crossed, candidate_visible)
        features = torch.cat(
            (
                candidate_vector,
                cross_vector,
                context_vector,
                candidate_vector * cross_mean,
                candidate_vector * context_vector,
            ),
            dim=1,
        )
        neural = self.head(self.interaction_norm(features)).squeeze(-1).float()
        prior = self.lattice_prior.float() * (-batch.costs.float() / 1000.0)
        return neural + prior


def positive_mask(row: Example) -> tuple[bool, ...]:
    """Mark the lowest-cost exact match for every valid oracle reference."""
    positive = [False] * len(row.candidates)
    costs = row.normalized_costs()
    references = {normalize_text(text) for text in row.references if normalize_text(text)}
    for reference in references:
        matches = [
            index
            for index, candidate in enumerate(row.candidates)
            if normalize_text(candidate) == reference
        ]
        if matches:
            best = min(matches, key=lambda index: (costs[index], index))
            positive[best] = True
    return tuple(positive)


def training_positives(row: Example) -> tuple[bool, ...]:
    return positive_mask(row)


def list_loss(logits: Tensor, positives: Tensor) -> Tensor:
    if positives.shape[1] > logits.shape[1]:
        raise ValueError("positive mask cannot be wider than the candidate logits")
    if positives.shape[1] < logits.shape[1]:
        padding = torch.zeros(
            (positives.shape[0], logits.shape[1] - positives.shape[1]),
            dtype=torch.bool,
            device=positives.device,
        )
        positives = torch.cat((positives, padding), dim=1)
    log_z = torch.logsumexp(logits, dim=1)
    log_positives = torch.logsumexp(logits.masked_fill(~positives, -torch.inf), dim=1)
    return (log_z - log_positives).mean()


def prepared_example(row: Any, path: Path, line_number: int, nbest: int) -> Example:
    try:
        if not isinstance(row, dict):
            raise TypeError("expected an object")
        reading = row["input"]
        if not isinstance(reading, str) or not reading.strip():
            raise TypeError("input must be a nonempty string")
        raw_output = row["output"]
        if isinstance(raw_output, str):
            output: Any = raw_output.strip()
        elif isinstance(raw_output, list) and all(isinstance(text, str) for text in raw_output):
            output = [text.strip() for text in raw_output if text.strip()]
        else:
            raise TypeError("output must be a nonempty string or a list of strings")
        if not output:
            raise TypeError("output must be a nonempty string or a list of strings")
        context = row.get("left_context", "")
        if not isinstance(context, str):
            raise TypeError("left_context must be a string")
        raw_costs = row.get("costs")
        if raw_costs is not None and (
            not isinstance(raw_costs, list)
            or len(raw_costs) != len(row["candidates"])
            or not all(
                isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(float(cost))
                for cost in raw_costs
            )
        ):
            raise TypeError("costs must be finite numbers matching the candidates")
        candidates, costs = candidate_entries(row["candidates"], nbest, parallel_costs=raw_costs)
        return Example(reading.strip(), output, context.strip(), candidates, costs)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        detail = str(exc).strip("'") or exc.__class__.__name__
        raise ValueError(f"{path}:{line_number}: malformed prepared row: {detail}") from exc


def load_prepared(path: Path, nbest: int, max_rows: int, banned: set[str]) -> list[Example]:
    filter_ = LeakFilter(banned)
    counts: Counter[str] = Counter()
    seen: set[tuple[str, str, str]] = set()
    examples: list[Example] = []
    with open_text(path.expanduser()) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: malformed prepared row: invalid JSON") from exc
            example = prepared_example(row, path, line_number, nbest)
            output_text = " ".join(example.output) if isinstance(example.output, list) else example.output
            if filter_.rejects(example.input, output_text, example.left_context):
                counts["blocked_source"] += 1
                continue
            if any(
                filter_.matches(candidate) or filter_.matches(example.left_context + candidate)
                for candidate in example.candidates
            ):
                counts["blocked_candidates"] += 1
                continue
            identity = (reading_key(example.input), normalize_text(output_text), normalize_text(example.left_context))
            if identity in seen:
                counts["duplicate"] += 1
                continue
            seen.add(identity)
            examples.append(example)
            counts["rows"] += 1
            if len(examples) >= max_rows:
                break
    log(event="prepared_data", path=str(path), **counts)
    return examples


def prepare(args: argparse.Namespace, banned: set[str]) -> list[Example]:
    prepared_data = getattr(args, "prepared_data", None)
    if prepared_data is not None:
        return load_prepared(prepared_data, args.nbest, args.max_rows, banned)

    paths = tuple(path.expanduser() for path in args.train_data)
    signature = [
        CACHE_VERSION,
        args.nbest,
        args.max_rows,
        [file_stamp(path) for path in paths],
        file_stamp(args.binary),
        file_stamp(args.dict),
        hashlib.sha256(json.dumps(sorted(banned), ensure_ascii=False).encode()).hexdigest(),
    ]
    key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:24]
    cache = (args.cache_dir or args.out_dir) / f"nano-prepared-{key}.jsonl.gz"
    cached = cache.is_file()
    if not cached:
        filter_ = LeakFilter(banned)
        counts: Counter[str] = Counter()
        seen: set[tuple[str, str, str]] = set()
        rows = source_rows(paths)
        with atomic_output(cache) as temporary, open_text(temporary, "wt") as handle, Lattice(
            args.binary, args.dict, nbest=args.nbest
        ) as lattice:
            try:
                for row in rows:
                    reading = str(row.get("input") or "").strip()
                    raw_output = row.get("output", row.get("expected_output"))
                    if isinstance(raw_output, list):
                        output: Any = [str(text).strip() for text in raw_output if str(text).strip()]
                    else:
                        output = str(raw_output or "").strip()
                    context = str(row.get("left_context") or row.get("context") or "").strip()
                    if not reading or not output:
                        counts["empty"] += 1
                        continue
                    output_text = " ".join(output) if isinstance(output, list) else output
                    if filter_.rejects(reading, output_text, context):
                        counts["blocked_source"] += 1
                        continue
                    identity = (reading_key(reading), normalize_text(output_text), normalize_text(context))
                    if identity in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(identity)
                    candidates, costs = candidate_entries(lattice.convert(reading, context), args.nbest)
                    counts["converted"] += 1
                    if any(
                        filter_.matches(candidate) or filter_.matches(context + candidate)
                        for candidate in candidates
                    ):
                        counts["blocked_candidates"] += 1
                    else:
                        record = {
                            "input": reading,
                            "output": output,
                            "left_context": context,
                            "candidates": candidates,
                            "costs": costs,
                        }
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if counts["converted"] % 5000 == 0:
                        log(event="nano_preparing", **counts)
                    if counts["converted"] >= args.max_rows:
                        break
            finally:
                rows.close()
        log(event="nano_prepared", **counts)

    examples = []
    with open_text(cache) as handle:
        for line_number, row in enumerate(read_jsonl(handle), 1):
            examples.append(prepared_example(row, cache, line_number, args.nbest))
    log(event="cache", path=str(cache), reused=cached, rows=len(examples))
    return examples


def split_examples(
    examples: Sequence[Example], seed: int, fraction: float
) -> tuple[list[Example], list[Example]]:
    keys = {example.split_key for example in examples}
    if len(keys) < 2:
        raise ValueError("training requires at least two distinct reading groups")
    ordered = sorted(
        keys,
        key=lambda key: hashlib.blake2b(f"{seed}\0{key}".encode(), digest_size=16).digest(),
    )
    n_val = max(1, min(len(ordered) - 1, round(fraction * len(ordered))))
    val_keys = set(ordered[:n_val])
    validation = [example for example in examples if example.split_key in val_keys]
    validation_outputs: set[str] = set()
    for example in validation:
        validation_outputs.update(example.output_keys)
    training = [
        example
        for example in examples
        if example.split_key not in val_keys and example.output_keys.isdisjoint(validation_outputs)
    ]
    return training, validation


def shuffled_batches(
    rows: list[tuple[Encoded, tuple[bool, ...]]], batch_size: int, rng: random.Random
) -> list[tuple[tuple[Encoded, tuple[bool, ...]], ...]]:
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    batches = []
    for chunk in batched(indices, 16 * batch_size):
        ordered = sorted(chunk, key=lambda index: rows[index][0].length)
        batches.extend(batched((rows[index] for index in ordered), batch_size))
    rng.shuffle(batches)
    return batches


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def validate(
    model: nn.Module,
    vocab: Vocabulary,
    rows: Sequence[Example],
    device: torch.device,
    batch_size: int,
    nbest: int = NBEST,
) -> dict[str, Any]:
    model.eval()
    lattice_hits = sum(
        bool(row.candidates) and normalize_text(row.candidates[0]) in {normalize_text(text) for text in row.references}
        for row in rows
    )
    oracle_hits = sum(bool(any(positive_mask(row))) for row in rows)
    eligible = [row for row in rows if row.candidates]
    eligible.sort(key=lambda row: len(row.left_context[-MAX_CONTEXT_CHARS:]) + max(map(len, row.candidates)))
    hits = 0
    loss_sum = 0.0
    loss_count = 0
    for chunk in batched(eligible, batch_size):
        batch = Batch.pack(
            [vocab.encode(row.input, row.left_context, row.candidates, row.normalized_costs()) for row in chunk],
            device,
            nbest,
        )
        with autocast(device):
            scores = batch.dense(model(batch))
        exact = torch.tensor(
            [
                tuple(positive_mask(row)) + (False,) * max(0, nbest - len(row.candidates))
                for row in chunk
            ],
            dtype=torch.bool,
            device=device,
        )[:, :nbest]
        chosen = scores.argmax(dim=1)
        hits += exact.gather(1, chosen.unsqueeze(1)).sum().item()
        loss_rows = [index for index, row in enumerate(chunk) if any(positive_mask(row)) and len(row.candidates) > 1]
        if loss_rows:
            loss = list_loss(scores[loss_rows], exact[loss_rows])
            loss_sum += loss.item() * len(loss_rows)
            loss_count += len(loss_rows)
    count = len(rows)
    return {
        "count": count,
        "neural_rows": len(eligible),
        "lattice_acc_at_1": lattice_hits / count if count else 0.0,
        "oracle_acc_at_n": oracle_hits / count if count else 0.0,
        f"oracle_acc_at_{nbest}": oracle_hits / count if count else 0.0,
        "acc_at_1": hits / count if count else 0.0,
        "loss": loss_sum / loss_count if loss_count else None,
    }


def train(args: argparse.Namespace, device: torch.device) -> None:
    started = time.perf_counter()
    examples = prepare(args, benchmark_strings(args.banned, args.ajimee_path))
    training, validation = split_examples(examples, args.seed, args.val_fraction)
    supervised: list[tuple[Example, tuple[bool, ...]]] = []
    for row in training:
        positives = positive_mask(row)
        if encodable(row.input, row.candidates) and any(positives) and not all(positives):
            supervised.append((row, positives + (False,) * max(0, args.nbest - len(positives))))
    if not supervised:
        raise ValueError("no trainable lists with both a gold match and a Mozc negative")
    vocab = Vocabulary.fit(row for row, _ in supervised)
    encoded = [
        (vocab.encode(row.input, row.left_context, row.candidates, row.normalized_costs()), positives)
        for row, positives in supervised
    ]
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = KotohaNanoReranker().to(device)
    parameters = sum(weight.numel() for weight in model.parameters())
    log(
        event="train_start",
        device=str(device),
        parameters=parameters,
        vocab_size=len(vocab.tokens),
        embedding_vocab=MAX_VOCAB,
        train_rows=len(training),
        train_lists=len(encoded),
        validation_rows=len(validation),
        split_overlap_dropped=len(examples) - len(training) - len(validation),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr / 10
    )
    best: tuple[float, float] | None = None
    checkpoint = args.out_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for group in shuffled_batches(encoded, args.batch_size, rng):
            sequences, positive_lists = zip(*group)
            batch = Batch.pack(sequences, device, args.nbest)
            positives = torch.tensor(positive_lists, dtype=torch.bool, device=device)[:, : args.nbest]
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                scores = batch.dense(model(batch))
                loss = list_loss(scores, positives)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.detach() * len(group)
        schedule.step()
        metrics = validate(model, vocab, validation, device, args.batch_size, args.nbest)
        criterion = (
            metrics["acc_at_1"],
            -metrics["loss"] if metrics["loss"] is not None else -math.inf,
        )
        if best is None or criterion > best:
            best = criterion
            with atomic_output(checkpoint) as temporary:
                torch.save(
                    {
                        "version": CHECKPOINT_VERSION,
                        "state_dict": model.state_dict(),
                        "vocab": list(vocab.tokens),
                        "model_config": dict(model.config),
                        "nbest": args.nbest,
                        "epoch": epoch,
                        "validation": metrics,
                        "parameters": parameters,
                    },
                    temporary,
                )
            with atomic_output(args.out_dir / "vocab.json") as temporary:
                temporary.write_text(json.dumps(vocab.tokens, ensure_ascii=False) + "\n", encoding="utf-8")
        log(
            event="epoch",
            epoch=epoch,
            train_loss=loss_sum.item() / len(encoded),
            elapsed_s=round(time.perf_counter() - started, 2),
            **metrics,
        )
    log(event="saved", checkpoint=str(checkpoint), best_acc_at_1=best[0] if best else None)


class Predictor:
    def __init__(
        self,
        model: nn.Module,
        vocab: Vocabulary,
        device: torch.device,
        nbest: int = NBEST,
    ):
        self.model = model.eval()
        self.vocab = vocab
        self.device = device
        self.nbest = nbest

    @classmethod
    def load(
        cls,
        checkpoint: Path,
        device: torch.device,
        nbest: int | None = None,
    ) -> Predictor:
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["version"] != CHECKPOINT_VERSION:
            raise ValueError(f"unsupported checkpoint version: {data['version']}")
        vocab = Vocabulary(data["vocab"])
        state_dict = data["state_dict"]
        config = dict(data.get("model_config") or {})
        if not config:
            layer_indices = {
                int(key.split(".")[1])
                for key in state_dict
                if key.startswith("layers.") and key.split(".")[1].isdigit()
            }
            embedding_shape = state_dict["embedding.weight"].shape
            config = {
                "vocab_size": int(embedding_shape[0]),
                "d_model": int(embedding_shape[1]),
                "nhead": NHEAD,
                "context_layers": max(layer_indices) + 1 if layer_indices else CONTEXT_LAYERS,
                "candidate_layers": min(
                    CANDIDATE_LAYERS, max(layer_indices) + 1 if layer_indices else CONTEXT_LAYERS
                ),
                "dim_feedforward": int(state_dict["layers.0.linear1.weight"].shape[0])
                if "layers.0.linear1.weight" in state_dict
                else DIM_FEEDFORWARD,
                "dropout": DROPOUT,
            }
        config["vocab_size"] = max(int(config.get("vocab_size", MAX_VOCAB)), len(vocab.tokens))
        model = KotohaNanoReranker(**config)
        model.load_state_dict(data["state_dict"])
        return cls(model.to(device), vocab, device, nbest or int(data.get("nbest", NBEST)))

    @torch.inference_mode()
    def rerank_many(
        self,
        rows: Sequence[tuple[str, str, Sequence[str], Sequence[float]]],
    ) -> list[tuple[str, ...]]:
        if not rows:
            return []
        clipped = [
            (reading, context, tuple(candidates)[: self.nbest], tuple(costs))
            for reading, context, candidates, costs in rows
        ]
        if not any(candidates for _, _, candidates, _ in clipped):
            return [tuple(candidates) for _, _, candidates, _ in clipped]
        encoded = [
            self.vocab.encode(reading, context, candidates, costs)
            for reading, context, candidates, costs in clipped
        ]
        batch = Batch.pack(encoded, self.device, self.nbest)
        with autocast(self.device):
            dense = batch.dense(self.model(batch))
        output: list[tuple[str, ...]] = []
        for owner, (_, _, candidates, _) in enumerate(clipped):
            if not candidates:
                output.append(())
                continue
            scores = dense[owner, : len(candidates)]
            order = scores.argsort(descending=True, stable=True).tolist()
            output.append(tuple(candidates[index] for index in order))
        return output

    @torch.inference_mode()
    def rerank(
        self,
        reading: str,
        context: str,
        candidates: Sequence[str],
        costs: Sequence[float] = (),
    ) -> tuple[str, ...]:
        return self.rerank_many(((reading, context, candidates, costs),))[0]


def infer(args: argparse.Namespace, device: torch.device) -> None:
    predictor = Predictor.load(args.checkpoint, device, args.nbest)
    source = nullcontext(sys.stdin) if args.input == "-" else open_text(Path(args.input).expanduser())
    with ExitStack() as stack:
        handle = stack.enter_context(source)
        lattice = None
        for group in batched(read_jsonl(handle), args.batch_size):
            requests = []
            for row in group:
                reading = row["input"]
                context = row.get("context", row.get("left_context")) or ""
                if "candidates" in row:
                    raw_costs = row.get("costs", row.get("candidate_costs"))
                    candidates, costs = candidate_entries(
                        row["candidates"], args.nbest,
                        parallel_costs=raw_costs if isinstance(raw_costs, list) else None,
                    )
                else:
                    if lattice is None:
                        lattice = stack.enter_context(Lattice(args.binary, args.dict, nbest=args.nbest))
                    candidates = lattice.convert(reading, context)
                    costs = ()
                requests.append((reading, context, candidates, costs))
            ranked_rows = predictor.rerank_many(requests)
            for row, (reading, context, candidates, _), ranked in zip(group, requests, ranked_rows, strict=True):
                result = {
                    "output": ranked[0] if ranked else "",
                    "candidates": ranked,
                    "lattice_output": candidates[0] if candidates else "",
                }
                if "id" in row:
                    result["id"] = row["id"]
                print(json.dumps(result, ensure_ascii=False), flush=True)


def evaluate(args: argparse.Namespace, device: torch.device) -> None:
    started = time.perf_counter()
    predictor = Predictor.load(args.checkpoint, device, args.nbest)
    suites, rows = {}, []
    datasets = {}
    names = SUITES if args.suite == "all" else (args.suite,)
    with Lattice(args.binary, args.dict, nbest=args.nbest) as lattice:
        for _ in range(3):
            sample = lattice.convert("きょうはいいてんきです", "")
            predictor.rerank("きょうはいいてんきです", "", sample)
        for name in names:
            dataset_path = suite_dataset_path(name, args.ajimee_path).resolve()
            items = load_suite(name, ajimee_path=dataset_path, hard_path=dataset_path)
            if not items:
                raise ValueError(f"suite {name!r} produced no items")
            datasets[name] = {
                "path": str(dataset_path),
                "sha256": file_sha256(dataset_path),
                "items": len(items),
            }
            records = []
            for item in items:
                t0 = time.perf_counter()
                candidates = lattice.convert(item.input, item.context_text)
                lattice_ms = (time.perf_counter() - t0) * 1000
                ranked = predictor.rerank(item.input, item.context_text, candidates)
                full_ms = (time.perf_counter() - t0) * 1000
                prediction = ranked[0] if ranked else ""
                baseline = candidates[0] if candidates else ""
                records.append(
                    {
                        **item.to_dict(),
                        "prediction": prediction,
                        "lattice_prediction": baseline,
                        "lattice_candidates": candidates,
                        "oracle_hit": any(text in item.expected_output for text in candidates),
                        "lattice": score_prediction(baseline, item.expected_output, lattice_ms),
                        **score_prediction(prediction, item.expected_output, full_ms),
                    }
                )
            groups = {"overall": records}
            for record in records:
                groups.setdefault(record["subgroup"], []).append(record)
            summary = {}
            for subgroup, group in groups.items():
                metrics = aggregate_metrics(group)
                baseline = aggregate_metrics([record["lattice"] for record in group])
                oracle = sum(record["oracle_hit"] for record in group) / len(group)
                summary[subgroup] = {
                    **metrics,
                    "exact": sum(record["exact_match"] for record in group),
                    "lattice": baseline,
                    "oracle_acc_at_n": oracle,
                    f"oracle_acc_at_{args.nbest}": oracle,
                }
                rows.append({"suite": name, "subgroup": subgroup, **summary[subgroup]})
            suites[name] = {"overall": summary.pop("overall"), "subgroups": summary, "items": records}

    payload = {
        "config": {
            "backend": "kotoha_nano",
            "suite": args.suite,
            "device": str(device),
            "model": str(args.checkpoint),
            "nbest": args.nbest,
            "parameters": sum(weight.numel() for weight in predictor.model.parameters()),
            "send_metadata": False,
        },
        "datasets": datasets,
        "wall_s": time.perf_counter() - started,
        "suites": suites,
        "rows": rows,
    }
    if args.out:
        with atomic_output(args.out) as temporary:
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows if args.out else payload, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="prepare lattice lists and fit the reranker")
    inference = commands.add_parser("infer", help="rerank JSONL requests")
    evaluation = commands.add_parser("eval", help="score benchmark suites with the reranker")
    for command in (training, inference, evaluation):
        command.add_argument("--binary", type=Path, default=ROOT / "target/release/kotoha-cli")
        command.add_argument("--dict", type=Path, default=ROOT / "data/mozc.kdict")
        command.add_argument("--device", default="auto" if command is training else "cpu")
        command.add_argument("--threads", type=positive_int, default=4 if command is training else 1)
        command.add_argument("--nbest", type=positive_int, default=NBEST)
    training.add_argument(
        "--train-data",
        "--input",
        dest="train_data",
        type=Path,
        action="extend",
        nargs="+",
        help="JSONL/JSONL.gz conversion pairs; defaults to data/scratch/train_clean.jsonl",
    )
    training.add_argument("--out-dir", type=Path, required=True)
    training.add_argument(
        "--prepared-data",
        type=Path,
        help="train from an existing nano-prepared JSONL/JSONL.gz without source data or kotoha-cli",
    )
    training.add_argument("--cache-dir", type=Path, help="share prepared candidates across training runs")
    training.add_argument("--banned", type=Path, default=ROOT / "data/banned_strings.json")
    training.add_argument("--ajimee-path", type=Path, help="augment the required banned strings")
    training.add_argument("--max-rows", type=positive_int, default=50000)
    training.add_argument("--epochs", type=positive_int, default=5)
    training.add_argument("--batch-size", type=positive_int, default=8)
    training.add_argument("--seed", type=int, default=3407)
    training.add_argument("--val-fraction", type=float, default=0.05)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--weight-decay", type=float, default=0.01)
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--input", default="-", help="JSONL, JSONL.gz, or - for stdin")
    inference.add_argument("--batch-size", type=positive_int, default=8)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    evaluation.add_argument("--ajimee-path", type=Path)
    evaluation.add_argument("--out", type=Path, help="write a detailed benchmark JSON report")
    return result


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    if args.command == "train":
        if args.prepared_data is None:
            if args.train_data is None:
                args.train_data = [DEFAULT_TRAIN_DATA]
        elif args.train_data is not None or args.cache_dir is not None:
            cli.error("--prepared-data cannot be combined with --train-data or --cache-dir")
        if not (0 < args.val_fraction < 1 and 0 < args.lr < math.inf and args.weight_decay >= 0):
            cli.error("train requires 0 < --val-fraction < 1, positive finite --lr, and nonnegative --weight-decay")
    torch.set_num_threads(args.threads)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    {"train": train, "infer": infer, "eval": evaluate}[args.command](args, torch.device(device))


if __name__ == "__main__":
    main()
