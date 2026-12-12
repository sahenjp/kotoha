"""Train and serve a randomly initialized character reranker for Mozc n-best.

Run from the repository root with `python -m ml.train.scratch_ranker`.
Inference accepts JSONL objects with input, optional context, and optional
lattice-ordered candidates. Without candidates it uses a persistent Mozc CLI.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Iterator, Sequence, TypeVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ml.bench.datasets import SUITES, load_kotoha_hard, load_suite, resolve_ajimee_path
from ml.bench.eval_runner import file_sha256, suite_dataset_path
from ml.bench.metrics import aggregate_metrics, score_item
from ml.train.colab_train_kotoha_v2 import kata_to_hira, load_banned_strings, normalize_text

ROOT = Path(__file__).resolve().parents[2]
NBEST = 8
MAX_CONTEXT = 32
MAX_TARGET = 128
MAX_VOCAB = 8192
WIDTH = 64
PAD, UNK, BOS, BOUNDARY, EOS = range(5)
SPECIALS = ("<pad>", "<unk>", "<bos>", "<target>", "<eos>")
SHORT_MATCH = 8
NEAR_MATCH = 12
CACHE_VERSION = 2
CHECKPOINT_VERSION = 1
TRAIN_PRIOR = 1.0
PRIOR_GRID = (None, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.0)
T = TypeVar("T")


def open_text(path: Path, mode: str = "rt"):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, mode, encoding="utf-8")


def read_jsonl(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line_number, line in enumerate(lines, 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL line {line_number}: expected an object")
            yield row


def batched(values: Iterable[T], size: int) -> Iterator[tuple[T, ...]]:
    iterator = iter(values)
    while batch := tuple(islice(iterator, size)):
        yield batch


def log(**fields: Any) -> None:
    print(json.dumps(fields, ensure_ascii=False), file=sys.stderr, flush=True)


def reading_key(text: str) -> str:
    return kata_to_hira(normalize_text(text))


def alphanumeric(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def compact(text: str) -> str:
    return alphanumeric(reading_key(text).casefold())


class LeakFilter:
    """Match canonical strings, contained phrases, shared spans, and near duplicates."""

    def __init__(self, strings: Iterable[str]):
        self.exact = frozenset(key for text in strings if (key := reading_key(text).casefold()))
        keys = {key for text in self.exact if (key := alphanumeric(text))}
        self.fragments = {
            length: {
                key[start : start + length]
                for key in keys
                for start in range(len(key) - length + 1)
            }
            for length in range(SHORT_MATCH, NEAR_MATCH + 1)
        }
        self.windows = {
            length: {key for key in keys if len(key) == length}
            for length in range(SHORT_MATCH, NEAR_MATCH)
        }
        self.windows[NEAR_MATCH] = self.fragments[NEAR_MATCH]
        self.keys = keys
        self.prefixes: dict[tuple[int, str], list[str]] = defaultdict(list)
        self.suffixes: dict[tuple[int, str], list[str]] = defaultdict(list)
        for key in keys:
            size = len(key)
            if size >= NEAR_MATCH:
                mid = size // 2
                self.prefixes[size, key[:mid]].append(key)
                self.suffixes[size, key[mid:]].append(key)
        self.matches = lru_cache(maxsize=32768)(self.matches)

    def near_match(self, key: str) -> bool:
        # One edit leaves at least one half of the banned string anchored.
        for size in range(max(NEAR_MATCH, len(key) - 1), len(key) + 2):
            mid = size // 2
            prefixes = self.prefixes.get((size, key[:mid]), ())
            suffixes = self.suffixes.get((size, key[-(size - mid):]), ())
            if any(within_one_edit(key, text) for text in prefixes):
                return True
            if any(within_one_edit(key, text) for text in suffixes):
                return True
        return False

    def matches(self, text: str) -> bool:
        canonical = reading_key(text).casefold()
        if canonical in self.exact:
            return True
        key = alphanumeric(canonical)
        if len(key) < NEAR_MATCH and key in self.fragments.get(len(key), self.keys):
            return True
        return any(
            key[start : start + size] in phrases
            for size, phrases in self.windows.items()
            if phrases
            for start in range(len(key) - size + 1)
        ) or self.near_match(key)

    def rejects(self, reading: str, output: str, context: str) -> bool:
        return any(self.matches(text) for text in (
            reading, output, context, context + output, context + reading,
        ))


def within_one_edit(left: str, right: str) -> bool:
    if len(left) > len(right):
        left, right = right, left
    if len(right) - len(left) > 1:
        return False
    first_difference = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), len(left))
    if len(left) == len(right):
        return left[first_difference + 1:] == right[first_difference + 1:]
    return left[first_difference:] == right[first_difference + 1:]


def benchmark_strings(banned_path: Path, ajimee_path: Path | None) -> set[str]:
    strings = set(load_banned_strings(banned_path))
    for item in load_kotoha_hard():
        targets = (item.input, *item.expected_output)
        strings.update((item.context_text, *targets))
        strings.update(item.context_text + target for target in targets)
        for entry in item.history:
            strings.update((entry["reading"], entry["surface"]))
    if ajimee_path is None:
        try:
            ajimee_path = resolve_ajimee_path()
        except FileNotFoundError:
            # The required banned file already includes the official suites.
            return strings
    with ajimee_path.expanduser().open(encoding="utf-8") as handle:
        for item in json.load(handle):
            references = item.get("expected_output") or []
            if isinstance(references, str):
                references = [references]
            context = str(item.get("context_text") or "")
            targets = (str(item.get("input") or ""), *references)
            strings.update((context, str(item.get("original_text") or ""), *targets))
            strings.update(context + target for target in targets)
    return strings


def candidate_list(values: Any, nbest: int = NBEST) -> tuple[str, ...]:
    if not isinstance(values, list) or not all(isinstance(text, str) and text for text in values):
        raise ValueError("expected a list of nonempty lattice candidate strings")
    return tuple(dict.fromkeys(values))[:nbest]


class Lattice:
    """One Mozc subprocess, with a deadline on each JSONL response."""

    def __init__(self, binary: Path, dictionary: Path, nbest: int = NBEST):
        self.binary = binary.expanduser().resolve()
        self.dictionary = dictionary.expanduser().resolve()
        self.nbest = nbest

    def __enter__(self) -> Lattice:
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        self.process = subprocess.Popen(
            [str(self.binary), "convert", "--dict", str(self.dictionary),
             # kotoha-cli emits the candidates field only for nbest > 1.
             "--mode", "lattice", "--jsonl", "--nbest", str(max(2, self.nbest))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env,
        )
        self.reader = ThreadPoolExecutor(max_workers=1)
        return self

    def convert(self, reading: str, context: str) -> tuple[str, ...]:
        assert self.process.stdin is not None and self.process.stdout is not None
        request = json.dumps({"input": reading, "context": context}, ensure_ascii=False)
        self.process.stdin.write(request + "\n")
        self.process.stdin.flush()
        line = self.reader.submit(self.process.stdout.readline).result(timeout=30)
        if not line:
            raise RuntimeError("kotoha-cli ended before returning a JSONL response")
        result = json.loads(line)
        if result.get("error"):
            raise RuntimeError(f"kotoha-cli: {result['error']}")
        candidates = candidate_list(result.get("candidates"), self.nbest)
        if result.get("output") != (candidates[0] if candidates else ""):
            raise RuntimeError("kotoha-cli top-1 disagrees with its n-best list")
        return candidates

    def __exit__(self, *exc: Any) -> None:
        try:
            if self.process.stdin is not None:
                self.process.stdin.close()
            try:
                return_code = self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                return_code = self.process.wait()
            if return_code and exc[0] is None:
                raise RuntimeError(f"kotoha-cli exited with status {return_code}")
        finally:
            self.reader.shutdown()
            if self.process.stdout is not None:
                self.process.stdout.close()


@dataclass(frozen=True)
class Example:
    input: str
    output: str
    left_context: str
    candidates: tuple[str, ...]

    @property
    def split_key(self) -> str:
        return compact(self.input) or reading_key(self.input)

    @property
    def output_key(self) -> str:
        return compact(self.output) or reading_key(self.output)


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.stem}-", suffix=path.suffix, delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def file_stamp(path: Path) -> tuple[str, int, int, int]:
    path = path.expanduser().resolve(strict=True)
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def source_rows(paths: Sequence[Path]) -> Iterator[dict[str, Any]]:
    # Interleave shards so --max-rows doesn't only sample the first source.
    with ExitStack() as stack:
        readers = [read_jsonl(stack.enter_context(open_text(path))) for path in paths]
        while readers:
            active = []
            for reader in readers:
                row = next(reader, None)
                if row is not None:
                    yield row
                    active.append(reader)
            readers = active


def prepare(args: argparse.Namespace, banned: set[str]) -> list[Example]:
    paths = tuple(path.expanduser() for path in args.input)
    signature = [
        CACHE_VERSION, NBEST, SHORT_MATCH, NEAR_MATCH, args.max_rows,
        [file_stamp(path) for path in paths], file_stamp(args.binary), file_stamp(args.dict),
        hashlib.sha256(json.dumps(sorted(banned), ensure_ascii=False).encode()).hexdigest(),
    ]
    key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:24]
    cache = (args.cache_dir or args.out_dir) / f"prepared-{key}.jsonl.gz"
    cached = cache.is_file()
    if not cached:
        filter_ = LeakFilter(banned)
        counts: Counter[str] = Counter()
        seen: set[tuple[str, str, str]] = set()
        rows = source_rows(paths)
        with atomic_output(cache) as temporary, open_text(temporary, "wt") as handle, Lattice(
            args.binary, args.dict,
        ) as lattice:
            try:
                for row in rows:
                    reading = str(row.get("input") or "").strip()
                    output = str(row.get("output") or "").strip()
                    context = str(row.get("left_context") or "").strip()
                    if not reading or not output:
                        counts["empty"] += 1
                        continue
                    if filter_.rejects(reading, output, context):
                        counts["blocked_source"] += 1
                        continue
                    identity = (reading_key(reading), normalize_text(output), normalize_text(context))
                    if identity in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(identity)
                    candidates = lattice.convert(reading, context)
                    counts["converted"] += 1
                    if any(filter_.matches(candidate) or filter_.matches(context + candidate)
                           for candidate in candidates):
                        counts["blocked_candidates"] += 1
                    else:
                        record = {"input": reading, "output": output, "left_context": context,
                                  "candidates": candidates}
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if counts["converted"] % 5000 == 0:
                        log(event="preparing", **counts)
                    if counts["converted"] >= args.max_rows:
                        break
            finally:
                rows.close()
        log(event="prepared", **counts)

    with open_text(cache) as handle:
        examples = [
            Example(row["input"], row["output"], row["left_context"], candidate_list(row["candidates"]))
            for row in read_jsonl(handle)
        ]
    log(event="cache", path=str(cache), reused=cached, rows=len(examples))
    return examples


def split_examples(
    examples: Sequence[Example], seed: int, fraction: float,
) -> tuple[list[Example], list[Example]]:
    keys = {example.split_key for example in examples}
    if len(keys) < 2:
        raise ValueError("training requires at least two distinct reading groups")
    ordered = sorted(keys, key=lambda key: hashlib.blake2b(
        f"{seed}\0{key}".encode(), digest_size=16,
    ).digest())
    n_val = max(1, min(len(ordered) - 1, round(fraction * len(ordered))))
    val_keys = set(ordered[:n_val])
    valid = [example for example in examples if example.split_key in val_keys]
    val_outputs = {example.output_key for example in valid}
    train = [example for example in examples
             if example.split_key not in val_keys and example.output_key not in val_outputs]
    return train, valid


@dataclass(frozen=True)
class Encoded:
    reading: tuple[int, ...]
    prefix: tuple[int, ...]
    targets: tuple[tuple[int, ...], ...]

    @property
    def length(self) -> int:
        return len(self.prefix) + max(map(len, self.targets), default=0)


def encodable(reading: str, candidates: Sequence[str]) -> bool:
    return (len(candidates) > 1 and len(reading_key(reading)) <= MAX_TARGET
            and all(0 < len(normalize_text(text)) <= MAX_TARGET for text in candidates))


class Vocabulary:
    def __init__(self, chars: Sequence[str]):
        self.chars = tuple(chars)
        self.ids = {char: index for index, char in enumerate(chars)}

    @classmethod
    def fit(cls, training: Iterable[Example]) -> Vocabulary:
        counts: Counter[str] = Counter()
        for row in training:
            counts.update(reading_key(row.input))
            counts.update(normalize_text(row.left_context)[-MAX_CONTEXT:])
            for candidate in row.candidates:
                counts.update(normalize_text(candidate))
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        chars = [char for char, count in ranked[:MAX_VOCAB - len(SPECIALS)] if count >= 2]
        return cls((*SPECIALS, *chars))

    def tokens(self, text: str) -> tuple[int, ...]:
        return tuple(self.ids.get(char, UNK) for char in text)

    def encode(self, reading: str, context: str, candidates: Sequence[str]) -> Encoded:
        return Encoded(
            self.tokens(reading_key(reading)),
            (BOS, *self.tokens(normalize_text(context)[-MAX_CONTEXT:]), BOUNDARY),
            tuple((*self.tokens(normalize_text(text)), EOS) for text in candidates),
        )


@dataclass
class Batch:
    reading: Tensor
    text: Tensor
    starts: Tensor
    owners: Tensor
    slots: Tensor

    @classmethod
    def pack(cls, rows: Sequence[Encoded], device: torch.device) -> Batch:
        readings = [row.reading for row in rows]
        texts, starts, owners, slots = [], [], [], []
        for owner, row in enumerate(rows):
            for rank, target in enumerate(row.targets):
                texts.append(row.prefix + target)
                starts.append(len(row.prefix))
                owners.append(owner)
                slots.append(owner * NBEST + rank)

        def tensor(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        def padded(values):
            width = max(1, max(map(len, values)))
            return tensor([value + (PAD,) * (width - len(value)) for value in values])

        return cls(padded(readings), padded(texts), tensor(starts), tensor(owners), tensor(slots))

    def dense(self, scores: Tensor) -> Tensor:
        size = (self.reading.shape[0], NBEST)
        padded = scores.new_full((size[0] * size[1],), -torch.inf)
        return padded.scatter(0, self.slots, scores).view(size)


class ConvBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.1)

    def forward(self, values: Tensor, visible: Tensor) -> Tensor:
        update = F.gelu(self.conv(values.transpose(1, 2)).transpose(1, 2))
        return self.norm(values + self.dropout(update)) * visible.unsqueeze(-1)


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return (values * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)


class ScratchRanker(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, WIDTH, padding_idx=PAD)
        self.segment = nn.Embedding(2, WIDTH)
        self.blocks = nn.ModuleList(ConvBlock(WIDTH, dilation) for dilation in (1, 2, 4))
        self.attention = nn.Linear(WIDTH, 1)
        self.head = nn.Sequential(
            nn.Linear(4 * WIDTH, WIDTH), nn.GELU(), nn.Dropout(0.1), nn.Linear(WIDTH, 1),
        )

    def embed(self, tokens: Tensor) -> Tensor:
        if self.training:
            # Teach the unknown-character embedding using real character positions.
            drop = (torch.rand(tokens.shape, device=tokens.device) < 0.02) & (tokens >= len(SPECIALS))
            tokens = tokens.masked_fill(drop, UNK)
        return self.embedding(tokens)

    def forward(self, batch: Batch) -> Tensor:
        visible = batch.text.ne(PAD)
        position = torch.arange(batch.text.shape[1], device=batch.text.device)
        starts = batch.starts.unsqueeze(1)
        segments = position >= starts
        context_mask = (position > 0) & (position < starts - 1)
        target_mask = segments & visible & batch.text.ne(EOS)
        values = (self.embed(batch.text) + self.segment(segments.long())) * visible.unsqueeze(-1)
        for block in self.blocks:
            values = block(values, visible)

        context = masked_mean(values, context_mask)
        target = masked_mean(values, target_mask)
        attention = self.attention(values).squeeze(-1).float().masked_fill(~target_mask, -torch.inf)
        focus = (values * attention.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        reading = masked_mean(self.embed(batch.reading), batch.reading.ne(PAD))[batch.owners]
        features = torch.cat((target, focus, target * context, target * reading), dim=1)
        return self.head(features).squeeze(-1).float()


def rank_cost(device: torch.device) -> Tensor:
    return torch.arange(1, NBEST + 1, dtype=torch.float32, device=device).log()


def training_positives(row: Example) -> tuple[bool, ...]:
    output = normalize_text(row.output)
    return tuple(normalize_text(candidate) == output for candidate in row.candidates)


def list_loss(logits: Tensor, positives: Tensor) -> Tensor:
    log_z = torch.logsumexp(logits, dim=1)
    log_positives = torch.logsumexp(logits.masked_fill(~positives, -torch.inf), dim=1)
    return (log_z - log_positives).mean()


def shuffled_batches(
    rows: list[tuple[Encoded, tuple[bool, ...]]], batch_size: int, rng: random.Random,
) -> list[tuple[tuple[Encoded, tuple[bool, ...]], ...]]:
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    batches = []
    for chunk in batched(indices, 16 * batch_size):
        ordered = sorted(chunk, key=lambda index: rows[index][0].length)
        batches.extend(batched((rows[index] for index in ordered), batch_size))
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def validate(
    model: ScratchRanker, vocab: Vocabulary, rows: Sequence[Example],
    device: torch.device, batch_size: int,
) -> dict[str, Any]:
    model.eval()
    lattice_hits = sum(bool(row.candidates) and row.candidates[0] == row.output for row in rows)
    oracle_hits = sum(row.output in row.candidates for row in rows)
    eligible = [row for row in rows if encodable(row.input, row.candidates)]
    eligible.sort(key=lambda row: len(row.left_context[-MAX_CONTEXT:]) + max(map(len, row.candidates)))
    fixed_hits = lattice_hits - sum(row.candidates[0] == row.output for row in eligible)
    correct = {prior: fixed_hits for prior in PRIOR_GRID if prior is not None}
    cost = rank_cost(device)
    dev_loss = 0.0
    dev_loss_count = 0
    for chunk in batched(eligible, batch_size):
        batch = Batch.pack([vocab.encode(row.input, row.left_context, row.candidates) for row in chunk], device)
        scores = batch.dense(model(batch))
        exact = torch.tensor(
            [[text == row.output for text in row.candidates] + [False] * (NBEST - len(row.candidates))
             for row in chunk], device=device,
        )
        ranking = (scores.unsqueeze(0) - cost * scores.new_tensor(tuple(correct))[:, None, None])
        chosen = ranking.argmax(dim=-1).unsqueeze(-1)
        hits = exact.expand(len(correct), -1, -1).gather(2, chosen).sum(dim=(1, 2)).tolist()
        for prior, hit_count in zip(correct, hits):
            correct[prior] += hit_count
        loss_rows = [index for index, row in enumerate(chunk) if row.output in row.candidates]
        if loss_rows:
            dev_loss += len(loss_rows) * list_loss(
                scores[loss_rows] - TRAIN_PRIOR * cost, exact[loss_rows],
            ).item()
            dev_loss_count += len(loss_rows)

    best_prior = max(PRIOR_GRID, key=lambda prior: lattice_hits if prior is None else correct[prior])
    return {
        "count": len(rows),
        "neural_rows": len(eligible),
        "lattice_acc_at_1": lattice_hits / len(rows),
        "oracle_acc_at_8": oracle_hits / len(rows),
        "acc_at_1": (lattice_hits if best_prior is None else correct[best_prior]) / len(rows),
        "rank_prior": best_prior,
        "loss": dev_loss / dev_loss_count if dev_loss_count else None,
    }


def train(args: argparse.Namespace, device: torch.device) -> None:
    started = time.perf_counter()
    examples = prepare(args, benchmark_strings(args.banned, args.ajimee_path))
    training, validation = split_examples(examples, args.seed, args.val_fraction)
    supervised = []
    for row in training:
        if encodable(row.input, row.candidates):
            positives = training_positives(row)
            if any(positives) and not all(positives):
                supervised.append((row, positives + (False,) * (NBEST - len(positives))))
    if not supervised:
        raise ValueError("no trainable lists with both a gold match and a Mozc negative")
    vocab = Vocabulary.fit(row for row, _ in supervised)
    encoded = [(vocab.encode(row.input, row.left_context, row.candidates), positives)
               for row, positives in supervised]
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = ScratchRanker(len(vocab.chars)).to(device)
    parameters = sum(weight.numel() for weight in model.parameters())
    log(event="train_start", device=str(device), parameters=parameters, vocab_size=len(vocab.chars),
        train_rows=len(training), train_lists=len(encoded), validation_rows=len(validation),
        split_overlap_dropped=len(examples) - len(training) - len(validation))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr / 10,
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    cost = rank_cost(device)
    best: tuple[float, float] | None = None
    checkpoint = args.out_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for group in shuffled_batches(encoded, args.batch_size, rng):
            sequences, positive_lists = zip(*group)
            batch = Batch.pack(sequences, device)
            positives = torch.tensor(positive_lists, dtype=torch.bool, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                scores = batch.dense(model(batch)) - TRAIN_PRIOR * cost
                loss = list_loss(scores, positives)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(group)
        schedule.step()
        metrics = validate(model, vocab, validation, device, args.batch_size)
        criterion = (metrics["acc_at_1"], -metrics["loss"] if metrics["loss"] is not None else -math.inf)
        if best is None or criterion > best:
            best = criterion
            with atomic_output(checkpoint) as temporary:
                torch.save({
                    "version": CHECKPOINT_VERSION, "state_dict": model.state_dict(),
                    "vocab": list(vocab.chars), "rank_prior": metrics["rank_prior"],
                    "epoch": epoch, "validation": metrics, "parameters": parameters,
                }, temporary)
            with atomic_output(args.out_dir / "vocab.json") as temporary:
                temporary.write_text(json.dumps(vocab.chars, ensure_ascii=False) + "\n", encoding="utf-8")
        log(event="epoch", epoch=epoch, train_loss=loss_sum.item() / len(encoded),
            elapsed_s=round(time.perf_counter() - started, 2), **metrics)
    log(event="saved", checkpoint=str(checkpoint), best_acc_at_1=best[0])


class Predictor:
    def __init__(self, model: ScratchRanker, vocab: Vocabulary, prior: float | None, device: torch.device):
        self.model = model.eval()
        self.vocab = vocab
        self.prior = prior
        self.device = device
        self.cost = rank_cost(device)

    @classmethod
    def load(cls, checkpoint: Path, device: torch.device) -> Predictor:
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["version"] != CHECKPOINT_VERSION:
            raise ValueError(f"unsupported checkpoint version: {data['version']}")
        vocab = Vocabulary(data["vocab"])
        model = ScratchRanker(len(vocab.chars))
        model.load_state_dict(data["state_dict"])
        return cls(model.to(device), vocab, data["rank_prior"], device)

    @torch.inference_mode()
    def rerank(self, reading: str, context: str, candidates: Sequence[str]) -> tuple[str, ...]:
        if self.prior is None or not encodable(reading, candidates):
            return tuple(candidates)
        batch = Batch.pack([self.vocab.encode(reading, context, candidates)], self.device)
        scores = self.model(batch) - self.prior * self.cost[:len(candidates)]
        ranks = scores.argsort(descending=True, stable=True).tolist()
        return tuple(candidates[rank] for rank in ranks)


def infer(args: argparse.Namespace, device: torch.device) -> None:
    predictor = Predictor.load(args.checkpoint, device)
    with ExitStack() as stack:
        source = sys.stdin if args.input == "-" else stack.enter_context(open_text(Path(args.input)))
        lattice = None
        for row in read_jsonl(source):
            reading = row["input"]
            context = row.get("context", row.get("left_context")) or ""
            if "candidates" in row:
                candidates = candidate_list(row["candidates"])
            else:
                if lattice is None:
                    lattice = stack.enter_context(Lattice(args.binary, args.dict))
                candidates = lattice.convert(reading, context)
            ranked = predictor.rerank(reading, context, candidates)
            result = {"output": ranked[0] if ranked else "", "candidates": ranked,
                      "lattice_output": candidates[0] if candidates else ""}
            if "id" in row:
                result["id"] = row["id"]
            print(json.dumps(result, ensure_ascii=False), flush=True)


def score_prediction(
    prediction: str, references: Sequence[str], latency_ms: float,
) -> dict[str, Any]:
    exact, distance, ref_len = score_item(prediction, references)
    return {"exact_match": exact, "edit_distance": distance, "ref_len": ref_len,
            "latency_ms": latency_ms}


def evaluate(args: argparse.Namespace, device: torch.device) -> None:
    started = time.perf_counter()
    predictor = Predictor.load(args.checkpoint, device)
    suites, rows = {}, []
    datasets = {}
    names = SUITES if args.suite == "all" else (args.suite,)
    with Lattice(args.binary, args.dict) as lattice:
        for _ in range(3):
            sample = lattice.convert("きょうはいいてんきです", "")
            predictor.rerank("きょうはいいてんきです", "", sample)
        for name in names:
            dataset_path = suite_dataset_path(name, args.ajimee_path).resolve()
            items = load_suite(name, ajimee_path=dataset_path, hard_path=dataset_path)
            if not items:
                raise ValueError(f"suite {name!r} produced no items")
            datasets[name] = {
                "path": str(dataset_path), "sha256": file_sha256(dataset_path), "items": len(items),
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
                records.append({
                    **item.to_dict(), "prediction": prediction, "lattice_prediction": baseline,
                    "lattice_candidates": candidates,
                    "oracle_hit": any(text in item.expected_output for text in candidates),
                    "lattice": score_prediction(baseline, item.expected_output, lattice_ms),
                    **score_prediction(prediction, item.expected_output, full_ms),
                })
            groups = {"overall": records}
            for record in records:
                groups.setdefault(record["subgroup"], []).append(record)
            summary = {}
            for subgroup, group in groups.items():
                metrics = aggregate_metrics(group)
                baseline = aggregate_metrics([record["lattice"] for record in group])
                summary[subgroup] = {
                    **metrics, "lattice": baseline,
                    "oracle_acc_at_8": sum(record["oracle_hit"] for record in group) / len(group),
                }
                rows.append({"suite": name, "subgroup": subgroup, **summary[subgroup]})
            suites[name] = {"overall": summary.pop("overall"), "subgroups": summary, "items": records}

    payload = {
        "config": {
            "backend": "scratch_ranker", "suite": args.suite, "device": str(device),
            "model": str(args.checkpoint), "rank_prior": predictor.prior, "nbest": NBEST,
            "parameters": sum(weight.numel() for weight in predictor.model.parameters()),
            "send_metadata": False,
        },
        "datasets": datasets, "wall_s": time.perf_counter() - started, "suites": suites, "rows": rows,
    }
    if args.out:
        with atomic_output(args.out) as temporary:
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows if args.out else payload, ensure_ascii=False, indent=2))


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="prepare lattice lists and fit a character model")
    inference = commands.add_parser("infer", help="rerank JSONL requests")
    evaluation = commands.add_parser(
        "eval", help="score the official suites using only reading and preceding context",
    )
    for command in (training, inference, evaluation):
        command.add_argument("--binary", type=Path, default=ROOT / "target/release/kotoha-cli")
        command.add_argument("--dict", type=Path, default=ROOT / "data/mozc.kdict")
        command.add_argument("--device", default="auto" if command is training else "cpu")
        command.add_argument("--threads", type=positive_int, default=4 if command is training else 1)
    training.add_argument("--input", type=Path, action="extend", nargs="+", required=True)
    training.add_argument("--out-dir", type=Path, required=True)
    training.add_argument("--cache-dir", type=Path, help="share prepared candidates across training runs")
    training.add_argument("--banned", type=Path, default=ROOT / "data/banned_strings.json")
    training.add_argument("--ajimee-path", type=Path, help="augment the required banned strings")
    training.add_argument("--max-rows", type=positive_int, default=50000,
                          help="maximum distinct, prefiltered source rows sent to Mozc")
    training.add_argument("--epochs", type=positive_int, default=5)
    training.add_argument("--batch-size", type=positive_int, default=32)
    training.add_argument("--seed", type=int, default=3407)
    training.add_argument("--val-fraction", type=float, default=0.05)
    training.add_argument("--lr", type=float, default=0.002)
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--input", default="-", help="JSONL, JSONL.gz, or - for stdin")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    evaluation.add_argument("--ajimee-path", type=Path)
    evaluation.add_argument("--out", type=Path, help="write a detailed benchmark JSON report")
    return result


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    if args.command == "train" and not (0 < args.val_fraction < 1 and 0 < args.lr < math.inf):
        cli.error("train requires 0 < --val-fraction < 1 and a positive finite --lr")
    torch.set_num_threads(args.threads)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    {"train": train, "infer": infer, "eval": evaluate}[args.command](args, torch.device(device))


if __name__ == "__main__":
    main()
