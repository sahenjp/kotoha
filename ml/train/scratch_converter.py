"""Train and run a character tagger for direct kana-to-Japanese conversion.

Use python -m ml.train.scratch_converter {train,infer,eval} from the repo root.
Training reads JSONL with input, output, and optional left_context. Inference
reads JSONL with input and optional left_context (or context).
Pass --nbest 32 to infer or eval to score Mozc dictionary candidates.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Sequence
import unicodedata

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ml.bench.datasets import SUITES, load_suite, resolve_ajimee_path
from ml.bench.eval_runner import file_sha256, suite_dataset_path
from ml.bench.metrics import aggregate_metrics
from ml.train.colab_train_kotoha_v2 import hira_to_kata, kata_to_hira, load_banned_strings, normalize_text
from ml.train.scratch_ranker import (
    ROOT, Lattice, LeakFilter, atomic_output, batched, compact, log, open_text, positive_int,
    read_jsonl, reading_key, score_prediction, source_rows,
)

PAD, UNK, TARGET, END = range(4)
COPY, HIRA, BLANK = "<copy>", "<hira>", "<blank>"
INPUT_SPECIALS = ("<pad>", "<unk>", "<target>", "<end>")
OUTPUT_SPECIALS = (COPY, HIRA, BLANK)
IGNORE = -100
MAX_CONTEXT = 32
MAX_READING = 160
MAX_INPUT_VOCAB = 4096
MAX_OUTPUT_VOCAB = 4096
WIDTH = 128
CHECKPOINT_VERSION = 1


def fixed(char: str) -> bool:
    return unicodedata.category(char)[0] in "PZ" and char not in "・･"


def tag(source: str, surface: str) -> str:
    if not surface:
        return BLANK
    if surface == source:
        return COPY
    return HIRA if surface == kata_to_hira(source) else surface


def spread(reading: str, surface: str) -> list[str] | None:
    """Place each output character at the start of its share of the reading."""
    if len(surface) > 3 * len(reading):
        return None
    if len(surface) <= len(reading):
        labels = [BLANK] * len(reading)
        for index, char in enumerate(surface):
            position = index * len(reading) // len(surface)
            labels[position] = tag(reading[position], char)
        return labels
    labels = []
    for index, char in enumerate(reading):
        start = index * len(surface) // len(reading)
        end = (index + 1) * len(surface) // len(reading)
        labels.append(tag(char, surface[start:end]))
    return labels


def align_kana(reading: str, surface: str) -> list[str] | None:
    labels = []
    i = j = 0
    matches = SequenceMatcher(None, reading, hira_to_kata(surface), autojunk=False)
    # Normalization can change the surface length when it composes dakuten.
    if len(matches.b) != len(surface):
        return spread(reading, surface)
    for start, end, size in matches.get_matching_blocks():
        span = spread(reading[i:start], surface[j:end])
        if span is None:
            return spread(reading, surface)
        labels.extend(span)
        labels.extend(tag(reading[start + k], surface[end + k]) for k in range(size))
        i, j = start + size, end + size
    return labels


def align(reading: str, surface: str) -> list[str] | None:
    """Align punctuation first, then use matching kana to anchor each span."""
    labels = []
    start = end = 0
    for position, char in enumerate(reading):
        if not fixed(char):
            continue
        match = surface.find(char, end)
        if match == -1:
            return None
        span = align_kana(reading[start:position], surface[end:match])
        if span is None:
            return None
        labels.extend(span)
        labels.append(COPY)
        start, end = position + 1, match + 1
    tail = align_kana(reading[start:], surface[end:])
    return None if tail is None else labels + tail


def render(reading: str, labels: Sequence[str]) -> str:
    parts = []
    for char, label in zip(reading, labels, strict=True):
        if label == COPY or fixed(char):
            parts.append(char)
        elif label == HIRA:
            parts.append(kata_to_hira(char))
        elif label != BLANK:
            parts.append(label)
    return "".join(parts)


@dataclass(frozen=True)
class Example:
    reading: str
    output: str
    context: str = ""


def contamination_filter(banned_path: Path | None, ajimee_path: Path | None) -> LeakFilter:
    if banned_path is None:
        default = ROOT / "data/banned_strings.json"
        if default.is_file():
            banned_path = default
    try:
        official = resolve_ajimee_path(ajimee_path)
    except FileNotFoundError:
        if ajimee_path is not None or banned_path is None:
            raise
        official = None
    strings = set(load_banned_strings(banned_path)) if banned_path else set()
    items = load_suite("all" if official else "kotoha_hard", ajimee_path=official)
    for item in items:
        targets = (item.input, *item.expected_output)
        strings.update((item.context_text, *targets))
        strings.update(item.context_text + target for target in targets)
        for entry in item.history:
            strings.update((entry["reading"], entry["surface"]))
    if official:
        with official.open(encoding="utf-8") as handle:
            strings.update(str(row["original_text"]) for row in json.load(handle)
                           if row.get("original_text"))
    return LeakFilter(strings)


def prepare(args: argparse.Namespace) -> list[Example]:
    excluded = contamination_filter(args.banned, args.ajimee_path)
    counts: Counter[str] = Counter()
    rows = []
    seen = set()
    source = source_rows([path.expanduser() for path in args.input])
    try:
        for row in source:
            reading = hira_to_kata((row.get("input") or "").strip())
            output = (row.get("output") or "").strip()
            context = (row.get("left_context") or "").strip()
            if not reading or not output or len(reading) > MAX_READING:
                counts["invalid_length"] += 1
                continue
            if excluded.rejects(reading, output, context):
                counts["blocked"] += 1
                continue
            identity = (reading_key(reading), normalize_text(output), normalize_text(context))
            if identity in seen:
                counts["duplicate"] += 1
                continue
            seen.add(identity)
            rows.append(Example(reading, output, context))
            if len(rows) == args.max_rows:
                break
    finally:
        source.close()
    log(event="prepared", rows=len(rows), **counts)
    return rows


def split(rows: Sequence[Example], seed: int, fraction: float) -> tuple[list[Example], list[Example]]:
    groups = {}
    for row in rows:
        key = compact(row.reading) or reading_key(row.reading)
        groups.setdefault(key, []).append(row)
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError("train requires at least two distinct non-banned readings")
    random.Random(seed).shuffle(keys)
    size = min(len(keys) - 1, max(1, round(len(keys) * fraction)))
    held_out = [row for key in keys[:size] for row in groups[key]]
    held_out_outputs = {reading_key(row.output) for row in held_out}
    training = [row for key in keys[size:] for row in groups[key]
                if reading_key(row.output) not in held_out_outputs]
    return training, held_out


class Vocabulary:
    def __init__(self, inputs: Sequence[str], labels: Sequence[str]):
        self.inputs = list(inputs)
        self.labels = list(labels)
        self.input_ids = {text: index for index, text in enumerate(inputs)}
        self.label_ids = {text: index for index, text in enumerate(labels)}

    @classmethod
    def fit(cls, examples: Sequence[tuple[Example, list[str]]]) -> Vocabulary:
        inputs: Counter[str] = Counter()
        outputs: Counter[str] = Counter()
        for row, labels in examples:
            inputs.update(row.reading)
            inputs.update(row.context[-MAX_CONTEXT:])
            outputs.update(label for label in labels if label not in OUTPUT_SPECIALS)
        return cls(
            [*INPUT_SPECIALS, *(ch for ch, _ in inputs.most_common(MAX_INPUT_VOCAB - len(INPUT_SPECIALS)))],
            [*OUTPUT_SPECIALS, *(ch for ch, _ in outputs.most_common(MAX_OUTPUT_VOCAB - len(OUTPUT_SPECIALS)))],
        )

    def encode(self, reading: str, context: str) -> list[int]:
        prefix = [self.input_ids.get(char, UNK) for char in context[-MAX_CONTEXT:]]
        target = [self.input_ids.get(char, UNK) for char in reading]
        return [*prefix, TARGET, *target, END]


def pack(
    sequences: Sequence[Sequence[int]], lengths: Sequence[int], device: torch.device,
) -> tuple[Tensor, Tensor]:
    width = max(map(len, sequences))
    tokens = []
    positions = []
    for index, (sequence, length) in enumerate(zip(sequences, lengths, strict=True)):
        tokens.append([*sequence, *([PAD] * (width - len(sequence)))])
        end = index * width + len(sequence) - 1
        positions.extend(range(end - length, end))
    return (torch.tensor(tokens, dtype=torch.long).to(device),
            torch.tensor(positions, dtype=torch.long).to(device))


class ResidualConv(nn.Module):
    def __init__(self, dilation: int):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation, padding=dilation)
        self.mix = nn.Linear(WIDTH, WIDTH)

    def forward(self, values: Tensor, valid: Tensor) -> Tensor:
        normalized = self.norm(values) * valid
        features = self.conv(normalized.transpose(1, 2)).transpose(1, 2)
        return values + self.mix(F.gelu(features))


class ScratchConverter(nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.embed = nn.Embedding(inputs, WIDTH, padding_idx=PAD)
        self.blocks = nn.ModuleList(ResidualConv(dilation) for dilation in (1, 2, 4, 8, 16, 32))
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, outputs))

    def forward(self, tokens: Tensor, positions: Tensor) -> Tensor:
        values = self.embed(tokens)
        valid = tokens.ne(PAD).unsqueeze(-1)
        for block in self.blocks:
            values = block(values, valid)
        return self.head(values.flatten(0, 1).index_select(0, positions))


class Predictor:
    def __init__(self, model: ScratchConverter, vocab: Vocabulary, device: torch.device):
        self.model = model.eval()
        self.vocab = vocab
        self.device = device

    @classmethod
    def load(cls, path: Path, device: torch.device) -> Predictor:
        checkpoint = torch.load(path.expanduser(), map_location="cpu", weights_only=True)
        if checkpoint["version"] != CHECKPOINT_VERSION:
            raise ValueError("unsupported scratch converter checkpoint version")
        vocab = Vocabulary(checkpoint["inputs"], checkpoint["labels"])
        model = ScratchConverter(len(vocab.inputs), len(vocab.labels))
        model.load_state_dict(checkpoint["state_dict"])
        return cls(model.to(device), vocab, device)

    def select_candidate(self, reading: str, logits: Tensor, candidates: Sequence[str]) -> str:
        aligned = [(rank, labels) for rank, surface in enumerate(candidates)
                   if (labels := align(reading, surface)) is not None]
        if not aligned:
            return candidates[0]

        log_probs = logits.log_softmax(dim=-1)
        # Charge each unseen label the least likely known label's score at its position.
        unknown_id = len(self.vocab.labels)
        log_probs = torch.cat((log_probs, log_probs.amin(dim=-1, keepdim=True)), dim=-1)
        ids = logits.new_tensor([
            [self.vocab.label_ids.get(label, unknown_id) for label in labels] for _, labels in aligned
        ], dtype=torch.long)
        scores = log_probs.gather(1, ids.T).sum(dim=0).tolist()
        ranks = (rank for rank, _ in aligned)
        best_rank, _ = max(zip(ranks, scores, strict=True), key=lambda pair: pair[1] - math.log1p(pair[0]))
        return candidates[best_rank]

    @torch.inference_mode()
    def convert(self, pairs: Sequence[tuple[str, str]], lattice: Lattice | None = None) -> list[str]:
        if not pairs:
            return []
        readings = [hira_to_kata(reading) for reading, _ in pairs]
        sequences = [self.vocab.encode(reading, context)
                     for reading, (_, context) in zip(readings, pairs, strict=True)]
        tokens, positions = pack(sequences, list(map(len, readings)), self.device)
        logits = self.model(tokens, positions)
        labels = logits.argmax(dim=-1).tolist()
        predictions = []
        start = 0
        for reading, (original, context) in zip(readings, pairs, strict=True):
            end = start + len(reading)
            if lattice is not None and (candidates := lattice.convert(original, context)):
                prediction = self.select_candidate(reading, logits[start:end], candidates)
            else:
                prediction = render(reading, [self.vocab.labels[index] for index in labels[start:end]])
            predictions.append(prediction)
            start = end
        return predictions


def train(args: argparse.Namespace, device: torch.device) -> None:
    started = time.perf_counter()
    rows = prepare(args)
    training, validation = split(rows, args.seed, args.val_fraction)
    supervised = [(row, labels) for row in training
                  if (labels := align(row.reading, row.output)) is not None]
    if not supervised:
        raise ValueError("no trainable rows after benchmark filtering, splitting, and alignment")
    vocab = Vocabulary.fit(supervised)
    encoded = [(vocab.encode(row.reading, row.context),
                [vocab.label_ids.get(label, IGNORE) for label in labels])
               for row, labels in supervised]
    encoded = [(tokens, labels) for tokens, labels in encoded if any(label != IGNORE for label in labels)]
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = ScratchConverter(len(vocab.inputs), len(vocab.labels)).to(device)
    parameters = sum(weight.numel() for weight in model.parameters())
    log(event="train_start", device=str(device), parameters=parameters, input_vocab=len(vocab.inputs),
        label_vocab=len(vocab.labels), train_rows=len(encoded), validation_rows=len(validation),
        unaligned=len(training) - len(supervised), unrepresented=len(supervised) - len(encoded),
        split_overlap_dropped=len(rows) - len(training) - len(validation))
    validation.sort(key=lambda row: len(row.reading) + min(MAX_CONTEXT, len(row.context)))
    check_batches = list(batched(validation, args.batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr / 10)
    amp = device.type == "cuda"
    if amp:
        torch.backends.cudnn.deterministic = True
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = -1
    best_path = args.out_dir.expanduser() / "best.pt"
    order = list(range(len(encoded)))
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(order)
        loss_sum = torch.zeros((), device=device)
        target_count = 0
        for window in batched(order, args.batch_size * 16):
            ordered = sorted(window, key=lambda index: len(encoded[index][0]))
            groups = list(batched(ordered, args.batch_size))
            rng.shuffle(groups)
            for group in groups:
                sequences, labels = zip(*(encoded[index] for index in group))
                tokens, positions = pack(sequences, list(map(len, labels)), device)
                flat_labels = [label for row in labels for label in row]
                count = len(flat_labels) - flat_labels.count(IGNORE)
                targets = torch.tensor(flat_labels, dtype=torch.long).to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp):
                    loss = F.cross_entropy(model(tokens, positions), targets, ignore_index=IGNORE)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.detach() * count
                target_count += count
        schedule.step()
        predictor = Predictor(model, vocab, device)
        correct = 0
        for batch in check_batches:
            predictions = predictor.convert([(row.reading, row.context) for row in batch])
            correct += sum(prediction == row.output for prediction, row in zip(predictions, batch, strict=True))
        metrics = {"exact": correct, "count": len(validation), "acc_at_1": correct / len(validation)}
        if correct >= best:
            best = correct
            with atomic_output(best_path) as temporary:
                torch.save({
                    "version": CHECKPOINT_VERSION, "state_dict": model.state_dict(),
                    "inputs": vocab.inputs, "labels": vocab.labels, "epoch": epoch,
                    "parameters": parameters, "validation": metrics,
                }, temporary)
        log(event="epoch", epoch=epoch, train_loss=loss_sum.item() / target_count,
            elapsed_s=round(time.perf_counter() - started, 2), **metrics)
    log(event="saved", checkpoint=str(best_path), best_acc_at_1=best / len(validation))


def open_lattice(args: argparse.Namespace):
    return Lattice(args.binary, args.dict, nbest=args.nbest) if args.nbest else nullcontext()


def infer(args: argparse.Namespace, device: torch.device) -> None:
    predictor = Predictor.load(args.checkpoint, device)
    source = (nullcontext(sys.stdin) if args.input == "-"
              else open_text(Path(args.input).expanduser()))
    with source as handle, open_lattice(args) as lattice:
        for batch in batched(read_jsonl(handle), args.batch_size):
            predictions = predictor.convert([
                (row["input"], row.get("left_context", row.get("context")) or "") for row in batch
            ], lattice)
            for row, prediction in zip(batch, predictions, strict=True):
                result = {"output": prediction}
                if "id" in row:
                    result["id"] = row["id"]
                print(json.dumps(result, ensure_ascii=False), flush=True)


def evaluate(args: argparse.Namespace, device: torch.device) -> None:
    predictor = Predictor.load(args.checkpoint, device)
    suites, datasets = {}, {}
    names = SUITES if args.suite == "all" else (args.suite,)
    with open_lattice(args) as lattice:
        predictor.convert([("キョウハイイテンキデス", "")], lattice)
        for name in names:
            path = suite_dataset_path(name, args.ajimee_path).resolve()
            items = load_suite(name, ajimee_path=path, hard_path=path)
            datasets[name] = {"path": str(path), "sha256": file_sha256(path), "items": len(items)}
            suite_rows, subgroups = [], {}
            for item in items:
                started = time.perf_counter()
                prediction, = predictor.convert([(item.input, item.context_text)], lattice)
                latency_ms = (time.perf_counter() - started) * 1000
                record = {
                    **item.to_dict(), "prediction": prediction,
                    **score_prediction(prediction, item.expected_output, latency_ms),
                }
                suite_rows.append(record)
                subgroups.setdefault(item.subgroup, []).append(record)
            suites[name] = {
                "overall": aggregate_metrics(suite_rows), "items": suite_rows,
                "subgroups": {key: aggregate_metrics(group) for key, group in subgroups.items()},
            }
    report = {
        "config": {
            "backend": "scratch_converter", "device": str(device), "model": str(args.checkpoint),
            "suite": args.suite, "nbest": args.nbest, "send_metadata": False,
            "parameters": sum(weight.numel() for weight in predictor.model.parameters()),
        },
        "datasets": datasets, "suites": suites,
    }
    if args.out:
        with atomic_output(args.out.expanduser()) as temporary:
            temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report = {name: result["overall"] for name, result in suites.items()}
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="fit a converter and save best.pt")
    inference = commands.add_parser("infer", help="convert input JSONL to output JSONL")
    evaluation = commands.add_parser("eval", help="score the converter on benchmark suites")
    for command in (training, inference, evaluation):
        command.add_argument("--device", default="auto" if command is training else "cpu")
        command.add_argument("--threads", type=positive_int, default=4 if command is training else 1)
    for command in (inference, evaluation):
        command.add_argument("--nbest", type=int, default=0, help="Mozc candidate limit (0 disables the dictionary)")
        command.add_argument("--binary", type=Path, default=ROOT / "target/release/kotoha-cli")
        command.add_argument("--dict", type=Path, default=ROOT / "data/mozc.kdict")
    training.add_argument("--input", type=Path, action="extend", nargs="+", required=True)
    training.add_argument("--out-dir", type=Path, required=True)
    training.add_argument("--banned", type=Path, help="optional banned strings file")
    training.add_argument("--ajimee-path", type=Path)
    training.add_argument("--max-rows", type=positive_int, default=50000)
    training.add_argument("--epochs", type=positive_int, default=10)
    training.add_argument("--batch-size", type=positive_int, default=96)
    training.add_argument("--seed", type=int, default=3407)
    training.add_argument("--val-fraction", type=float, default=0.05)
    training.add_argument("--lr", type=float, default=0.002)
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--input", default="-", help="JSONL, JSONL.gz, or - for stdin")
    inference.add_argument("--batch-size", type=positive_int, default=1)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    evaluation.add_argument("--ajimee-path", type=Path)
    evaluation.add_argument("--out", type=Path, help="save item predictions and aggregate metrics")
    args = parser.parse_args()
    if args.command == "train" and not (0 < args.val_fraction < 1 and 0 < args.lr < math.inf):
        parser.error("train requires 0 < --val-fraction < 1 and a positive finite --lr")
    if args.command != "train" and args.nbest < 0:
        parser.error("--nbest must be nonnegative")
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    {"train": train, "infer": infer, "eval": evaluate}[args.command](args, torch.device(device))


if __name__ == "__main__":
    main()
