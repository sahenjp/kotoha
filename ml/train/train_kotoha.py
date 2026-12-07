"""Kotoha 3-stage training CLI.

Usage examples::

    # Validate everything without PyTorch / GPU (runs in well under a second)
    python train_kotoha.py --stage 1 --preset rtx3070_lora \
        --train-jsonl data/stage1.jsonl --out-dir out/stage1 --dry-run

    # Stage 1/2 causal-LM SFT (prompt tokens are masked out of the loss)
    python train_kotoha.py --stage 2 --preset rtx3070_lora \
        --base-model LiquidAI/LFM2-350M-ENJP-MT \
        --train-jsonl data/stage2.jsonl --out-dir out/stage2

    # Stage 3 preference training (SimPO by default, --dpo for DPO)
    python train_kotoha.py --stage 3 --preset rtx3070_lora \
        --base-model LiquidAI/LFM2-350M \
        --train-jsonl data/stage3_prefs.jsonl --out-dir out/stage3

PyTorch / transformers / peft / trl are imported lazily inside the training
functions, so ``--dry-run`` (and the unit tests) need none of them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

try:
    from train.dataset_builder import (
        enforce_stage3_budget,
        parse_kotoha_prompt,
        read_jsonl,
        validate_prompt_budget,
    )
except ImportError:  # running as a script from ml/train/
    from dataset_builder import (  # type: ignore[no-redef]
        enforce_stage3_budget,
        parse_kotoha_prompt,
        read_jsonl,
        validate_prompt_budget,
    )

__all__ = [
    "PRESETS",
    "TrainingConfig",
    "resolve_config",
    "sft_loss_mask",
    "build_sft_example",
    "build_dpo_example_pair",
    "grad_accum_plan",
    "dpo_loss",
    "simpo_loss",
    "gguf_conversion_commands",
    "run_training",
    "dry_run",
    "main",
]


# --------------------------------------------------------------------------
# Presets & config
# --------------------------------------------------------------------------


@dataclass
class TrainingConfig:
    """Resolved training configuration (validated by ``--dry-run``)."""

    stage: int
    base_model: str
    preset: str
    out_dir: str
    train_jsonl: list[str] = field(default_factory=list)
    epochs: int = 3
    learning_rate: float = 1e-4
    batch_size: int = 4
    grad_accum: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    max_prompt_tokens: int = 512
    # Stage 3 preference hyper-parameters.
    beta: float = 2.5          # SimPO length-normalised scale / DPO KL scale
    simpo_gamma: float = 0.5   # SimPO target-margin gamma
    loss_type: str = "simpo"   # simpo | dpo (stage 3 only)


#: LoRA preset tuned for a single 8 GB RTX 3070 (Vulkan inference target).
PRESETS: dict[str, dict[str, Any]] = {
    "rtx3070_lora": {
        "batch_size": 4,
        "grad_accum": 8,
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": 1e-4,
        "epochs": 3,
        "precision": "bf16",
        "max_prompt_tokens": 512,
    },
    "h100_full": {
        "batch_size": 32,
        "grad_accum": 1,
        "lora_r": 0,  # 0 = full fine-tune, no LoRA adapters
        "lora_alpha": 0,
        "learning_rate": 2e-5,
        "epochs": 2,
        "precision": "bf16",
        "max_prompt_tokens": 1024,
    },
}

BASE_MODELS = (
    "LiquidAI/LFM2-350M",
    "LiquidAI/LFM2-350M-ENJP-MT",
    "llm-jp/llm-jp-3-150m",
)


def _base_model_is_known(name: str) -> bool:
    """A preset HF model id, or ANY valid local checkpoint directory.

    Stage-to-stage chaining needs this: Stage 2 loads Stage 1's ``--out-dir``
    and Stage 3 loads Stage 2's, so every existing local checkpoint path must
    be accepted alongside the preset ids.
    """
    return name in BASE_MODELS or Path(name).is_dir()


def resolve_config(args: argparse.Namespace) -> TrainingConfig:
    """Merge CLI args with the named preset into a validated config."""
    if args.preset not in PRESETS:
        raise ValueError(f"unknown preset {args.preset!r}; choose from {sorted(PRESETS)}")
    if not _base_model_is_known(args.base_model):
        raise ValueError(
            f"unknown base model {args.base_model!r}; choose from {BASE_MODELS} "
            "or pass a local checkpoint directory (e.g. a previous stage's --out-dir)"
        )
    if args.stage not in (1, 2, 3):
        raise ValueError(f"stage must be 1, 2 or 3, got {args.stage}")
    preset = PRESETS[args.preset]
    return TrainingConfig(
        stage=args.stage,
        base_model=args.base_model,
        preset=args.preset,
        out_dir=args.out_dir,
        train_jsonl=list(args.train_jsonl),
        epochs=args.epochs if args.epochs is not None else preset["epochs"],
        learning_rate=args.learning_rate if args.learning_rate is not None else preset["learning_rate"],
        batch_size=preset["batch_size"],
        grad_accum=preset["grad_accum"],
        lora_r=preset["lora_r"],
        lora_alpha=preset["lora_alpha"],
        max_prompt_tokens=preset["max_prompt_tokens"],
        beta=args.beta,
        simpo_gamma=args.gamma,
        loss_type=args.loss_type if args.stage == 3 else "sft",
    )


# --------------------------------------------------------------------------
# Loss masking (pure functions, testable without torch)
# --------------------------------------------------------------------------


def sft_loss_mask(
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    eos_token_id: int,
) -> list[int]:
    """Teacher labels for prompt-masked causal-LM SFT.

    Prompt positions are ``-100`` (masked out of the loss); completion
    positions carry their ACTUAL token ids, closed by one trailing
    ``eos_token_id``. Never emit a constant ``1`` sentinel: the loss must be
    computed against real vocabulary ids (on LFM2 the ``<eos>`` literal
    tokenizes to BOS ``1``, which would silently corrupt every label).
    """
    if eos_token_id is None:
        raise ValueError("eos_token_id is required for SFT labels")
    if not completion_ids:
        raise ValueError("completion_ids must be non-empty")
    return [-100] * len(prompt_ids) + list(completion_ids) + [int(eos_token_id)]


def build_sft_example(prompt: str, completion: str, tokenizer: Any) -> dict[str, Any]:
    """Tokenize one SFT example and compute its teacher labels.

    ``tokenizer`` needs ``encode(text) -> Sequence[int]`` and an integer
    ``eos_token_id`` attribute (NEVER ``tokenizer.encode("<eos>")[0]``, which
    maps to BOS ``1`` on LFM2). The prompt MUST be a Kotoha v1 prompt ending
    with the ``<out>`` tag; everything up to and including ``<out>`` is
    masked, the completion tokens plus one EOS carry real labels.
    """
    parse_kotoha_prompt(prompt)  # validates the format
    prompt_ids = list(tokenizer.encode(prompt))
    completion_ids = list(tokenizer.encode(completion))
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None:
        raise ValueError(
            "tokenizer must expose an integer eos_token_id attribute; "
            "refusing to tokenize the '<eos>' literal"
        )
    return {
        "input_ids": prompt_ids + completion_ids + [int(eos_token_id)],
        "labels": sft_loss_mask(prompt_ids, completion_ids, eos_token_id),
        "prompt_len": len(prompt_ids),
        "completion_ids": completion_ids,
    }


def build_dpo_example_pair(prompt: str, chosen: str, rejected: str, tokenizer: Any) -> dict[str, Any]:
    """Tokenize one preference pair sharing the same (masked) prompt."""
    parse_kotoha_prompt(prompt)
    prompt_ids = list(tokenizer.encode(prompt))
    example: dict[str, Any] = {"prompt_ids": prompt_ids, "prompt_len": len(prompt_ids)}
    for name, completion in (("chosen", chosen), ("rejected", rejected)):
        completion_ids = list(tokenizer.encode(completion))
        example[f"{name}_ids"] = completion_ids
        example[f"{name}_len"] = len(completion_ids)
    return example


def grad_accum_plan(num_micro_steps: int, grad_accum: int) -> list[bool]:
    """One flag per micro-step: ``True`` where ``optimizer.step()`` fires.

    Updates fire every ``grad_accum``-th micro-step; the final flag always
    fires so a tail remainder (``num_micro_step % grad_accum != 0``) is
    flushed at the end of the epoch instead of being silently dropped.
    """
    if grad_accum <= 0:
        raise ValueError(f"grad_accum must be positive, got {grad_accum}")
    if num_micro_steps < 0:
        raise ValueError(f"num_micro_steps must be non-negative, got {num_micro_steps}")
    plan = [(i + 1) % grad_accum == 0 for i in range(num_micro_steps)]
    if plan and not plan[-1]:
        plan[-1] = True
    return plan


# --------------------------------------------------------------------------
# Preference losses (pure-python reference implementations)
# --------------------------------------------------------------------------


def _sequence_logprob(logprobs: Sequence[float]) -> float:
    return math.fsum(logprobs)


def dpo_loss(
    chosen_logprobs: Sequence[float],
    rejected_logprobs: Sequence[float],
    *,
    reference_chosen_logprobs: Sequence[float],
    reference_rejected_logprobs: Sequence[float],
    beta: float = 0.1,
) -> float:
    """DPO loss: ``-log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))``.

    ``*_logprobs`` are per-token log-probabilities of the chosen / rejected
    completions under the policy and reference models; only completion tokens
    contribute (the prompt is masked by the caller).
    """
    policy_margin = _sequence_logprob(chosen_logprobs) - _sequence_logprob(rejected_logprobs)
    ref_margin = (
        _sequence_logprob(reference_chosen_logprobs)
        - _sequence_logprob(reference_rejected_logprobs)
    )
    return -math.log(1.0 / (1.0 + math.exp(-beta * (policy_margin - ref_margin))))


def simpo_loss(
    chosen_logprobs: Sequence[float],
    rejected_logprobs: Sequence[float],
    *,
    chosen_len: int,
    rejected_len: int,
    beta: float = 2.5,
    gamma: float = 0.5,
) -> float:
    """SimPO loss (reference-free).

    ``-log sigmoid( (beta/|y|) * (sum log pi(y_w|x) - sum log pi(y_l|x)) - gamma )``

    Scores are length-normalised by the completion token counts
    (``chosen_len`` / ``rejected_len``), and ``gamma`` is the target margin
    that keeps the policy from degenerate length exploitation.
    """
    if chosen_len <= 0 or rejected_len <= 0:
        raise ValueError("completion lengths must be positive")
    chosen_score = beta * _sequence_logprob(chosen_logprobs) / chosen_len
    rejected_score = beta * _sequence_logprob(rejected_logprobs) / rejected_len
    return -math.log(1.0 / (1.0 + math.exp(-(chosen_score - rejected_score - gamma))))


# --------------------------------------------------------------------------
# GGUF export commands
# --------------------------------------------------------------------------


def gguf_conversion_commands(out_dir: str, base_name: str = "kotoha") -> str:
    """Exact llama.cpp GGUF conversion + quantization commands for a checkpoint."""
    return "\n".join([
        "# 1. Convert the fine-tuned HF checkpoint to GGUF (F16 master):",
        f"python convert_hf_to_gguf.py {out_dir} --outfile {out_dir}/{base_name}-F16.gguf --outtype f16",
        "# 2. Quantize for inference (RTX 3070 8 GB):",
        f"llama-quantize {out_dir}/{base_name}-F16.gguf {out_dir}/{base_name}-Q8_0.gguf Q8_0",
        f"llama-quantize {out_dir}/{base_name}-F16.gguf {out_dir}/{base_name}-Q4_K_M.gguf Q4_K_M",
        "# 3. Smoke-test the quantized model:",
        f"llama-cli -m {out_dir}/{base_name}-Q8_0.gguf -ngl 99 -p '<app:generic><ctx><in>ゆめをかなえる<out>' -n 32",
    ])


# --------------------------------------------------------------------------
# Dataset validation (shared by --dry-run and real training)
# --------------------------------------------------------------------------


def load_and_validate_dataset(paths: Sequence[str], *, stage: int, max_prompt_tokens: int) -> list[dict[str, Any]]:
    """Load JSONL training files and validate every record for the stage."""
    records: list[dict[str, Any]] = []
    for path in paths:
        for i, record in enumerate(read_jsonl(path)):
            where = f"{path}:{i + 1}"
            if stage in (1, 2):
                for key in ("prompt", "completion"):
                    if not record.get(key):
                        raise ValueError(f"{where}: stage {stage} record missing {key!r}")
                parsed = parse_kotoha_prompt(record["prompt"])
                # The prompt field ends at <out> with an empty target, so
                # re-rendering must reproduce the exact same string.
                if parsed.format() != record["prompt"]:
                    raise ValueError(f"{where}: prompt is not reversible")
                if parsed.target != "":
                    raise ValueError(f"{where}: prompt must end at the <out> tag")
                if not validate_prompt_budget(record["prompt"], budget_tokens=max_prompt_tokens):
                    raise ValueError(f"{where}: prompt exceeds token budget {max_prompt_tokens}")
            elif stage == 3:
                for key in ("prompt", "chosen", "rejected"):
                    if not record.get(key):
                        raise ValueError(f"{where}: stage 3 record missing {key!r}")
                parsed = parse_kotoha_prompt(record["prompt"])
                if record["chosen"] == record["rejected"]:
                    raise ValueError(f"{where}: chosen == rejected")
                # Stage 3 prompts carry non-empty targets after <out>, so the
                # same budget discipline as Stage 1/2 applies to the prompt.
                record["prompt"] = enforce_stage3_budget(
                    record["prompt"], budget_tokens=max_prompt_tokens,
                )
            records.append(record)
    if not records:
        raise ValueError("dataset is empty")
    return records


# --------------------------------------------------------------------------
# Real training (lazy heavy imports)
# --------------------------------------------------------------------------


def run_training(config: TrainingConfig, *, out_dir: Path) -> None:
    """Run the real training loop for the configured stage.

    Imports torch/transformers/peft/trl lazily so ``--dry-run`` and the unit
    tests never require them.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - requires heavy deps
        raise RuntimeError(
            "PyTorch/transformers are required for real training. "
            "Use --dry-run to validate without them."
        ) from exc

    records = load_and_validate_dataset(
        config.train_jsonl, stage=config.stage, max_prompt_tokens=config.max_prompt_tokens,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model, torch_dtype=torch.bfloat16,
    )
    ref_model = None
    if config.stage == 3 and config.loss_type == "dpo":
        # Frozen reference model for DPO (exact imported symbol, never re-bound).
        ref_model = AutoModelForCausalLM.from_pretrained(
            config.base_model, torch_dtype=torch.bfloat16,
        )
    if config.stage in (1, 2):
        model = _train_sft(model, tokenizer, records, config, torch)
    else:
        model = _train_preference(
            model, tokenizer, records, config, torch, ref_model=ref_model,
        )
    if config.lora_r > 0:
        # Export MERGED weights so llama.cpp's convert_hf_to_gguf.py can read
        # the checkpoint directly (a bare adapter dir would not).
        merged_dir = Path(str(out_dir) + "-merged")
        model.merge_and_unload().save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(gguf_conversion_commands(str(merged_dir)))
    else:
        model.save_pretrained(out_dir)
        print(gguf_conversion_commands(str(out_dir)))


def _train_sft(model: Any, tokenizer: Any, records: list[dict[str, Any]], config: TrainingConfig, torch: Any) -> Any:
    """Stage 1/2 causal-LM SFT with prompt-token masking."""
    if config.lora_r > 0:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=config.lora_r, lora_alpha=config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    model.train()
    for _epoch in range(config.epochs):
        step = 0
        for record in records:
            example = build_sft_example(record["prompt"], record["completion"], tokenizer)
            input_ids = torch.tensor([example["input_ids"]])
            labels = torch.tensor([example["labels"]])
            loss = model(input_ids=input_ids, labels=labels).loss
            (loss / config.grad_accum).backward()
            step += 1
            if step % config.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
        # Flush the tail remainder so no accumulated gradient is dropped.
        if step % config.grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad()
    return model


def _train_preference(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    config: TrainingConfig,
    torch: Any,
    *,
    ref_model: Any = None,
) -> Any:
    """Stage 3 SimPO / DPO preference training on Mozc hard negatives.

    Sequence log-probabilities are gathered as differentiable tensors so
    ``loss.backward()`` carries real gradients; the pure-python
    :func:`dpo_loss` / :func:`simpo_loss` stay as reference implementations
    for the unit tests.
    """
    import torch.nn.functional as F

    if config.loss_type == "dpo" and ref_model is None:
        raise ValueError("DPO requires a frozen reference model")

    if config.lora_r > 0:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=config.lora_r, lora_alpha=config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    model.train()

    def _completion_logprob(m: Any, prompt_ids: list[int], completion_ids: list[int]) -> Any:
        ids = torch.tensor([prompt_ids + completion_ids])
        logits = m(input_ids=ids).logits[0]
        log_softmax = F.log_softmax(logits[:-1].float(), dim=-1)
        first = len(prompt_ids) - 1
        picked = log_softmax[first: first + len(completion_ids)]
        targets = ids[0, len(prompt_ids): len(prompt_ids) + len(completion_ids)]
        return picked.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum()

    for _epoch in range(config.epochs):
        step = 0
        for record in records:
            pair = build_dpo_example_pair(
                record["prompt"], record["chosen"], record["rejected"], tokenizer,
            )
            chosen_lp = _completion_logprob(model, pair["prompt_ids"], pair["chosen_ids"])
            rejected_lp = _completion_logprob(model, pair["prompt_ids"], pair["rejected_ids"])
            if config.loss_type == "simpo":
                chosen_score = config.beta * chosen_lp / pair["chosen_len"]
                rejected_score = config.beta * rejected_lp / pair["rejected_len"]
                loss = -F.logsigmoid(chosen_score - rejected_score - config.simpo_gamma)
            else:
                with torch.no_grad():
                    ref_c = _completion_logprob(ref_model, pair["prompt_ids"], pair["chosen_ids"])
                    ref_r = _completion_logprob(ref_model, pair["prompt_ids"], pair["rejected_ids"])
                loss = -F.logsigmoid(
                    config.beta * ((chosen_lp - ref_c) - (rejected_lp - ref_r))
                )
            (loss / config.grad_accum).backward()
            step += 1
            if step % config.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
        # Flush the tail remainder so no accumulated gradient is dropped.
        if step % config.grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad()
    return model


# --------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------


def dry_run(config: TrainingConfig) -> dict[str, Any]:
    """Validate dataset, config and prompt formatting without torch/GPU."""
    records = load_and_validate_dataset(
        config.train_jsonl, stage=config.stage, max_prompt_tokens=config.max_prompt_tokens,
    )
    summary = {
        "stage": config.stage,
        "base_model": config.base_model,
        "preset": config.preset,
        "loss_type": config.loss_type,
        "records": len(records),
        "files": config.train_jsonl,
        "out_dir": config.out_dir,
        "epochs": config.epochs,
        "learning_rate": config.learning_rate,
        "lora_r": config.lora_r,
        "effective_batch": config.batch_size * config.grad_accum,
    }
    return summary


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kotoha 3-stage training")
    parser.add_argument("--stage", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--base-model", default="LiquidAI/LFM2-350M",
                        help="preset HF model id, or a local checkpoint "
                             "directory (e.g. a previous stage's --out-dir)")
    parser.add_argument("--preset", default="rtx3070_lora", choices=sorted(PRESETS))
    parser.add_argument("--train-jsonl", action="append", default=[],
                        help="training JSONL file; repeatable")
    parser.add_argument("--out-dir", default="out/kotoha-stage")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate dataset/config/prompt formatting without torch/GPU")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--loss-type", default="simpo", choices=("simpo", "dpo"))
    parser.add_argument("--beta", type=float, default=2.5)
    parser.add_argument("--gamma", type=float, default=0.5)
    args = parser.parse_args(argv)

    config = resolve_config(args)
    if args.dry_run:
        print(json.dumps(dry_run(config), ensure_ascii=False, indent=2))
        print()
        print(gguf_conversion_commands(config.out_dir))
        return 0
    run_training(config, out_dir=Path(config.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
