"""Dual-direction character language models and discriminative lattice fusion."""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ml.train.kotoha_bi_crf import (
    EOS_ID,
    PAD_ID,
    BiLatticeCRF,
    GGUFValueType,
    KotohaCharTokenizer,
    LiteConfig,
    PureGGUFWriter,
    RMSNorm,
    TransformerBlock,
    _add_model_tensors,
)


@dataclass(frozen=True)
class CharLMConfig:
    vocab_size: int = 6144
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    direction: str = "fwd"

    def lite_shape_config(self) -> LiteConfig:
        return LiteConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            rope_theta=self.rope_theta,
            norm_eps=self.norm_eps,
        )


@dataclass(frozen=True)
class FwdConfig(CharLMConfig):
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 2048
    direction: str = "fwd"


@dataclass(frozen=True)
class RevConfig(CharLMConfig):
    d_model: int = 640
    n_layers: int = 8
    n_heads: int = 10
    d_ff: int = 1792
    direction: str = "rev"


class KotohaCharLM(nn.Module):
    """RoPE causal SwiGLU Transformer over the shared character tokenizer."""

    def __init__(self, config: CharLMConfig | None = None):
        super().__init__()
        self.config = config or FwdConfig()
        cfg = self.config
        if cfg.direction not in ("fwd", "rev"):
            raise ValueError("direction must be 'fwd' or 'rev'")
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        shape = cfg.lite_shape_config()
        self.layers = nn.ModuleList(TransformerBlock(shape) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        if attn_mask is None:
            attn_mask = input_ids.ne(PAD_ID)
        values = self.embed(input_ids.long())
        for layer in self.layers:
            values = layer(values, attn_mask.bool(), causal=True)
        return self.lm_head(self.final_norm(values))

    def sft_loss(self, input_ids: Tensor, labels: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        logits = self.forward(input_ids, attn_mask=attn_mask)
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.long().reshape(-1),
            ignore_index=-100,
        )


def build_sft_example(
    tokenizer: KotohaCharTokenizer,
    surface: str,
    left_context: str = "",
    app_domain: str = "generic",
    direction: str = "fwd",
    max_ctx: int = 64,
) -> tuple[list[int], list[int]]:
    """Build a causal SFT pair with every prompt label masked to -100.

    The sequence is ``[BOS, APP, ...left context..., SEP] + target + [EOS]``.
    In forward direction target is ``surface``; in reverse direction it is the
    Unicode-character reversal ``surface[::-1]``. Labels are shifted in the
    standard causal-LM sense and cover exactly the target characters plus EOS.
    """
    if direction not in ("fwd", "rev"):
        raise ValueError("direction must be 'fwd' or 'rev'")
    prompt = tokenizer.build_char_lm_prompt(left_context, app_domain, max_ctx=max_ctx)
    target_text = surface if direction == "fwd" else surface[::-1]
    target = [*tokenizer.encode_text(target_text), EOS_ID]
    full = [*prompt, *target]
    if len(full) < 2:
        raise ValueError("SFT sequence is empty")
    input_ids = full[:-1]
    labels = full[1:]
    first_target_label = len(prompt) - 1
    labels = [-100 if index < first_target_label else label for index, label in enumerate(labels)]
    return input_ids, labels


def collate_sft_examples(
    examples: Sequence[tuple[Sequence[int], Sequence[int]]],
    pad_id: int = PAD_ID,
) -> tuple[Tensor, Tensor, Tensor]:
    if not examples:
        raise ValueError("examples must not be empty")
    width = max(len(input_ids) for input_ids, _labels in examples)
    inputs: list[list[int]] = []
    labels_batch: list[list[int]] = []
    mask: list[list[bool]] = []
    for input_ids, labels in examples:
        if len(input_ids) != len(labels):
            raise ValueError("input_ids and labels must have equal lengths")
        padding = width - len(input_ids)
        inputs.append([*input_ids, *([pad_id] * padding)])
        labels_batch.append([*labels, *([-100] * padding)])
        mask.append([True] * len(input_ids) + [False] * padding)
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(labels_batch, dtype=torch.long),
        torch.tensor(mask, dtype=torch.bool),
    )


def batched_sequence_logprobs(
    model: KotohaCharLM,
    examples: Sequence[tuple[Sequence[int], Sequence[int]]],
    device: torch.device | str | None = None,
    *,
    grad_enabled: bool = False,
) -> Tensor:
    """Return length-unnormalized target logprobs for many SFT examples.

    This is the batched equivalent of scoring each example independently. The
    reduction stays in float32 even when the caller uses bf16 autocast.
    """
    if not examples:
        raise ValueError("examples must not be empty")
    if device is None:
        device = next(model.parameters()).device
    input_ids, labels, attn_mask = collate_sft_examples(examples)
    input_ids = input_ids.to(device)
    labels = labels.to(device)
    attn_mask = attn_mask.to(device)
    context = contextlib.nullcontext() if grad_enabled else torch.no_grad()
    with context:
        logits = model(input_ids, attn_mask).float()
        logprobs = torch.log_softmax(logits, dim=-1)
        valid = labels.ne(-100)
        gathered = logprobs.gather(2, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        return (gathered * valid).sum(dim=1)


class FusionParams(nn.Module):
    """Trainable positive fusion coefficients exported as ``fusion.weights``.

    Layout:
    0. CRF score weight
    1. forward CharLM weight
    2. reverse CharLM weight
    3. SimPO margin
    4. listwise loss weight
    5. margin loss weight
    6. length-normalization power
    7. listwise temperature
    """

    WIDTH = 8

    def __init__(self):
        super().__init__()
        one = math.log(math.expm1(1.0))
        half = math.log(math.expm1(0.5))
        initial = torch.tensor([one, one, one, half, one, half, one, one], dtype=torch.float32)
        self.weights = nn.Parameter(initial)

    def positive(self) -> Tensor:
        return F.softplus(self.weights)


def _fusion_weights(fusion_params: FusionParams | Tensor | Sequence[float]) -> Tensor:
    if isinstance(fusion_params, FusionParams):
        weights = fusion_params.weights
    elif isinstance(fusion_params, Tensor):
        weights = fusion_params
    else:
        weights = torch.tensor(list(fusion_params), dtype=torch.float32)
    if weights.numel() != FusionParams.WIDTH:
        raise ValueError(f"fusion parameters must contain {FusionParams.WIDTH} values")
    return weights.reshape(FusionParams.WIDTH)


def fusion_loss(
    crf_scores: Tensor,
    fwd_logprobs: Tensor,
    rev_logprobs: Tensor,
    char_lens: Tensor,
    gold_idx: Tensor,
    fusion_params: FusionParams | Tensor | Sequence[float],
) -> Tensor:
    """Discriminative lattice listwise loss with a SimPO-style margin.

    Character-model log probabilities are length-normalized before fusion,
    following SimPO's average-log-probability reward. The listwise term is a
    tempered cross entropy and the margin term is the smooth logistic penalty
    ``softplus(margin - (gold_reward - best_negative_reward))``.
    """
    shape = crf_scores.shape
    for name, value in (
        ("fwd_logprobs", fwd_logprobs),
        ("rev_logprobs", rev_logprobs),
        ("char_lens", char_lens),
    ):
        if value.shape != shape:
            raise ValueError(f"{name} must match crf_scores shape")
    if crf_scores.ndim != 2:
        raise ValueError("candidate scores must have shape [batch, candidates]")
    if gold_idx.shape != (shape[0],):
        raise ValueError("gold_idx must have shape [batch]")

    crf_scores = crf_scores.float()
    fwd_logprobs = fwd_logprobs.float()
    rev_logprobs = rev_logprobs.float()
    char_lens = char_lens.float()
    weights = _fusion_weights(fusion_params).to(device=crf_scores.device, dtype=torch.float32)
    positive = F.softplus(weights)
    lengths = char_lens.clamp_min(1.0)
    length_power = positive[6]
    fwd_reward = fwd_logprobs / lengths.pow(length_power)
    rev_reward = rev_logprobs / lengths.pow(length_power)
    combined = (
        positive[0] * crf_scores
        + positive[1] * fwd_reward
        + positive[2] * rev_reward
    )
    temperature = positive[7].clamp_min(1e-4)
    listwise = F.cross_entropy(combined / temperature, gold_idx.long())

    gold_reward = combined.gather(1, gold_idx.long().view(-1, 1)).squeeze(1)
    negative = combined.masked_fill(F.one_hot(gold_idx.long(), shape[1]).bool(), float("-inf"))
    best_negative = negative.max(dim=1).values
    margin = positive[3]
    margin_values = F.softplus(margin - (gold_reward - best_negative))
    margin_values = torch.where(torch.isfinite(best_negative), margin_values, torch.zeros_like(margin_values))
    margin_term = margin_values.mean()
    return positive[4] * listwise + positive[5] * margin_term


def export_standard_gguf(
    lite: BiLatticeCRF,
    fwd: KotohaCharLM,
    rev: KotohaCharLM,
    fusion: FusionParams,
    tokenizer: KotohaCharTokenizer,
    out_path: str | Path,
    q8_linear: bool = True,
    q8_surf: bool = True,
) -> Path:
    """Pack Lite, forward/reverse CharLMs, and fusion into one GGUF v3 file."""
    writer = PureGGUFWriter()
    writer.add_metadata("general.architecture", "kotoha-standard")
    writer.add_metadata("general.name", "kotoha-standard")
    writer.add_metadata("general.alignment", writer.alignment, GGUFValueType.UINT32)
    writer.add_metadata("kotoha.version", 1, GGUFValueType.UINT32)
    writer.add_metadata(
        "kotoha.config",
        json.dumps(
            {
                "lite": asdict(lite.config),
                "fwd": asdict(fwd.config),
                "rev": asdict(rev.config),
                "fusion_width": FusionParams.WIDTH,
            },
            sort_keys=True,
        ),
    )
    writer.add_metadata("tokenizer.ggml.tokens", list(tokenizer.tokens))
    writer.add_metadata("tokenizer.ggml.bos_token_id", tokenizer.bos_id, GGUFValueType.UINT32)
    writer.add_metadata("tokenizer.ggml.eos_token_id", tokenizer.eos_id, GGUFValueType.UINT32)
    writer.add_metadata("tokenizer.ggml.padding_token_id", tokenizer.pad_id, GGUFValueType.UINT32)
    writer.add_metadata("tokenizer.ggml.unknown_token_id", tokenizer.unk_id, GGUFValueType.UINT32)
    _add_model_tensors(writer, lite, "lite", quantize_linear=q8_linear, quantize_surf=q8_surf)
    _add_model_tensors(writer, fwd, "fwd", quantize_linear=q8_linear, quantize_surf=False)
    _add_model_tensors(writer, rev, "rev", quantize_linear=q8_linear, quantize_surf=False)
    writer.add_tensor("fusion.weights", fusion.weights.detach().cpu().numpy().reshape(-1), "F32")
    out_path = Path(out_path)
    writer.write(out_path)
    return out_path
