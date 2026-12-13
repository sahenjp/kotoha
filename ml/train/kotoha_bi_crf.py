"""From-scratch tokenizer, lattice CRF, decoders, and GGUF export for Kotoha-Lite."""

from __future__ import annotations

import json
import math
import struct
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

APP_DOMAINS = ("generic", "code", "mail", "chat", "browser", "search", "terminal", "doc")

TOKEN_BOS = "[BOS]"
TOKEN_SEP = "[SEP]"
TOKEN_EOS = "[EOS]"
TOKEN_PAD = "[PAD]"
TOKEN_UNK = "[UNK]"
SPECIAL_TOKENS = (TOKEN_BOS, TOKEN_SEP, TOKEN_EOS, TOKEN_PAD, TOKEN_UNK)
APP_TOKENS = tuple(f"[APP:{domain}]" for domain in APP_DOMAINS)
BYTE_TOKENS = tuple(f"<byte{index}>" for index in range(256))
BASE_TOKENS = (*SPECIAL_TOKENS, *APP_TOKENS, *BYTE_TOKENS)
BOS_ID = 0
SEP_ID = 1
EOS_ID = 2
PAD_ID = 3
UNK_ID = 4
FIRST_CHAR_ID = len(BASE_TOKENS)
DEFAULT_VOCAB_SIZE = 6144
MASK64 = 0xFFFFFFFFFFFFFFFF
FNV1A_OFFSET = 14695981039346656037
FNV1A_PRIME = 1099511628211
SPLITMIX_SEED = 0x9E3779B97F4A7C15
NEG_INF = float("-inf")


def fnv1a_64(data: bytes) -> int:
    """64-bit FNV-1a with unsigned wraparound after every byte."""
    value = FNV1A_OFFSET
    for byte in data:
        value ^= byte
        value = (value * FNV1A_PRIME) & MASK64
    return value


def splitmix64(value: int) -> int:
    """SplitMix64 finalizer, with all arithmetic reduced modulo 2^64."""
    value &= MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def deterministic_surface_hashes(surface: str, buckets: int = 262139) -> tuple[int, int]:
    """Return the exact runtime surface hashes.

    The C++ runtime must reproduce these formulas bit-for-bit::

        h64 = 14695981039346656037
        for byte in utf8(surface):
            h64 = ((h64 xor byte) * 1099511628211) mod 2^64
        mixed = splitmix64(h64 xor 0x9E3779B97F4A7C15)
        h1 = h64 mod buckets
        h2 = mixed mod buckets

    ``splitmix64(x)`` is the standard three-round finalizer using multipliers
    ``0xBF58476D1CE4E5B9`` and ``0x94D049BB133111EB`` followed by the final
    xor-shift of 31. Every multiplication and xor-shift is masked to uint64.
    """
    if buckets <= 0:
        raise ValueError("buckets must be positive")
    first = fnv1a_64(surface.encode("utf-8"))
    second = splitmix64(first ^ SPLITMIX_SEED)
    return first % buckets, second % buckets


class KotohaCharTokenizer:
    """Character tokenizer with deterministic UTF-8 byte fallback.

    Token IDs 0..4 are BOS/SEP/EOS/PAD/UNK, IDs 5..12 are application-domain
    tokens, IDs 13..268 are the 256 byte fallback tokens, and the remaining IDs
    are single Unicode characters in deterministic vocabulary order.
    """

    def __init__(self, vocab_chars: Sequence[str] | None = None):
        chars: list[str] = []
        seen: set[str] = set()
        for char in vocab_chars or ():
            if len(char) != 1:
                raise ValueError(f"vocabulary entries must be single characters: {char!r}")
            if char not in seen:
                seen.add(char)
                chars.append(char)
        self.tokens: tuple[str, ...] = (*BASE_TOKENS, *chars)
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.byte_ids = tuple(self.token_to_id[token] for token in BYTE_TOKENS)
        self.app_ids = {domain: self.token_to_id[f"[APP:{domain}]"] for domain in APP_DOMAINS}

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def sep_id(self) -> int:
        return SEP_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    def token_id(self, token: str) -> int:
        return self.token_to_id[token]

    def app_token_id(self, app_domain: str) -> int:
        if app_domain not in self.app_ids:
            raise ValueError(f"unknown application domain {app_domain!r}")
        return self.app_ids[app_domain]

    def encode_text(self, text: str) -> list[int]:
        """Encode characters, falling back to their UTF-8 byte tokens.

        A character absent from the character vocabulary therefore never needs
        UNK: each byte of its UTF-8 representation has a stable token.
        """
        ids: list[int] = []
        for char in text:
            direct = self.token_to_id.get(char)
            if direct is not None:
                ids.append(direct)
            else:
                ids.extend(self.byte_ids[byte] for byte in char.encode("utf-8"))
        return ids

    def decode_tokens(self, ids: Sequence[int]) -> str:
        """Decode tokens, reconstructing UTF-8 byte-fallback sequences when valid."""
        parts: list[str] = []
        pending = bytearray()
        for token_id in ids:
            token = self.tokens[int(token_id)]
            if token.startswith("<byte") and token.endswith(">"):
                pending.append(int(token[5:-1]))
                continue
            if pending:
                parts.append(bytes(pending).decode("utf-8", errors="replace"))
                pending.clear()
            if token in SPECIAL_TOKENS or token.startswith("[APP:"):
                parts.append(token)
            else:
                parts.append(token)
        if pending:
            parts.append(bytes(pending).decode("utf-8", errors="replace"))
        return "".join(parts)

    def encode_lite_input(
        self,
        reading_kata: str,
        left_context: str = "",
        app_domain: str = "generic",
        max_ctx: int = 64,
        max_read: int = 128,
    ) -> tuple[list[int], int, list[int]]:
        """Encode a lattice-scoring input.

        Returns ``(ids, read_start_idx, read_char_positions)``. The position
        list has one entry per retained reading-character boundary, including
        the final end boundary. Boundary ``i`` is the first token emitted for
        reading character ``i``; when a character falls back to multiple byte
        tokens, later boundaries naturally point after all of those bytes. If
        ``max_read`` truncates the sequence, truncation happens at a complete
        character boundary so every returned position remains exact.
        """
        if max_ctx < 0 or max_read < 1:
            raise ValueError("max_ctx must be nonnegative and max_read positive")
        app_id = self.app_token_id(app_domain)
        context_ids = self.encode_text(left_context)
        context_tail = context_ids[-max_ctx:] if max_ctx else []
        prefix = [BOS_ID, app_id, *context_tail, SEP_ID]
        read_start_idx = len(prefix)

        reading_ids: list[int] = []
        relative_positions: list[int] = []
        for char in reading_kata:
            piece: list[int] = []
            direct = self.token_to_id.get(char)
            if direct is not None:
                piece.append(direct)
            else:
                piece.extend(self.byte_ids[byte] for byte in char.encode("utf-8"))
            if len(reading_ids) + len(piece) > max_read:
                break
            relative_positions.append(len(reading_ids))
            reading_ids.extend(piece)
        relative_positions.append(len(reading_ids))

        ids = [*prefix, *reading_ids, EOS_ID]
        positions = [read_start_idx + position for position in relative_positions]
        return ids, read_start_idx, positions

    def build_char_lm_prompt(
        self,
        left_context: str = "",
        app_domain: str = "generic",
        max_ctx: int = 64,
    ) -> list[int]:
        context_tail = self.encode_text(left_context)[-max_ctx:] if max_ctx else []
        return [BOS_ID, self.app_token_id(app_domain), *context_tail, SEP_ID]

    def save(self, path: str | Path) -> None:
        payload = {"format": "kotoha-char-tokenizer-v1", "vocab_chars": list(self.tokens[FIRST_CHAR_ID:])}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "KotohaCharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "kotoha-char-tokenizer-v1":
            raise ValueError("not a kotoha-char-tokenizer-v1 file")
        chars = payload.get("vocab_chars")
        if not isinstance(chars, list) or not all(isinstance(char, str) for char in chars):
            raise ValueError("tokenizer JSON has invalid vocab_chars")
        return cls(chars)

    @classmethod
    def build_vocab_from_texts(
        cls,
        texts: Iterable[str],
        max_vocab: int = DEFAULT_VOCAB_SIZE,
    ) -> "KotohaCharTokenizer":
        if max_vocab < len(BASE_TOKENS):
            raise ValueError(f"max_vocab must be at least {len(BASE_TOKENS)}")
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(text)
        capacity = max_vocab - len(BASE_TOKENS)
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return cls([char for char, _count in ranked[:capacity]])


def build_vocab_from_texts(texts: Iterable[str], max_vocab: int = DEFAULT_VOCAB_SIZE) -> KotohaCharTokenizer:
    return KotohaCharTokenizer.build_vocab_from_texts(texts, max_vocab=max_vocab)


@dataclass(frozen=True)
class LiteConfig:
    vocab_size: int = 6144
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 768
    span_dim: int = 192
    trans_rank: int = 32
    surf_buckets: int = 262139
    surf_dim: int = 64
    pos_buckets: int = 2688
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    cost_aug_weight: float = 1.0
    max_span_len: int = 16


@dataclass
class LatticeBatch:
    input_ids: Tensor
    attn_mask: Tensor
    read_pos: Tensor
    node_start_char: Tensor
    node_end_char: Tensor
    node_valid: Tensor
    node_surf_h1: Tensor
    node_surf_h2: Tensor
    node_lid: Tensor
    node_rid: Tensor
    node_scalar_feats: Tensor
    edge_src: Tensor
    edge_dst: Tensor
    edge_valid: Tensor
    edge_conn_cost: Tensor
    gold_node_mask: Tensor
    gold_edge_mask: Tensor


@dataclass
class LatticeScores:
    unary: Tensor
    trans: Tensor
    node_valid: Tensor
    edge_valid: Tensor
    node_start: Tensor
    node_end: Tensor
    edge_src: Tensor
    edge_dst: Tensor
    gold_node: Tensor
    gold_edge: Tensor
    read_length: int
    read_lengths: Tensor


@dataclass
class CRFOutput:
    loss: Tensor
    logZ: Tensor
    score_gold: Tensor
    logZ_aug: Tensor
    unary: Tensor
    trans: Tensor
    node_valid: Tensor
    edge_valid: Tensor
    lattice_losses: Tensor


@dataclass
class Marginals:
    node: Tensor
    edge: Tensor
    logZ: Tensor
    temperature: float

    def __iter__(self):
        yield self.node
        yield self.edge


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, values: Tensor) -> Tensor:
        scale = torch.rsqrt(values.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (values.float() * scale).type_as(values) * self.weight


def rotate_half(values: Tensor) -> Tensor:
    half = values.shape[-1] // 2
    return torch.cat((-values[..., half:], values[..., :half]), dim=-1)


def rope_cos_sin(
    positions: Tensor,
    dim: int,
    theta: float,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    if dim % 2:
        raise ValueError("RoPE dimension must be even")
    inv_freq = theta ** (-torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim)
    angles = positions.to(torch.float32).unsqueeze(-1) * inv_freq
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply half-pair rotary embeddings to ``[batch, heads, time, dim]``."""
    half = values.shape[-1] // 2
    first = values[..., :half]
    second = values[..., half:]
    rotated_first = first * cos - second * sin
    rotated_second = second * cos + first * sin
    return torch.cat((rotated_first, rotated_second), dim=-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, config: LiteConfig):
        super().__init__()
        if config.d_model % config.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.rope_theta = config.rope_theta

    def forward(self, values: Tensor, attn_mask: Tensor, causal: bool = False) -> Tensor:
        batch, length, dim = values.shape
        q = self.q_proj(values).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(values).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(values).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        positions = torch.arange(length, device=values.device)
        cos, sin = rope_cos_sin(positions, self.head_dim, self.rope_theta, values.dtype)
        cos = cos.view(1, 1, length, self.head_dim // 2)
        sin = sin.view(1, 1, length, self.head_dim // 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        key_mask = attn_mask.bool().view(batch, 1, 1, length)
        if causal:
            causal_mask = torch.ones(length, length, device=values.device, dtype=torch.bool).tril()
            attention_mask = key_mask & causal_mask.view(1, 1, length, length)
        else:
            attention_mask = key_mask
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        merged = attended.transpose(1, 2).contiguous().view(batch, length, dim)
        return self.o_proj(merged)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, values: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(values)) * self.up_proj(values))


class TransformerBlock(nn.Module):
    def __init__(self, config: LiteConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = MultiHeadAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLU(config.d_model, config.d_ff)

    def forward(self, values: Tensor, attn_mask: Tensor, causal: bool = False) -> Tensor:
        values = values + self.attn(self.attn_norm(values), attn_mask, causal=causal)
        return values + self.ffn(self.ffn_norm(values))


class _ScatterLogSumExp(torch.autograd.Function):
    """Batched logsumexp reduction from ``[B, E]`` into ``[B, N]`` segments."""

    @staticmethod
    def forward(ctx: Any, values: Tensor, index: Tensor, size: int) -> Tensor:
        batch = values.shape[0]
        out = torch.full((batch, size), NEG_INF, device=values.device, dtype=values.dtype)
        safe_index = index.clamp(min=0, max=max(size - 1, 0)).long()
        if values.shape[1] == 0 or size == 0:
            ctx.save_for_backward(values, safe_index, out)
            ctx.size = size
            return out

        finite = torch.isfinite(values)
        finite_values = torch.where(finite, values, torch.full_like(values, NEG_INF))
        maxima = torch.full_like(out, NEG_INF)
        maxima.scatter_reduce_(1, safe_index, finite_values, reduce="amax", include_self=True)
        edge_max = maxima.gather(1, safe_index)
        valid = finite & torch.isfinite(edge_max)
        exponentials = torch.where(valid, torch.exp(finite_values - edge_max), torch.zeros_like(values))
        sums = torch.zeros_like(out)
        sums.scatter_add_(1, safe_index, exponentials)
        has_mass = sums > 0
        stable_max = torch.where(torch.isfinite(maxima), maxima, torch.zeros_like(maxima))
        out = torch.where(has_mass, torch.log(sums.clamp_min(torch.finfo(values.dtype).tiny)) + stable_max, out)
        ctx.save_for_backward(values, safe_index, out)
        ctx.size = size
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        values, index, out = ctx.saved_tensors
        if values.shape[1] == 0:
            return torch.zeros_like(values), None, None
        segment_out = out.gather(1, index)
        finite = torch.isfinite(values) & torch.isfinite(segment_out)
        probabilities = torch.where(finite, torch.exp(values - segment_out), torch.zeros_like(values))
        grad_values = probabilities * grad_out.gather(1, index)
        return grad_values, None, None


def scatter_logsumexp(values: Tensor, index: Tensor, size: int) -> Tensor:
    return _ScatterLogSumExp.apply(values, index, size)


def _batched_time_gather(values: Tensor, index: Tensor) -> Tensor:
    """Gather ``values[B, T, C]`` at integer ``index[B, N]`` positions."""
    clamped = index.clamp(min=0, max=values.shape[1] - 1).long()
    return torch.gather(values, 1, clamped.unsqueeze(-1).expand(*clamped.shape, values.shape[-1]))


def coerce_lattice_batch(dag: LatticeBatch | Mapping[str, Tensor]) -> LatticeBatch:
    if isinstance(dag, LatticeBatch):
        return dag
    if isinstance(dag, Mapping):
        names = LatticeBatch.__dataclass_fields__
        values = {}
        for name in names:
            key = "attention_mask" if name == "attn_mask" and "attention_mask" in dag else name
            if key not in dag:
                raise KeyError(f"lattice batch missing {name!r}")
            values[name] = dag[key]
        return LatticeBatch(**values)
    raise TypeError("dag must be a LatticeBatch or a mapping of tensor fields")


class BiLatticeCRF(nn.Module):
    """Bidirectional lattice encoder with an exact semi-Markov CRF objective."""

    def __init__(self, config: LiteConfig | None = None):
        super().__init__()
        self.config = config or LiteConfig()
        cfg = self.config
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        self.span_start = nn.Linear(cfg.d_model, cfg.span_dim, bias=False)
        self.span_end = nn.Linear(cfg.d_model, cfg.span_dim, bias=False)
        self.span_len_emb = nn.Embedding(cfg.max_span_len + 1, cfg.span_dim)
        self.span_norm = RMSNorm(cfg.span_dim, cfg.norm_eps)

        self.surf_emb = nn.Embedding(cfg.surf_buckets, cfg.surf_dim)
        self.lid_emb = nn.Embedding(cfg.pos_buckets, cfg.surf_dim)
        self.rid_emb = nn.Embedding(cfg.pos_buckets, cfg.surf_dim)
        self.node_proj = nn.Linear(cfg.surf_dim * 3 + 4, cfg.span_dim, bias=False)
        self.unary_v = nn.Parameter(torch.randn(cfg.span_dim) * 0.02)
        self.unary_scale = nn.Parameter(torch.ones(2))
        self.conn_scale = nn.Parameter(torch.ones(()))

        transition_in = cfg.surf_dim + cfg.d_model + cfg.surf_dim
        self.trans_u = nn.Linear(transition_in, cfg.trans_rank, bias=False)
        self.trans_v = nn.Linear(transition_in, cfg.trans_rank, bias=False)
        self.register_buffer("cost_scale", torch.tensor(1.0 / 1000.0), persistent=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.surf_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lid_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.rid_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.span_len_emb.weight, mean=0.0, std=0.02)

    @property
    def device(self) -> torch.device:
        return self.token_emb.weight.device

    def trunk(self, input_ids: Tensor, attn_mask: Tensor) -> Tensor:
        values = self.token_emb(input_ids.long())
        for layer in self.layers:
            values = layer(values, attn_mask, causal=False)
        return self.final_norm(values)

    def _prepare(self, dag: LatticeBatch | Mapping[str, Tensor]) -> LatticeBatch:
        batch = coerce_lattice_batch(dag)
        device = self.device
        tensors = {}
        for name in LatticeBatch.__dataclass_fields__:
            value = getattr(batch, name)
            if not isinstance(value, Tensor):
                value = torch.as_tensor(value)
            tensors[name] = value.to(device)
        prepared = LatticeBatch(**tensors)
        if prepared.input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        if prepared.attn_mask.shape != prepared.input_ids.shape:
            raise ValueError("attn_mask must match input_ids")
        if prepared.read_pos.ndim != 2 or prepared.read_pos.shape[0] != prepared.input_ids.shape[0]:
            raise ValueError("read_pos must have shape [batch, reading_boundaries]")
        if prepared.read_pos.shape[1] < 2:
            raise ValueError("read_pos must include start and final reading boundaries")
        batch_size = prepared.input_ids.shape[0]
        node_names = (
            "node_start_char", "node_end_char", "node_valid", "node_surf_h1",
            "node_surf_h2", "node_lid", "node_rid", "gold_node_mask",
        )
        node_shape = prepared.node_start_char.shape
        if len(node_shape) != 2 or node_shape[0] != batch_size:
            raise ValueError("node tensors must have shape [batch, nodes]")
        if any(getattr(prepared, name).shape != node_shape for name in node_names):
            raise ValueError("node tensor shapes are inconsistent")
        if prepared.node_scalar_feats.shape != (*node_shape, 4):
            raise ValueError("node_scalar_feats must have shape [batch, nodes, 4]")
        edge_shape = prepared.edge_src.shape
        if len(edge_shape) != 2 or edge_shape[0] != batch_size:
            raise ValueError("edge tensors must have shape [batch, edges]")
        edge_names = ("edge_dst", "edge_valid", "edge_conn_cost", "gold_edge_mask")
        if any(getattr(prepared, name).shape != edge_shape for name in edge_names):
            raise ValueError("edge tensor shapes are inconsistent")
        return prepared

    def score(self, dag: LatticeBatch | Mapping[str, Tensor]) -> LatticeScores:
        """Compute all node unary and edge transition potentials."""
        batch = self._prepare(dag)
        cfg = self.config
        input_ids = batch.input_ids.long()
        attn_mask = batch.attn_mask.bool()
        read_pos = batch.read_pos.long().clamp(min=0, max=input_ids.shape[1] - 1)
        hidden = self.trunk(input_ids, attn_mask)
        h_read = _batched_time_gather(hidden, read_pos)
        read_length = read_pos.shape[1] - 1

        start = batch.node_start_char.long().clamp(min=0, max=read_length)
        end = batch.node_end_char.long().clamp(min=0, max=read_length)
        raw_node_valid = batch.node_valid.bool()
        raw_end = batch.node_end_char.long().masked_fill(~raw_node_valid, 0)
        inferred_lengths = raw_end.max(dim=1).values.clamp(min=0, max=read_length)
        # Padded batches may contain different reading lengths. A complete
        # lattice always has at least one valid node ending at its own final
        # character, so that maximum is the per-example end boundary even when
        # read_pos itself was padded to a wider batch maximum.
        read_lengths = torch.where(
            raw_node_valid.any(dim=1),
            inferred_lengths,
            torch.full_like(inferred_lengths, read_length),
        )
        node_valid = (
            raw_node_valid
            & (end > start)
            & (batch.node_end_char.long() <= read_length)
            & (batch.node_end_char.long() <= read_lengths.unsqueeze(1))
        )
        span_len = (end - start).clamp(min=1, max=cfg.max_span_len)
        start_hidden = _batched_time_gather(h_read, start)
        end_hidden = _batched_time_gather(h_read, (end - 1).clamp(min=0))
        z_span = self.span_norm(
            self.span_start(start_hidden)
            + self.span_end(end_hidden)
            + self.span_len_emb(span_len)
        )

        h1 = batch.node_surf_h1.long().remainder(cfg.surf_buckets)
        h2 = batch.node_surf_h2.long().remainder(cfg.surf_buckets)
        surf = self.surf_emb(h1) + self.surf_emb(h2)
        lid = self.lid_emb(batch.node_lid.long().remainder(cfg.pos_buckets))
        rid = self.rid_emb(batch.node_rid.long().remainder(cfg.pos_buckets))
        scalar_feats = batch.node_scalar_feats.to(hidden.dtype)
        f_node = F.silu(self.node_proj(torch.cat((surf, lid, rid, scalar_feats), dim=-1)))

        dot = (z_span * f_node).sum(dim=-1) / math.sqrt(cfg.span_dim)
        nonlinear = (F.silu(z_span + f_node) * self.unary_v).sum(dim=-1) * self.unary_scale[0]
        word_cost_scaled = scalar_feats[..., 0] * self.cost_scale
        unary = dot + nonlinear + (-word_cost_scaled) * self.unary_scale[1]

        edge_src_raw = batch.edge_src.long()
        edge_dst_raw = batch.edge_dst.long()
        edge_count = edge_src_raw.shape[1] if edge_src_raw.ndim == 2 else 0
        node_count = start.shape[1]
        if edge_count:
            src_in = (edge_src_raw >= 0) & (edge_src_raw < node_count)
            dst_in = (edge_dst_raw >= 0) & (edge_dst_raw < node_count)
            edge_src = edge_src_raw.clamp(min=0, max=max(node_count - 1, 0))
            edge_dst = edge_dst_raw.clamp(min=0, max=max(node_count - 1, 0))
            src_valid = torch.gather(node_valid, 1, edge_src)
            dst_valid = torch.gather(node_valid, 1, edge_dst)
            src_end = torch.gather(end, 1, edge_src)
            dst_start = torch.gather(start, 1, edge_dst)
            edge_valid = batch.edge_valid.bool() & src_in & dst_in & src_valid & dst_valid & (src_end == dst_start)

            boundary = src_end.clamp(min=0, max=read_length)
            left_pos = (boundary - 1).clamp(min=0)
            left_hidden = _batched_time_gather(h_read, left_pos)
            sep_pos = (read_pos[:, 0] - 1).clamp(min=0, max=input_ids.shape[1] - 1)
            sep_hidden = torch.gather(
                hidden,
                1,
                sep_pos.view(-1, 1, 1).expand(-1, 1, hidden.shape[-1]),
            ).squeeze(1)
            left_hidden = torch.where((boundary == 0).unsqueeze(-1), sep_hidden.unsqueeze(1), left_hidden)
            right_hidden = _batched_time_gather(h_read, boundary)

            surf_src = torch.gather(surf, 1, edge_src.unsqueeze(-1).expand(*edge_src.shape, cfg.surf_dim))
            surf_dst = torch.gather(surf, 1, edge_dst.unsqueeze(-1).expand(*edge_dst.shape, cfg.surf_dim))
            rid_src = torch.gather(rid, 1, edge_src.unsqueeze(-1).expand(*edge_src.shape, cfg.surf_dim))
            lid_dst = torch.gather(lid, 1, edge_dst.unsqueeze(-1).expand(*edge_dst.shape, cfg.surf_dim))
            u_vec = self.trans_u(torch.cat((surf_src, left_hidden, rid_src), dim=-1))
            v_vec = self.trans_v(torch.cat((surf_dst, right_hidden, lid_dst), dim=-1))
            conn_cost_scaled = batch.edge_conn_cost.to(hidden.dtype) * self.cost_scale
            trans = (u_vec * v_vec).sum(dim=-1) / math.sqrt(cfg.trans_rank) + (-conn_cost_scaled) * self.conn_scale
        else:
            edge_src = edge_src_raw
            edge_dst = edge_dst_raw
            edge_valid = batch.edge_valid.bool()
            trans = torch.zeros_like(batch.edge_conn_cost, dtype=hidden.dtype)

        return LatticeScores(
            unary=unary,
            trans=trans,
            node_valid=node_valid,
            edge_valid=edge_valid,
            node_start=start,
            node_end=end,
            edge_src=edge_src,
            edge_dst=edge_dst,
            gold_node=batch.gold_node_mask.bool() & node_valid,
            gold_edge=batch.gold_edge_mask.bool() & edge_valid,
            read_length=read_length,
            read_lengths=read_lengths,
        )

    @staticmethod
    def semi_markov_logZ(
        unary: Tensor,
        trans: Tensor,
        node_start: Tensor,
        node_end: Tensor,
        node_valid: Tensor,
        edge_src: Tensor,
        edge_dst: Tensor,
        edge_valid: Tensor,
        read_length: int,
        read_lengths: Tensor | None = None,
    ) -> Tensor:
        """Exact edge-aware forward recurrence over character boundaries.

        ``node_alpha[v]`` is the log-score of every partial path whose final
        node is ``v``. Because edge scores are accumulated before the node-level
        logsumexp, multiple edges meeting at one character never double-count
        their distinct transition potentials.
        """
        unary = unary.float()
        trans = trans.float()
        batch_size, node_count = unary.shape
        edge_count = trans.shape[1]
        device = unary.device
        if read_lengths is None:
            read_lengths = torch.full((batch_size,), read_length, device=device, dtype=torch.long)
        else:
            read_lengths = read_lengths.to(device=device, dtype=torch.long).clamp(min=0, max=read_length)
        node_alpha = torch.full((batch_size, node_count), NEG_INF, device=device, dtype=unary.dtype)
        if edge_count:
            safe_src = edge_src.long().clamp(min=0, max=max(node_count - 1, 0))
            safe_dst = edge_dst.long().clamp(min=0, max=max(node_count - 1, 0))
            dst_end = torch.gather(node_end, 1, safe_dst)
        else:
            safe_src = edge_src.long()
            safe_dst = edge_dst.long()
            dst_end = torch.zeros_like(edge_dst, dtype=torch.long)

        zero_batch = torch.zeros(batch_size, device=device, dtype=unary.dtype)
        for char_pos in range(1, read_length + 1):
            if edge_count:
                src_alpha = torch.gather(node_alpha, 1, safe_src)
                step_edges = edge_valid & (dst_end == char_pos)
                edge_values = torch.where(
                    step_edges,
                    src_alpha + trans,
                    torch.full_like(trans, NEG_INF),
                )
                incoming = scatter_logsumexp(edge_values, safe_dst, node_count)
            else:
                incoming = torch.full_like(unary, NEG_INF)
            direct = node_valid & (node_start == 0)
            arrival = torch.where(direct, zero_batch.unsqueeze(1), incoming)
            candidate_alpha = unary + arrival
            active = node_valid & (node_end == char_pos)
            node_alpha = torch.where(active, candidate_alpha, node_alpha)

        final_boundary = node_end == read_lengths.unsqueeze(1)
        final = torch.where(
            node_valid & final_boundary,
            node_alpha,
            torch.full_like(node_alpha, NEG_INF),
        )
        return torch.logsumexp(final, dim=1)

    def forward(self, dag: LatticeBatch | Mapping[str, Tensor]) -> CRFOutput:
        scores = self.score(dag)
        log_z = self.semi_markov_logZ(
            scores.unary,
            scores.trans,
            scores.node_start,
            scores.node_end,
            scores.node_valid,
            scores.edge_src,
            scores.edge_dst,
            scores.edge_valid,
            scores.read_length,
            scores.read_lengths,
        )
        augmentation = (
            self.config.cost_aug_weight
            * (~scores.gold_node).to(scores.unary.dtype)
            * scores.node_valid.to(scores.unary.dtype)
        )
        unary_aug = scores.unary + augmentation
        log_z_aug = self.semi_markov_logZ(
            unary_aug,
            scores.trans,
            scores.node_start,
            scores.node_end,
            scores.node_valid,
            scores.edge_src,
            scores.edge_dst,
            scores.edge_valid,
            scores.read_length,
            scores.read_lengths,
        )
        unary_f = scores.unary.float()
        trans_f = scores.trans.float()
        score_gold = (unary_f * scores.gold_node.to(torch.float32)).sum(dim=1)
        score_gold = score_gold + (trans_f * scores.gold_edge.to(torch.float32)).sum(dim=1)
        lattice_losses = (log_z_aug - score_gold) + 0.5 * (log_z - score_gold)
        return CRFOutput(
            loss=lattice_losses.mean(),
            logZ=log_z,
            score_gold=score_gold,
            logZ_aug=log_z_aug,
            unary=scores.unary,
            trans=scores.trans,
            node_valid=scores.node_valid,
            edge_valid=scores.edge_valid,
            lattice_losses=lattice_losses,
        )

    def forward_backward_marginals(
        self,
        dag: LatticeBatch | Mapping[str, Tensor],
        temperature: float = 1.25,
    ) -> Marginals:
        """Exact posterior node/edge marginals obtained by differentiating logZ."""
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError("temperature must be positive and finite")
        scores = self.score(dag)
        with torch.enable_grad():
            unary = (scores.unary.detach() / temperature).requires_grad_(True)
            trans = (scores.trans.detach() / temperature).requires_grad_(True)
            log_z = self.semi_markov_logZ(
                unary,
                trans,
                scores.node_start,
                scores.node_end,
                scores.node_valid,
                scores.edge_src,
                scores.edge_dst,
                scores.edge_valid,
                scores.read_length,
                scores.read_lengths,
            )
            if trans.shape[1]:
                node_grad, edge_grad = torch.autograd.grad(log_z.sum(), (unary, trans))
            else:
                node_grad = torch.autograd.grad(log_z.sum(), unary)[0]
                edge_grad = torch.zeros_like(trans)
        return Marginals(node=node_grad, edge=edge_grad, logZ=log_z.detach(), temperature=temperature)

    def _numpy_scores(self, dag: LatticeBatch | Mapping[str, Tensor]) -> tuple[LatticeScores, dict[str, np.ndarray]]:
        with torch.no_grad():
            scores = self.score(dag)
        arrays = {
            "unary": scores.unary.detach().cpu().numpy(),
            "trans": scores.trans.detach().cpu().numpy(),
            "start": scores.node_start.detach().cpu().numpy(),
            "end": scores.node_end.detach().cpu().numpy(),
            "node_valid": scores.node_valid.detach().cpu().numpy(),
            "edge_src": scores.edge_src.detach().cpu().numpy(),
            "edge_dst": scores.edge_dst.detach().cpu().numpy(),
            "edge_valid": scores.edge_valid.detach().cpu().numpy(),
            "read_lengths": scores.read_lengths.detach().cpu().numpy(),
        }
        return scores, arrays

    @staticmethod
    def _edge_arrays(
        arrays: dict[str, np.ndarray],
        item: int,
        node_mask: np.ndarray | None = None,
        edge_mask: np.ndarray | None = None,
    ) -> tuple[list[int], list[list[int]], list[int]]:
        valid_nodes = arrays["node_valid"][item].astype(bool)
        if node_mask is not None:
            valid_nodes &= node_mask
        valid_edges = arrays["edge_valid"][item].astype(bool)
        if edge_mask is not None:
            valid_edges &= edge_mask
        incoming: list[list[int]] = [[] for _ in range(arrays["end"].shape[1])]
        for edge_index in np.flatnonzero(valid_edges):
            src = int(arrays["edge_src"][item, edge_index])
            dst = int(arrays["edge_dst"][item, edge_index])
            if valid_nodes[src] and valid_nodes[dst]:
                incoming[dst].append(int(edge_index))
        order = sorted(
            np.flatnonzero(valid_nodes),
            key=lambda node: (int(arrays["end"][item, node]), int(arrays["start"][item, node]), int(node)),
        )
        return [int(node) for node in order], incoming, [int(edge) for edge in np.flatnonzero(valid_edges)]

    def viterbi_decode(self, dag: LatticeBatch | Mapping[str, Tensor]) -> list[dict[str, Any]]:
        """Exact highest-scoring lattice path for every batch element."""
        scores, arrays = self._numpy_scores(dag)
        results: list[dict[str, Any]] = []
        for item in range(arrays["unary"].shape[0]):
            order, incoming, _valid_edges = self._edge_arrays(arrays, item)
            node_best = np.full(arrays["unary"].shape[1], -np.inf, dtype=np.float64)
            parent: dict[int, tuple[int | None, int | None]] = {}
            for node in order:
                start = int(arrays["start"][item, node])
                best = -np.inf
                best_parent: tuple[int | None, int | None] = (None, None)
                if start == 0:
                    best = 0.0
                for edge_index in incoming[node]:
                    src = int(arrays["edge_src"][item, edge_index])
                    value = node_best[src] + float(arrays["trans"][item, edge_index])
                    if value > best:
                        best = float(value)
                        best_parent = (src, edge_index)
                if math.isfinite(best):
                    node_best[node] = best + float(arrays["unary"][item, node])
                    parent[node] = best_parent
            final_nodes = [
                node
                for node in order
                if int(arrays["end"][item, node]) == int(arrays["read_lengths"][item]) and math.isfinite(node_best[node])
            ]
            if not final_nodes:
                results.append({"nodes": [], "edges": [], "spans": [], "score": NEG_INF})
                continue
            final_node = max(final_nodes, key=lambda node: (node_best[node], -node))
            nodes: list[int] = []
            edges: list[int] = []
            cursor: int | None = int(final_node)
            while cursor is not None:
                nodes.append(cursor)
                previous, edge_index = parent[cursor]
                if edge_index is not None:
                    edges.append(edge_index)
                cursor = previous
            nodes.reverse()
            edges.reverse()
            spans = [
                [int(arrays["start"][item, node]), int(arrays["end"][item, node])]
                for node in nodes
            ]
            results.append({
                "nodes": nodes,
                "edges": edges,
                "spans": spans,
                "score": float(node_best[final_node]),
            })
        return results

    def _kbest_decode_arrays(
        self,
        arrays: dict[str, np.ndarray],
        item: int,
        read_length: int,
        k: int,
        node_mask: np.ndarray | None = None,
        edge_mask: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        order, incoming, _valid_edges = self._edge_arrays(arrays, item, node_mask, edge_mask)
        states: dict[int, list[tuple[float, int | None, int | None, int | None]]] = {}
        for node in order:
            candidates: list[tuple[float, int | None, int | None, int | None]] = []
            if int(arrays["start"][item, node]) == 0:
                candidates.append((float(arrays["unary"][item, node]), None, None, None))
            for edge_index in incoming[node]:
                src = int(arrays["edge_src"][item, edge_index])
                for rank, state in enumerate(states.get(src, ())):
                    candidates.append((
                        state[0] + float(arrays["trans"][item, edge_index]) + float(arrays["unary"][item, node]),
                        src,
                        rank,
                        edge_index,
                    ))
            candidates.sort(key=lambda state: (-state[0], state[3] if state[3] is not None else -1))
            states[node] = candidates[:k]

        final_states: list[tuple[float, int, int]] = []
        for node in order:
            if int(arrays["end"][item, node]) == read_length:
                final_states.extend((state[0], node, rank) for rank, state in enumerate(states.get(node, ())))
        final_states.sort(key=lambda state: (-state[0], state[1], state[2]))
        decoded: list[dict[str, Any]] = []
        for total, node, rank in final_states[:k]:
            nodes: list[int] = []
            edges: list[int] = []
            cursor_node: int | None = node
            cursor_rank: int | None = rank
            while cursor_node is not None and cursor_rank is not None:
                nodes.append(cursor_node)
                state = states[cursor_node][cursor_rank]
                _score, previous, previous_rank, edge_index = state
                if edge_index is not None:
                    edges.append(edge_index)
                cursor_node, cursor_rank = previous, previous_rank
            nodes.reverse()
            edges.reverse()
            decoded.append({
                "nodes": nodes,
                "edges": edges,
                "spans": [[int(arrays["start"][item, n]), int(arrays["end"][item, n])] for n in nodes],
                "score": float(total),
            })
        return decoded

    def pruned_kbest(
        self,
        dag: LatticeBatch | Mapping[str, Tensor],
        k: int = 32,
        temp: float = 1.25,
        threshold: float = -6.5,
    ) -> list[list[dict[str, Any]]]:
        """K-best decoding after posterior-mass pruning.

        ``threshold`` is a log posterior threshold. Nodes and edges whose exact
        tempered posterior mass is below ``exp(threshold)`` are removed before
        exact k-best dynamic programming. Returned entries also carry the path
        posterior ``logprob`` under the same temperature.
        """
        if k < 1:
            raise ValueError("k must be positive")
        marginals = self.forward_backward_marginals(dag, temperature=temp)
        _scores, arrays = self._numpy_scores(dag)
        node_keep = (marginals.node.detach().cpu().numpy() >= math.exp(threshold))
        edge_keep = (marginals.edge.detach().cpu().numpy() >= math.exp(threshold))
        outputs: list[list[dict[str, Any]]] = []
        log_z = marginals.logZ.detach().cpu().numpy()
        for item in range(arrays["unary"].shape[0]):
            read_length = int(arrays["read_lengths"][item])
            decoded = self._kbest_decode_arrays(
                arrays,
                item,
                read_length,
                k,
                node_mask=node_keep[item],
                edge_mask=edge_keep[item],
            )
            for entry in decoded:
                entry["logprob"] = min(0.0, float(entry["score"] / temp - log_z[item]))
            outputs.append(decoded)
        return outputs


# ---------------------------------------------------------------------------
# Pure-Python GGUF v3 writer
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32


class GGUFTensorType:
    F32 = 0
    F16 = 1
    Q8_0 = 8


GGUF_TENSOR_TYPE_NAMES = {
    GGUFTensorType.F32: "F32",
    GGUFTensorType.F16: "F16",
    GGUFTensorType.Q8_0: "Q8_0",
}


class GGUFValueType:
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


_SIMPLE_VALUE_FORMATS = {
    GGUFValueType.UINT8: ("<B", 1),
    GGUFValueType.INT8: ("<b", 1),
    GGUFValueType.UINT16: ("<H", 2),
    GGUFValueType.INT16: ("<h", 2),
    GGUFValueType.UINT32: ("<I", 4),
    GGUFValueType.INT32: ("<i", 4),
    GGUFValueType.FLOAT32: ("<f", 4),
    GGUFValueType.BOOL: ("<?", 1),
    GGUFValueType.UINT64: ("<Q", 8),
    GGUFValueType.INT64: ("<q", 8),
    GGUFValueType.FLOAT64: ("<d", 8),
}


def _pack_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _infer_value_type(value: Any) -> int:
    if isinstance(value, bool):
        return GGUFValueType.BOOL
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            return GGUFValueType.UINT32
        if value >= 0:
            return GGUFValueType.UINT64
        return GGUFValueType.INT64
    if isinstance(value, float):
        return GGUFValueType.FLOAT32
    if isinstance(value, str):
        return GGUFValueType.STRING
    if isinstance(value, (list, tuple)):
        return GGUFValueType.ARRAY
    raise TypeError(f"unsupported GGUF metadata value type: {type(value).__name__}")


def _pack_metadata_value(value_type: int, value: Any) -> bytes:
    if value_type in _SIMPLE_VALUE_FORMATS:
        fmt, _size = _SIMPLE_VALUE_FORMATS[value_type]
        return struct.pack(fmt, value)
    if value_type == GGUFValueType.STRING:
        return _pack_string(str(value))
    if value_type == GGUFValueType.ARRAY:
        if not isinstance(value, (list, tuple)):
            raise TypeError("GGUF array metadata requires a list or tuple")
        if not value:
            element_type = GGUFValueType.UINT8
        else:
            element_type = _infer_value_type(value[0])
            if element_type == GGUFValueType.ARRAY:
                raise TypeError("nested GGUF metadata arrays are unsupported")
            if any(_infer_value_type(item) != element_type for item in value):
                raise TypeError("GGUF metadata arrays must be homogeneous")
        payload = struct.pack("<IQ", element_type, len(value))
        for item in value:
            payload += _pack_metadata_value(element_type, item)
        return payload
    raise ValueError(f"unsupported GGUF metadata type {value_type}")


def quantize_q8_0(values: np.ndarray) -> bytes:
    """Quantize to upstream ggml ``block_q8_0`` bytes.

    Each block is exactly 34 bytes: a little-endian fp16 scale ``d`` followed
    by 32 signed int8 quants. The reference formula is
    ``d = max(abs(x)) / 127`` and ``q = round_half_away_from_zero(x / d)``.
    """
    array = np.asarray(values, dtype=np.float32)
    if array.ndim >= 2 and array.shape[-1] % 32:
        raise ValueError(
            f"Q8_0 tensor rows need a multiple of 32 elements, got {array.shape[-1]}"
        )
    flat = array.reshape(-1)
    if flat.size % 32:
        raise ValueError(f"Q8_0 tensors need a multiple of 32 elements, got {flat.size}")
    output = bytearray()
    for offset in range(0, flat.size, 32):
        block = flat[offset : offset + 32]
        amax = float(np.max(np.abs(block)))
        delta = amax / 127.0 if amax else 0.0
        scale16 = np.array([delta], dtype="<f2")
        output.extend(scale16.tobytes())
        if delta:
            scaled = block / np.float32(delta)
            rounded = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
            quants = np.clip(rounded, -128, 127).astype("<i1")
        else:
            quants = np.zeros(32, dtype="<i1")
        output.extend(quants.tobytes())
    return bytes(output)


def dequantize_q8_0(data: bytes, element_count: int) -> np.ndarray:
    """Decode canonical ggml Q8_0 blocks; used by round-trip verification."""
    if element_count % 32:
        raise ValueError("element_count must be a multiple of 32")
    expected = element_count // 32 * 34
    if len(data) != expected:
        raise ValueError(f"expected {expected} Q8_0 bytes, got {len(data)}")
    result = np.empty(element_count, dtype=np.float32)
    for block_index, offset in enumerate(range(0, len(data), 34)):
        scale = np.frombuffer(data[offset : offset + 2], dtype="<f2")[0].astype(np.float32)
        quants = np.frombuffer(data[offset + 2 : offset + 34], dtype="<i1").astype(np.float32)
        result[block_index * 32 : (block_index + 1) * 32] = scale * quants
    return result


@dataclass
class _GGUFTensor:
    name: str
    shape: tuple[int, ...]
    tensor_type: int
    data: bytes
    offset: int = 0


class PureGGUFWriter:
    """Small deterministic GGUF v3 writer supporting F32, F16, and Q8_0."""

    def __init__(self, alignment: int = GGUF_ALIGNMENT):
        if alignment < 1 or alignment & (alignment - 1):
            raise ValueError("GGUF alignment must be a positive power of two")
        self.alignment = alignment
        self.metadata: list[tuple[str, int, Any]] = []
        self.tensors: list[_GGUFTensor] = []

    def add_metadata(self, key: str, value: Any, value_type: int | None = None) -> None:
        self.metadata.append((key, _infer_value_type(value) if value_type is None else value_type, value))

    def add_tensor(self, name: str, values: Any, tensor_type: int | str = GGUFTensorType.F32) -> None:
        if isinstance(tensor_type, str):
            inverse = {label: number for number, label in GGUF_TENSOR_TYPE_NAMES.items()}
            if tensor_type not in inverse:
                raise ValueError(f"unsupported tensor type {tensor_type!r}")
            tensor_type = inverse[tensor_type]
        if isinstance(values, torch.Tensor):
            array = values.detach().cpu().numpy()
        else:
            array = np.asarray(values)
        if not np.issubdtype(array.dtype, np.floating):
            array = array.astype(np.float32)
        if array.ndim == 0:
            array = array.reshape(1)
        array = np.ascontiguousarray(array)
        if tensor_type == GGUFTensorType.F32:
            payload = array.astype("<f4", copy=False).tobytes(order="C")
        elif tensor_type == GGUFTensorType.F16:
            payload = array.astype("<f2", copy=False).tobytes(order="C")
        elif tensor_type == GGUFTensorType.Q8_0:
            payload = quantize_q8_0(array.astype(np.float32, copy=False))
        else:
            raise ValueError(f"unsupported tensor type {tensor_type}")
        self.tensors.append(_GGUFTensor(str(name), tuple(int(dim) for dim in array.shape), tensor_type, payload))

    def _tensor_data_size(self, tensor: _GGUFTensor) -> int:
        return len(tensor.data)

    def _header(self) -> bytes:
        payload = bytearray()
        payload.extend(GGUF_MAGIC)
        payload.extend(struct.pack("<I", GGUF_VERSION))
        payload.extend(struct.pack("<Q", len(self.tensors)))
        payload.extend(struct.pack("<Q", len(self.metadata)))
        for key, value_type, value in self.metadata:
            payload.extend(_pack_string(key))
            payload.extend(struct.pack("<I", value_type))
            payload.extend(_pack_metadata_value(value_type, value))
        for tensor in self.tensors:
            payload.extend(_pack_string(tensor.name))
            payload.extend(struct.pack("<I", len(tensor.shape)))
            for dim in reversed(tensor.shape):
                payload.extend(struct.pack("<Q", dim))
            payload.extend(struct.pack("<I", tensor.tensor_type))
            payload.extend(struct.pack("<Q", tensor.offset))
        return bytes(payload)

    def _assign_offsets(self, header_size: int) -> int:
        data_start = (header_size + self.alignment - 1) // self.alignment * self.alignment
        cursor = 0
        for tensor in self.tensors:
            tensor.offset = cursor
            cursor += self._tensor_data_size(tensor)
            cursor = (cursor + self.alignment - 1) // self.alignment * self.alignment
        return data_start

    def write(self, path: str | Path) -> None:
        header = self._header()
        data_start = self._assign_offsets(len(header))
        header = self._header()
        data_start = self._assign_offsets(len(header))
        output = bytearray(header)
        output.extend(b"\x00" * (data_start - len(output)))
        cursor = 0
        for tensor in self.tensors:
            if tensor.offset < cursor:
                raise AssertionError("GGUF tensor offsets overlap")
            output.extend(b"\x00" * (tensor.offset - cursor))
            output.extend(tensor.data)
            cursor = tensor.offset + len(tensor.data)
        padded_end = (cursor + self.alignment - 1) // self.alignment * self.alignment
        output.extend(b"\x00" * (padded_end - cursor))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(bytes(output))


def _exportable_array(tensor: Tensor) -> np.ndarray:
    array = tensor.detach().cpu().numpy()
    if array.ndim == 0:
        array = array.reshape(1)
    return array


def _tensor_export_type(name: str, array: np.ndarray, *, quantize_linear: bool, quantize_surf: bool) -> int:
    if quantize_surf and name.endswith("surf_emb.weight"):
        return GGUFTensorType.Q8_0
    embedding_like = name.endswith("_emb.weight") or name.endswith(".embed.weight")
    if quantize_linear and not embedding_like and array.ndim >= 2 and array.shape[-1] % 32 == 0:
        return GGUFTensorType.Q8_0
    if array.ndim >= 2:
        return GGUFTensorType.F16
    return GGUFTensorType.F32


def _add_model_tensors(
    writer: PureGGUFWriter,
    module: nn.Module,
    prefix: str,
    *,
    quantize_linear: bool,
    quantize_surf: bool,
) -> None:
    for key, tensor in module.state_dict().items():
        if not torch.is_floating_point(tensor):
            continue
        array = _exportable_array(tensor)
        tensor_type = _tensor_export_type(
            f"{prefix}.{key}",
            array,
            quantize_linear=quantize_linear,
            quantize_surf=quantize_surf,
        )
        try:
            writer.add_tensor(f"{prefix}.{key}", array, tensor_type)
        except ValueError:
            # Some concatenated-feature projections intentionally have input
            # widths such as 196. They remain exact F16 rather than violating
            # ggml's 32-element Q8 block alignment.
            writer.add_tensor(f"{prefix}.{key}", array, GGUFTensorType.F16 if array.ndim >= 2 else GGUFTensorType.F32)


def export_lite_gguf(
    model: BiLatticeCRF,
    tokenizer: KotohaCharTokenizer,
    out_path: str | Path,
    q8_surf: bool = True,
) -> Path:
    """Export Kotoha-Lite as a valid aligned GGUF v3 file."""
    writer = PureGGUFWriter()
    cfg = asdict(model.config)
    writer.add_metadata("general.architecture", "kotoha-lite")
    writer.add_metadata("general.name", "kotoha-lite")
    writer.add_metadata("general.alignment", writer.alignment, GGUFValueType.UINT32)
    writer.add_metadata("kotoha.version", 1, GGUFValueType.UINT32)
    writer.add_metadata("kotoha.config", json.dumps(cfg, sort_keys=True))
    writer.add_metadata("tokenizer.ggml.tokens", list(tokenizer.tokens))
    writer.add_metadata("tokenizer.ggml.bos_token_id", tokenizer.bos_id, GGUFValueType.UINT32)
    writer.add_metadata("tokenizer.ggml.eos_token_id", tokenizer.eos_id, GGUFValueType.UINT32)
    writer.add_metadata("tokenizer.ggml.padding_token_id", tokenizer.pad_id, GGUFValueType.UINT32)
    writer.add_metadata("tokenizer.ggml.unknown_token_id", tokenizer.unk_id, GGUFValueType.UINT32)
    _add_model_tensors(writer, model, "lite", quantize_linear=False, quantize_surf=q8_surf)
    out_path = Path(out_path)
    writer.write(out_path)
    return out_path
