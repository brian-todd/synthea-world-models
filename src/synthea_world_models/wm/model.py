"""A small decoder-only transformer.

Pre-norm (RMSNorm), rotary position embeddings, causal attention through
``scaled_dot_product_attention``, GELU MLP, tied input/output embeddings.

Inference uses a static per-row KV cache (``KVCache``): every row has its own length, so
rows from different index times share a batch and a finished row's slot can be refilled
(continuous batching). ``decode_step`` must give the same logits as ``forward`` on the full
sequence; ``tests/test_wm.py`` checks this.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from synthea_world_models.config import ArchConfig


def rope_tables(head_dim: int, length: int, base: float) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    ang = torch.outer(torch.arange(length, dtype=torch.float64), inv)
    return ang.cos().float(), ang.sin().float()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """``x``: (B, H, T, D); ``cos``/``sin`` broadcast to (B, 1, T, D/2)."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h].float(), x[..., h:].float()
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


@dataclass
class KVCache:
    """Keys and values per layer: (L, B, H, context, head_dim)."""

    k: Tensor
    v: Tensor

    @classmethod
    def empty(cls, cfg: ArchConfig, rows: int, device: torch.device, dtype: torch.dtype) -> KVCache:
        hd = cfg.d_model // cfg.n_heads
        shape = (cfg.n_layers, rows, cfg.n_heads, cfg.context_length, hd)
        return cls(
            torch.zeros(shape, device=device, dtype=dtype),
            torch.zeros(shape, device=device, dtype=dtype),
        )

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


class Attention(nn.Module):
    def __init__(self, cfg: ArchConfig) -> None:
        super().__init__()
        self.h = cfg.n_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def _qkv(self, x: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, t, _ = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(  # ty: ignore[invalid-mutable-override]
        self, x: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Causal self-attention over the whole sequence; also returns (k, v) for caching."""
        q, k, v = self._qkv(x, cos, sin)
        p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        b, _, t, _ = y.shape
        return self.proj(y.transpose(1, 2).reshape(b, t, -1)), k, v

    def step(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        pos: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """One new token per row at position ``pos`` (B,).

        Attends to ``cache[:, :, :span]`` where ``mask`` (B, 1, 1, span) marks valid keys.
        """
        q, k, v = self._qkv(x, cos, sin)
        rows = torch.arange(x.shape[0], device=x.device)
        k_cache[rows, :, pos] = k[:, :, 0]
        v_cache[rows, :, pos] = v[:, :, 0]
        span = mask.shape[-1]
        y = F.scaled_dot_product_attention(
            q, k_cache[:, :, :span], v_cache[:, :, :span], attn_mask=mask
        )
        return self.proj(y.transpose(1, 2).reshape(x.shape[0], 1, -1))


class Block(nn.Module):
    def __init__(self, cfg: ArchConfig) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff_mult * cfg.d_model, bias=False),
            nn.GELU(),
            nn.Linear(cfg.d_ff_mult * cfg.d_model, cfg.d_model, bias=False),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(  # ty: ignore[invalid-mutable-override]
        self, x: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        a, k, v = self.attn(self.norm1(x), cos, sin)
        x = x + self.drop(a)
        return x + self.drop(self.mlp(self.norm2(x))), k, v

    def step(
        self, x: Tensor, cos: Tensor, sin: Tensor, kc: Tensor, vc: Tensor, pos: Tensor, mask: Tensor
    ) -> Tensor:
        x = x + self.attn.step(self.norm1(x), cos, sin, kc, vc, pos, mask)
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    cos: Tensor
    sin: Tensor

    def __init__(self, cfg: ArchConfig, vocab_size: int) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads or (cfg.d_model // cfg.n_heads) % 2:
            raise ValueError("d_model must split into heads of even size")
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        layers = [Block(cfg) for _ in range(cfg.n_layers)]
        self.blocks = nn.ModuleList(layers)
        self.layers = layers  # typed view of the same modules
        self.norm = nn.RMSNorm(cfg.d_model)
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.context_length, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("attn.proj.weight", "mlp.2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))
        n = self.n_params()
        if n > cfg.max_params:
            raise ValueError(f"{n:,} parameters exceeds max_params {cfg.max_params:,}")

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def logits(self, h: Tensor) -> Tensor:
        return F.linear(h, self.emb.weight)  # tied embeddings

    def forward(  # ty: ignore[invalid-mutable-override]
        self, ids: Tensor, return_kv: bool = False
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        """Final hidden states (after the last norm), shape (B, T, d), and optionally K/V."""
        t = ids.shape[1]
        if t > self.cfg.context_length:
            raise ValueError(f"sequence of {t} tokens exceeds the context")
        cos, sin = self.cos[None, None, :t], self.sin[None, None, :t]
        x = self.drop(self.emb(ids))
        kv = []
        for block in self.layers:
            x, k, v = block(x, cos, sin)
            if return_kv:
                kv.append((k, v))
        return self.norm(x), kv

    @torch.no_grad()
    def prefill(self, ids: Tensor, cache: KVCache, rows: Tensor) -> None:
        """Run one sequence (1, T) and copy its K/V into every row in ``rows``."""
        _, kv = self.forward(ids, return_kv=True)
        t = ids.shape[1]
        for layer, (k, v) in enumerate(kv):
            cache.k[layer, rows, :, :t] = k.to(cache.k.dtype)
            cache.v[layer, rows, :, :t] = v.to(cache.v.dtype)

    @torch.no_grad()
    def decode_step(
        self, ids: Tensor, pos: Tensor, cache: KVCache, span: int | None = None
    ) -> Tensor:
        """Logits (B, V) for one new token per row; ``ids``/``pos`` are (B,).

        ``span`` (> every ``pos``) bounds the cache positions read; pass it to avoid a sync.
        """
        span = span or int(pos.max().item()) + 1
        mask = (torch.arange(span, device=ids.device)[None, :] <= pos[:, None])[:, None, None, :]
        cos, sin = self.cos[pos][:, None, None, :], self.sin[pos][:, None, None, :]
        x = self.emb(ids)[:, None, :]
        for layer, block in enumerate(self.layers):
            x = block.step(x, cos, sin, cache.k[layer], cache.v[layer], pos, mask)
        return self.logits(self.norm(x))[:, 0]
