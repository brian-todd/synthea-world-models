"""Counter-based sampling noise.

Each simulated future (row) has a 64-bit seed from ``derive_seed(run seed, patient, index
time, sample)``. The Gumbel noise for a row's n-th token is a hash of (seed, n, token id),
so a row's random stream doesn't depend on which other rows share its batch, how many
steps the batch has run, or the GPU's RNG state. Sampling is Gumbel-max:
``argmax(logits / T + G)`` is an exact draw from ``softmax(logits / T)``.

All arithmetic stays in int64 with 32-bit values and multipliers below 2^31, so products
never overflow.
"""

import torch
from torch import Tensor

M32 = 0xFFFFFFFF
C1 = 0x7FEB352D
C2 = 0x5BD1E995
GOLDEN = 0x61C88647  # odd, < 2^31


def fmix32(x: Tensor) -> Tensor:
    x = x ^ (x >> 16)
    x = (x * C1) & M32
    x = x ^ (x >> 15)
    x = (x * C2) & M32
    return x ^ (x >> 16)


def split_seed(seed: int) -> tuple[int, int]:
    return seed & M32, (seed >> 32) & M32


def uniform(seed_lo: Tensor, seed_hi: Tensor, counter: Tensor, n: int) -> Tensor:
    """Uniforms in (0, 1), shape (B, n), from per-row seeds and counters (B,)."""
    a = fmix32(seed_lo ^ fmix32((counter * GOLDEN + seed_hi) & M32))
    j = torch.arange(n, device=a.device, dtype=torch.int64)
    h = fmix32((a[:, None] + j[None, :] * GOLDEN) & M32)
    h = fmix32(h ^ seed_hi[:, None])
    # top 23 bits: (k + 0.5) / 2^23 is exact in float32 (24-bit significand), so u is
    # strictly inside (0, 1); with 24 bits the largest value would round to 1.0
    return ((h >> 9).float() + 0.5) / 2.0**23


def gumbel(seed_lo: Tensor, seed_hi: Tensor, counter: Tensor, n: int) -> Tensor:
    return -torch.log(-torch.log(uniform(seed_lo, seed_hi, counter, n)))


def sample(
    logits: Tensor,
    seed_lo: Tensor,
    seed_hi: Tensor,
    counter: Tensor,
    temperature: float = 1.0,
    banned: Tensor | None = None,
) -> Tensor:
    """One token per row. ``banned`` (V,) bool marks structurally impossible tokens."""
    z = logits.float() / temperature
    if banned is not None:
        z = z.masked_fill(banned, float("-inf"))
    return torch.argmax(z + gumbel(seed_lo, seed_hi, counter, z.shape[-1]), dim=-1)
