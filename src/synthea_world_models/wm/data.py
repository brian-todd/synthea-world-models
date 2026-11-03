"""Training and validation windows from the token store.

Each epoch, every patient's timeline is cut into chunks of at most ``context - 2`` tokens at
a random phase, so every token position is a training target once per epoch and window
starts are spread uniformly. A chunk boundary that falls on a value or gap token moves back
to the event it belongs to, so windows start on an event (as at inference). Each window
gets the sex/age prefix for its first token.

Chunks are grouped by length into micro-batches under a padded-token budget, and
micro-batches into optimizer steps of about ``tokens_per_step`` padded tokens.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from synthea_world_models.tokenizer.store import TokenStore
from synthea_world_models.tokenizer.vocab import Tokenizer

SECONDS_PER_YEAR = 365.2425 * 86_400


@dataclass
class Chunks:
    start: np.ndarray  # absolute positions in the store
    end: np.ndarray
    sex_id: np.ndarray
    age_id: np.ndarray

    def __len__(self) -> int:
        return len(self.start)

    @property
    def lengths(self) -> np.ndarray:
        return self.end - self.start + 2


class Windows:
    """Chunking and batching over one split's patients."""

    def __init__(self, store: TokenStore, tok: Tokenizer, split: str, context: int) -> None:
        self.store, self.tok, self.context = store, tok, context
        pats = store.patients.filter(store.patients["split"] == split)
        pats = pats.filter(pats["end"] > pats["start"])
        self.p_start = pats["start"].to_numpy().astype(np.int64)
        self.p_end = pats["end"].to_numpy().astype(np.int64)
        self.p_sex = np.array([tok.sex_id(s) for s in pats["sex"].to_list()], dtype=np.int64)
        self.p_birth = pats["birth_s"].to_numpy().astype(np.int64)
        self.n_tokens = int((self.p_end - self.p_start).sum())
        self._age_ids = np.array([tok.index[a] for a in tok.age_names], dtype=np.int64)

    def _event_start(self, pos: np.ndarray) -> np.ndarray:
        """Move each position back to the nearest event token (not a value or gap token)."""
        tokens = self.store.tokens
        skip = np.zeros(len(self.tok.vocab), dtype=bool)
        skip[self.tok.q_ids] = True
        skip[self.tok.gap_ids] = True
        pos = pos.copy()
        for _ in range(4):  # an event is followed by at most one value token and one gap token
            bad = skip[tokens[pos]]
            if not bad.any():
                break
            pos[bad] -= 1
        return pos

    def chunks(self, rng: np.random.Generator | None) -> Chunks:
        """All chunks for an epoch; ``rng=None`` gives phase 0 (fixed validation windows)."""
        # boundaries move back by up to 3 tokens (gap, value), so space them 3 short of the
        # window size to keep every chunk within context - 2 tokens
        span = self.context - 2 - 3
        lengths = self.p_end - self.p_start
        phase = (
            rng.integers(0, span, len(lengths)) if rng is not None else np.zeros(len(lengths), int)
        )
        # boundaries at start + phase + k * span, strictly inside each timeline
        first = np.where(phase == 0, span, phase)
        n_cuts = np.where(lengths > first, (lengths - first - 1) // span + 1, 0)
        owner = np.repeat(np.arange(len(lengths)), n_cuts)
        k = np.arange(n_cuts.sum()) - np.repeat(np.cumsum(n_cuts) - n_cuts, n_cuts)
        cuts = self.p_start[owner] + first[owner] + k * span
        cuts = self._event_start(cuts)
        starts = np.concatenate([self.p_start, cuts])
        who = np.concatenate([np.arange(len(lengths)), owner])
        order = np.lexsort((starts, who))
        starts, who = starts[order], who[order]
        ends = np.empty_like(starts)
        last = np.ones(len(starts), dtype=bool)
        last[:-1] = who[1:] != who[:-1]
        ends[last] = self.p_end[who[last]]
        ends[~last] = starts[1:][~last[:-1]]
        keep = ends > starts
        starts, ends, who = starts[keep], ends[keep], who[keep]
        age = (self.store.times[starts] - self.p_birth[who]) / SECONDS_PER_YEAR
        age_bin = np.searchsorted(self.tok.age_edges, age, side="right")
        return Chunks(starts, ends, self.p_sex[who], self._age_ids[age_bin])

    def micro_batches(
        self, chunks: Chunks, budget: int, rng: np.random.Generator | None
    ) -> list[np.ndarray]:
        """Chunk indices per micro-batch: similar lengths, rows x max length <= budget."""
        lengths = chunks.lengths
        jitter = rng.random(len(lengths)) if rng is not None else np.zeros(len(lengths))
        order = np.lexsort((jitter, -lengths))
        batches, cur, cur_max = [], [], 0
        for i in order:
            m = max(cur_max, int(lengths[i]))
            if cur and m * (len(cur) + 1) > budget:
                batches.append(np.array(cur))
                cur, m = [], int(lengths[i])
            cur.append(i)
            cur_max = m
        if cur:
            batches.append(np.array(cur))
        if rng is not None:
            rng.shuffle(batches)
        return batches

    def tensors(self, chunks: Chunks, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(input ids, targets) of shape (B, T); targets are -100 where there is no loss."""
        lengths = chunks.lengths[idx]
        t = int(lengths.max())
        ids = np.full((len(idx), t), self.tok.pad_id, dtype=np.int64)
        for r, c in enumerate(idx):
            s, e = chunks.start[c], chunks.end[c]
            ids[r, 0] = chunks.sex_id[c]
            ids[r, 1] = chunks.age_id[c]
            ids[r, 2 : 2 + e - s] = self.store.tokens[s:e]
        targets = np.full_like(ids, -100)
        targets[:, :-1] = ids[:, 1:]
        targets[:, 0] = -100  # the AGE prefix token is never a target
        targets[targets == self.tok.pad_id] = -100
        return torch.from_numpy(ids), torch.from_numpy(targets)


def steps(
    micro: list[np.ndarray], lengths: np.ndarray, tokens_per_step: int
) -> Iterator[list[np.ndarray]]:
    """Group micro-batches into optimizer steps of at most ``tokens_per_step`` padded tokens."""
    cur, n = [], 0
    for mb in micro:
        size = len(mb) * int(lengths[mb].max())
        if cur and n + size > tokens_per_step:
            yield cur
            cur, n = [], 0
        cur.append(mb)
        n += size
    if cur:
        yield cur
