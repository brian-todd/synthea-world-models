"""Simulating futures with the trained transformer.

``Simulator`` runs many futures at once in the rows of a static KV cache. Each index time's
history window is prefilled once into a one-row staging cache and copied into free rows as
they open up, one row per future (K per index time); a row that finishes takes the next
future straight away (continuous batching per row). Per row:

- Tokens are drawn by Gumbel-max with counter-based noise seeded by (run seed, patient,
  index time, sample) (``sampling``), so futures don't depend on batch layout. Prefix and
  padding tokens are banned.
- When an event token follows a gap token, the gap's duration is drawn within its bin,
  conditional on the event's kind, from the row's own NumPy generator. So simulated
  time is known while generating.
- The row stops when an event lands past the horizon (that event and its gap are dropped),
  at ``DEATH``, or at the token cap (recorded as a cap hit).
- If the row's position reaches the context length, it is re-prefilled with the most
  recent ``context - reprefill_slack`` tokens and a fresh prefix.

Futures are stored as tokens; ``wm.score`` decodes them to ``Event``s later, drawing values
within their bins from ``decode_rng`` (seeded per future, so rescoring reproduces them).
"""

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np
import torch

from synthea_world_models.config import SimulateConfig
from synthea_world_models.core.seeding import derive_seed
from synthea_world_models.tokenizer.codec import parse_token, sample_gap, window_input
from synthea_world_models.tokenizer.vocab import NEXT_KINDS, Tokenizer
from synthea_world_models.wm import sampling
from synthea_world_models.wm.model import GPT, KVCache

STOP_HORIZON, STOP_DEATH, STOP_CAP = "horizon", "death", "cap"


@dataclass
class Item:
    """One index time: the patient's history up to and including ``index_s``."""

    key: Any
    patient_id: str
    index_s: int
    tokens: np.ndarray
    times: np.ndarray
    sex: str | None
    birth_s: int


@dataclass
class Future:
    tokens: np.ndarray  # uint16, sampled tokens after the history
    times: np.ndarray  # int64 epoch seconds per token (gap tokens: time of the next event)
    stop: str


@dataclass
class Stats:
    items: int = 0
    rows: int = 0
    tokens: int = 0
    steps: int = 0
    prefills: int = 0
    reprefills: int = 0
    stops: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["tokens_per_s"] = self.tokens / self.seconds if self.seconds else None
        d["seconds_per_item"] = self.seconds / self.items if self.items else None
        d["cap_hit_rate"] = self.stops.get(STOP_CAP, 0) / self.rows if self.rows else None
        return d


class TokenTables:
    """Per-token lookups used while sampling."""

    def __init__(self, tok: Tokenizer) -> None:
        v = len(tok.vocab)
        self.gap_bin = np.full(v, -1, dtype=np.int64)
        self.gap_bin[tok.gap_ids] = np.arange(len(tok.gap_ids))
        self.is_value = np.zeros(v, dtype=bool)
        self.is_value[tok.q_ids] = True
        banned = np.zeros(v, dtype=bool)
        banned[tok.prefix_ids] = True
        banned[tok.pad_id] = True
        self.banned = banned
        self.is_event = ~banned & ~self.is_value & (self.gap_bin < 0)
        self.next_kind = np.full(v, NEXT_KINDS.index("other"), dtype=np.int64)
        self.enc_start_class: dict[int, tuple[str, str]] = {}
        self.enc_stop_class: dict[int, str] = {}
        for i, t in enumerate(tok.vocab):
            if not self.is_event[i]:
                continue
            table, kind, code, cat = parse_token(t)
            if table == "encounters" and kind == "start":
                self.next_kind[i] = NEXT_KINDS.index("encounter_start")
                self.enc_start_class[i] = (cat or "", code)
            elif table == "encounters":
                self.enc_stop_class[i] = cat or ""
            elif table == "death":
                self.next_kind[i] = NEXT_KINDS.index("death")
        self.is_death = np.zeros(v, dtype=bool)
        self.is_death[tok.death_id] = True

    def open_encounters(self, tokens: np.ndarray) -> dict[str, str]:
        """Encounters still open at the end of ``tokens``: class -> code."""
        open_: dict[str, str] = {}
        for t in tokens[np.isin(tokens, list(self.enc_start_class) + list(self.enc_stop_class))]:
            t = int(t)
            if t in self.enc_start_class:
                cls, code = self.enc_start_class[t]
                open_[cls] = code
            else:
                open_.pop(self.enc_stop_class[t], None)
        return open_


@dataclass
class _Job:
    """An index time being simulated: its staged history and its K futures."""

    item: Item
    length: int  # tokens prefilled (the history window without its last token)
    last: int  # the window's last token, fed at the first decode step
    futures: list[Future | None]
    started: int = 0
    done: int = 0


def row_seed(seed: int, patient_id: str, index_s: int, k: int) -> int:
    return derive_seed(seed, "simulate", patient_id, index_s, k)


def decode_rng(seed: int, patient_id: str, index_s: int, k: int) -> np.random.Generator:
    """The generator for drawing a future's values within their bins at decode time."""
    return np.random.default_rng(derive_seed(seed, "decode", patient_id, index_s, k))


class Simulator:
    def __init__(
        self,
        model: GPT,
        tok: Tokenizer,
        cfg: SimulateConfig,
        horizon: timedelta,
        device: torch.device,
        rows: int | None = None,
    ) -> None:
        self.model, self.tok, self.cfg, self.device = model, tok, cfg, device
        self.k = cfg.n_samples
        self.rows = rows or cfg.rows
        self.horizon_s = int(horizon.total_seconds())
        self.ctx = model.cfg.context_length
        self.cap = cfg.max_new_tokens
        self.tables = TokenTables(tok)
        self.banned = torch.from_numpy(self.tables.banned).to(device)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.cache = KVCache.empty(model.cfg, self.rows, device, dtype)
        self.stage = KVCache.empty(model.cfg, 1, device, dtype)

    def _autocast(self) -> torch.autocast:
        return torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        )

    def _prefill(self, ids: np.ndarray, rows: np.ndarray, cache: KVCache) -> None:
        with self._autocast():
            self.model.prefill(
                torch.from_numpy(ids[None, :]).to(self.device),
                cache,
                torch.from_numpy(rows).to(self.device),
            )

    def run(
        self,
        items: Iterable[Item],
        on_done: Callable[[Item, list[Future]], None],
        progress: Callable[[int], None] | None = None,
    ) -> Stats:
        k, rows, cap, tb = self.k, self.rows, self.cap, self.tables
        queue: Iterator[Item] = iter(items)
        stats = Stats()
        t0 = time.perf_counter()

        staged: _Job | None = None  # the index time whose history is in the staging cache
        row_job: list[_Job | None] = [None] * rows
        row_sample = np.zeros(rows, dtype=np.int64)
        active = np.zeros(rows, dtype=bool)
        pos = np.zeros(rows, dtype=np.int64)
        cur = np.full(rows, self.tok.pad_id, dtype=np.int64)
        n_gen = np.zeros(rows, dtype=np.int64)
        counter = np.zeros(rows, dtype=np.int64)
        now = np.zeros(rows, dtype=np.int64)
        start_s = np.zeros(rows, dtype=np.int64)
        pend_at = np.full(rows, -1, dtype=np.int64)  # position of an unresolved gap token
        pend_bin = np.full(rows, -1, dtype=np.int64)
        gen_tok = np.zeros((rows, cap), dtype=np.uint16)
        gen_t = np.zeros((rows, cap), dtype=np.int64)
        stop = np.array([""] * rows, dtype=object)
        rngs: list[np.random.Generator | None] = [None] * rows
        seed_lo = np.zeros(rows, dtype=np.int64)
        seed_hi = np.zeros(rows, dtype=np.int64)

        def stage_next() -> _Job | None:
            item = next(queue, None)
            if item is None:
                return None
            ids, _ = window_input(
                item.tokens,
                item.times,
                len(item.tokens),
                item.sex,
                item.birth_s,
                self.tok,
                self.ctx,
                item.index_s,
            )
            self._prefill(ids[:-1], np.zeros(1, dtype=np.int64), self.stage)
            stats.prefills += 1
            return _Job(item, len(ids) - 1, int(ids[-1]), [None] * k)

        def fill(free: np.ndarray) -> None:
            """Start the next samples in the free rows, copying the staged history's K/V."""
            nonlocal staged
            i = 0
            while i < len(free):
                if staged is None:
                    staged = stage_next()
                    if staged is None:
                        return
                job = staged
                n = min(k - job.started, len(free) - i)
                r = free[i : i + n]
                ln = job.length
                rt = torch.from_numpy(r).to(self.device)
                self.cache.k[:, rt, :, :ln] = self.stage.k[:, :1, :, :ln]
                self.cache.v[:, rt, :, :ln] = self.stage.v[:, :1, :, :ln]
                item = job.item
                for j, row in enumerate(r, start=job.started):
                    s = row_seed(self.cfg.seed, item.patient_id, item.index_s, j)
                    seed_lo[row], seed_hi[row] = sampling.split_seed(s)
                    rngs[row] = np.random.default_rng(s)
                    row_job[row] = job
                    row_sample[row] = j
                pos[r] = ln
                cur[r] = job.last
                active[r] = True
                n_gen[r] = 0
                counter[r] = 0
                now[r] = item.index_s
                start_s[r] = item.index_s
                pend_at[r] = -1
                pend_bin[r] = -1
                stop[r] = ""
                job.started += n
                i += n
                if job.started == k:
                    staged = None

        def finish(row: int) -> None:
            job = row_job[row]
            assert job is not None
            n = n_gen[row]
            job.futures[row_sample[row]] = Future(
                gen_tok[row, :n].copy(), gen_t[row, :n].copy(), str(stop[row])
            )
            stats.stops[str(stop[row])] = stats.stops.get(str(stop[row]), 0) + 1
            stats.tokens += int(n)
            row_job[row] = None
            job.done += 1
            if job.done == k:
                stats.items += 1
                stats.rows += k
                on_done(job.item, [f for f in job.futures if f is not None])
                if progress is not None:
                    progress(1)

        def reprefill(row: int) -> None:
            job = row_job[row]
            assert job is not None
            item = job.item
            n = n_gen[row]
            toks = np.concatenate([item.tokens, gen_tok[row, :n]])
            tms = np.concatenate([item.times, gen_t[row, :n]])
            ids, _ = window_input(
                toks,
                tms,
                len(toks),
                item.sex,
                item.birth_s,
                self.tok,
                self.ctx - self.cfg.reprefill_slack,
                int(now[row]),
            )
            self._prefill(ids[:-1], np.array([row]), self.cache)
            stats.reprefills += 1
            pos[row] = len(ids) - 1
            cur[row] = ids[-1]

        fill(np.arange(rows))
        dev = self.device
        lo_t = torch.zeros(rows, dtype=torch.int64, device=dev)
        hi_t = torch.zeros(rows, dtype=torch.int64, device=dev)
        while active.any():
            lo_t.copy_(torch.from_numpy(seed_lo))
            hi_t.copy_(torch.from_numpy(seed_hi))
            span = int(pos[active].max()) + 1
            p = np.where(active, pos, 0)
            with self._autocast():
                logits = self.model.decode_step(
                    torch.from_numpy(np.where(active, cur, self.tok.pad_id)).to(dev),
                    torch.from_numpy(p).to(dev),
                    self.cache,
                    span,
                )
            nxt_t = sampling.sample(
                logits,
                lo_t,
                hi_t,
                torch.from_numpy(counter).to(dev),
                self.cfg.temperature,
                self.banned,
            )
            nxt = nxt_t.cpu().numpy()
            stats.steps += 1

            a = np.flatnonzero(active)
            t = nxt[a]
            counter[a] += 1
            gbin = tb.gap_bin[t]
            is_ev = tb.is_event[t]
            # resolve pending gaps: draw the duration conditional on the event's kind
            for i in np.flatnonzero(is_ev & (pend_bin[a] >= 0)):
                row = a[i]
                rng = rngs[row]
                assert rng is not None
                secs = sample_gap(self.tok, int(pend_bin[row]), NEXT_KINDS[tb.next_kind[t[i]]], rng)
                now[row] += int(secs)
            crossed = is_ev & (now[a] - start_s[a] > self.horizon_s)
            # events past the horizon: drop the event and its gap token
            cr = a[crossed]
            n_gen[cr] = np.where(pend_at[cr] >= 0, pend_at[cr], n_gen[cr])
            stop[cr] = STOP_HORIZON
            active[cr] = False

            keep = ~crossed
            ak, tk = a[keep], t[keep]
            # backfill resolved gap tokens with the event's time
            res = ak[is_ev[keep] & (pend_at[ak] >= 0)]
            gen_t[res, pend_at[res]] = now[res]
            pend_at[res] = -1
            pend_bin[res] = -1
            g_rows = gbin[keep] >= 0
            pend_at[ak[g_rows]] = n_gen[ak[g_rows]]
            pend_bin[ak[g_rows]] = gbin[keep][g_rows]
            gen_tok[ak, n_gen[ak]] = tk
            gen_t[ak, n_gen[ak]] = now[ak]
            n_gen[ak] += 1

            dead = ak[tb.is_death[tk]]
            stop[dead] = STOP_DEATH
            active[dead] = False
            capped = ak[active[ak] & (n_gen[ak] >= cap)]
            stop[capped] = STOP_CAP
            active[capped] = False

            go = ak[active[ak]]
            cur[go] = nxt[go]
            pos[go] += 1
            for row in go[pos[go] >= self.ctx]:
                reprefill(int(row))

            ended = a[~active[a]]
            for row in ended:
                finish(int(row))
            if len(ended):
                fill(ended)
        stats.seconds = time.perf_counter() - t0
        return stats
