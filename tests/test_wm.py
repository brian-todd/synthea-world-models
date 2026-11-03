"""World model: KV-cache equivalence, sampling noise, training windows."""

import numpy as np
import pytest
import torch

from synthea_world_models.config import ArchConfig
from synthea_world_models.wm import sampling
from synthea_world_models.wm.model import GPT, KVCache

ARCH = ArchConfig(
    n_layers=2,
    d_model=32,
    n_heads=4,
    d_ff_mult=4,
    context_length=64,
    dropout=0.0,
    rope_base=10000.0,
    max_params=10_000_000,
)
V = 50


def _model() -> GPT:
    torch.manual_seed(0)
    return GPT(ARCH, V).eval()


def test_kv_cache_matches_full_forward() -> None:
    """Prefill + decode steps on ragged rows give the full-forward logits at every step."""
    model = _model()
    g = torch.Generator().manual_seed(1)
    seqs = [torch.randint(0, V, (n,), generator=g) for n in (20, 9, 33)]
    cache = KVCache.empty(ARCH, len(seqs), torch.device("cpu"), torch.float32)
    prompt = [5, 3, 12]  # prefill lengths per row
    for r, (s, p) in enumerate(zip(seqs, prompt, strict=True)):
        model.prefill(s[None, :p], cache, torch.tensor([r]))
    pos = torch.tensor(prompt)
    steps = min(len(s) - p for s, p in zip(seqs, prompt, strict=True))
    for i in range(steps):
        ids = torch.stack([s[p + i] for s, p in zip(seqs, prompt, strict=True)])
        got = model.decode_step(ids, pos, cache)
        for r, (s, p) in enumerate(zip(seqs, prompt, strict=True)):
            h, _ = model(s[None, : p + i + 1])
            want = model.logits(h)[0, -1]
            torch.testing.assert_close(got[r], want, rtol=1e-4, atol=1e-4)
        pos = pos + 1


def test_prefill_shared_across_rows() -> None:
    model = _model()
    cache = KVCache.empty(ARCH, 4, torch.device("cpu"), torch.float32)
    s = torch.arange(10) % V
    model.prefill(s[None, :9], cache, torch.tensor([1, 2]))
    out = model.decode_step(
        torch.tensor([s[9]] * 2), torch.tensor([9, 9]), KVCache(cache.k[:, 1:3], cache.v[:, 1:3])
    )
    h, _ = model(s[None])
    torch.testing.assert_close(out, model.logits(h)[0, -1].expand(2, -1), rtol=1e-4, atol=1e-4)


def test_param_cap() -> None:
    with pytest.raises(ValueError, match="max_params"):
        GPT(ARCH.model_copy(update={"max_params": 1000}), V)


def test_gumbel_noise_is_per_row_and_uniform() -> None:
    lo = torch.tensor([1, 2, 1], dtype=torch.int64)
    hi = torch.tensor([7, 7, 7], dtype=torch.int64)
    c = torch.tensor([0, 0, 0], dtype=torch.int64)
    u = sampling.uniform(lo, hi, c, 1000)
    torch.testing.assert_close(u[0], u[2])  # same seed and counter -> same noise
    assert not torch.equal(u[0], u[1])
    # a row's noise doesn't depend on its batch
    torch.testing.assert_close(sampling.uniform(lo[1:2], hi[1:2], c[1:2], 1000)[0], u[1])
    big = sampling.uniform(
        torch.arange(200), torch.full((200,), 3), torch.zeros(200, dtype=torch.int64), 500
    )
    assert float(big.min()) > 0
    assert float(big.max()) < 1
    # the extremes of the hash map strictly inside (0, 1) in float32
    top = (torch.tensor([2**23 - 1, 0]).float() + 0.5) / 2.0**23
    assert float(top[0]) < 1
    assert float(top[1]) > 0
    assert torch.isfinite(-torch.log(-torch.log(top))).all()
    assert abs(float(big.mean()) - 0.5) < 0.005


def test_gumbel_max_matches_softmax() -> None:
    logits = torch.tensor([0.0, 1.0, 2.0, -1.0])
    n = 40_000
    draws = sampling.sample(
        logits.expand(n, -1),
        torch.arange(n),
        torch.full((n,), 11),
        torch.zeros(n, dtype=torch.int64),
    )
    freq = np.bincount(draws.numpy(), minlength=4) / n
    np.testing.assert_allclose(freq, torch.softmax(logits, 0).numpy(), atol=0.01)


def test_banned_tokens_never_sampled() -> None:
    n = 2000
    banned = torch.tensor([True, False, True, False])
    draws = sampling.sample(
        torch.zeros(n, 4),
        torch.arange(n),
        torch.zeros(n, dtype=torch.int64),
        torch.zeros(n, dtype=torch.int64),
        banned=banned,
    )
    assert set(draws.tolist()) <= {1, 3}


# ---------------------------------------------------------------------- simulation

from datetime import timedelta  # noqa: E402

from synthea_world_models.config import SimulateConfig  # noqa: E402
from synthea_world_models.tokenizer.codec import encode_events  # noqa: E402
from synthea_world_models.wm.simulate import (  # noqa: E402
    STOP_CAP,
    STOP_DEATH,
    STOP_HORIZON,
    Item,
    Simulator,
    TokenTables,
)
from tests.tok_fixtures import fitted, patient_timeline  # noqa: E402

SIM = SimulateConfig(
    n_samples=4, temperature=1.0, max_new_tokens=40, rows=8, reprefill_slack=16, seed=3
)
HORIZON = timedelta(days=182)


def _sim_setup(context: int = 64) -> tuple:
    tok, _ = fitted()
    arch = ARCH.model_copy(update={"context_length": context})
    torch.manual_seed(0)
    model = GPT(arch, len(tok.vocab)).eval()
    items = []
    for i in range(3):
        events = patient_timeline(f"s{i}", np.random.default_rng(10 + i), n_visits=6 + 4 * i)
        enc = encode_events(events, tok)
        cut = int(enc.times[-1])
        items.append(Item(i, f"s{i}", cut, enc.tokens, enc.times, "F", cut - 40 * 31_556_952))
    return tok, model, items


def _run(model, tok, items, rows: int, context: int = 64) -> dict:
    sim = Simulator(model, tok, SIM, HORIZON, torch.device("cpu"), rows=rows)
    out = {}
    stats = sim.run(items, lambda it, fs: out.__setitem__(it.key, fs))
    out["_stats"] = stats
    return out


def test_simulation_independent_of_batch_composition() -> None:
    tok, model, items = _sim_setup()
    alone = _run(model, tok, items, rows=4)  # one index time at a time
    together = _run(model, tok, items, rows=8)  # two at a time, in a different mix
    for key in range(3):
        for a, b in zip(alone[key], together[key], strict=True):
            np.testing.assert_array_equal(a.tokens, b.tokens)
            np.testing.assert_array_equal(a.times, b.times)
            assert a.stop == b.stop
    # samples of one index time differ from each other
    assert len({f.tokens.tobytes() for f in alone[2]}) > 1


def test_futures_respect_stopping_rules() -> None:
    tok, model, items = _sim_setup()
    out = _run(model, tok, items, rows=8)
    tables = TokenTables(tok)
    stats = out.pop("_stats")
    assert stats.items == 3
    assert stats.rows == 12
    for key, futures in out.items():
        index_s = items[key].index_s
        for f in futures:
            assert f.stop in {STOP_CAP, STOP_DEATH, STOP_HORIZON}
            assert len(f.tokens) <= SIM.max_new_tokens
            assert not tables.banned[f.tokens].any()
            ev = tables.is_event[f.tokens]
            t = f.times[ev]
            assert np.all(np.diff(t) >= 0)
            assert np.all((t >= index_s) & (t <= index_s + HORIZON.total_seconds()))
            if f.stop == STOP_DEATH:
                assert f.tokens[-1] == tok.death_id
            else:
                assert tok.death_id not in f.tokens
            if f.stop == STOP_CAP:
                assert len(f.tokens) == SIM.max_new_tokens


def test_reprefill_when_context_fills() -> None:
    tok, model, items = _sim_setup(context=48)
    out = _run(model, tok, items, rows=8)
    stats = out.pop("_stats")
    assert stats.reprefills > 0
    assert all(len(f.tokens) > 0 for fs in out.values() for f in fs)
