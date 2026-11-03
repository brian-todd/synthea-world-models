"""Tokenizer: fit on train only, round trip, no leakage."""

import itertools
from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from synthea_world_models.core.events import Event, Role
from synthea_world_models.tokenizer.codec import build_input, decode, encode_events, parse_token
from synthea_world_models.tokenizer.vocab import fit
from tests.tok_fixtures import (
    CLASSES,
    ENC_CODES,
    T0,
    TEST_CONFIG,
    corpus,
    fitted,
    patient_timeline,
    visit,
)

ROLES: dict[str, Role] = {
    "encounters": "action",
    "medications": "action",
    "procedures": "action",
    "immunizations": "action",
    "careplans": "action",
    "conditions": "observation",
    "observations": "observation",
    "death": "context",
}
TOK, CORPUS = fitted()


# ---------------------------------------------------------------- fit on train only


def test_fit_rejects_non_train_patients() -> None:
    df = corpus(5).with_columns(pl.lit(0).alias("ord"))
    ids = set(df["patient_id"].to_list())
    with pytest.raises(ValueError, match="outside the training split"):
        fit(df.lazy(), [], ids - {"p000"}, TEST_CONFIG)


def test_code_seen_only_outside_train_maps_to_unk() -> None:
    evs = [
        Event("x", T0, "encounters", "NEVER_SEEN", kind="start", category="emergency"),
        Event("x", T0, "conditions", "C_NEW", kind="start"),
        Event("x", T0, "observations", "72166-2=Unheard of"),
        Event("x", T0, "observations", "NEW-LOINC=foo"),
    ]
    toks = [TOK.vocab[i] for i in encode_events(evs, TOK).tokens]
    assert toks == [
        "encounters:emergency/UNK",
        "conditions:UNK",
        "observations:72166-2",
        "observations:UNK",
    ]


def test_extreme_values_do_not_move_cut_points() -> None:
    df = CORPUS.with_columns(pl.lit(0).alias("ord"))
    extreme = pl.DataFrame(
        {
            "patient_id": ["test-patient"],
            "time": [T0],
            "table": ["observations"],
            "code": ["8302-2"],
            "value": [1e9],
            "unit": [None],
            "kind": ["point"],
            "category": [None],
            "ord": [0],
        },
        schema=df.schema,
    )
    ids = set(df["patient_id"].to_list())
    train_only = fit(df.lazy(), [], ids, TEST_CONFIG)
    # the fitter refuses the extra patient, so test data can't reach the cut points
    with pytest.raises(ValueError, match="outside"):
        fit(pl.concat([df, extreme]).lazy(), [], ids, TEST_CONFIG)
    assert train_only.cuts == TOK.cuts
    enc = encode_events([Event("t", T0, "observations", "8302-2", value=1e9)], TOK)
    assert TOK.vocab[enc.tokens[-1]] == f"Q{len(TOK.cuts['8302-2'])}"


# ---------------------------------------------------------------- round trip


def _gap_bins(events: list[Event]) -> list[int]:
    secs = np.array([(b.time - a.time).total_seconds() for a, b in itertools.pairwise(events)])
    out = TOK.gap_bin(secs).tolist()
    return [b if s > 0 else -1 for b, s in zip(out, secs, strict=True)]


def _value_bin(e: Event) -> int | None:
    if e.value is None or e.code not in TOK.cuts:
        return None
    return int(np.searchsorted(TOK.cuts[e.code], e.value, side="right"))


def _expected_code(e: Event) -> str:
    """The code a decoded event should have: exact, or its fallback."""
    enc = encode_events([e], TOK)
    _, _, code, _ = parse_token(TOK.vocab[enc.tokens[-1 if _value_bin(e) is None else -2]])
    return code


@st.composite
def timelines(draw: st.DrawFn) -> list[Event]:
    seed = draw(st.integers(0, 2**32 - 1))
    n = draw(st.integers(1, 8))
    rng = np.random.default_rng(seed)
    events = patient_timeline("h", rng, n_visits=n)
    if draw(st.booleans()):
        events.append(
            Event("h", events[-1].time + timedelta(days=3), "death", "DEATH", role="context")
        )
    return events


@settings(max_examples=60, deadline=None)
@given(timelines(), st.integers(0, 1000))
def test_round_trip_events_tokens_events(events: list[Event], seed: int) -> None:
    enc = encode_events(events, TOK)
    dec = decode(enc.tokens, events[0].time, "h", TOK, ROLES, np.random.default_rng(seed))
    assert not dec.invalid
    got = dec.events
    assert len(got) == len(events)
    for a, b in zip(events, got, strict=True):
        assert (b.table, b.kind) == (a.table, a.kind)
        assert b.category == (a.category if a.table == "encounters" else b.category)
        assert b.code == (
            a.code if a.table == "encounters" and a.kind == "stop" else _expected_code(a)
        )
        assert _value_bin(b) == _value_bin(a)
        assert b.role == ROLES[a.table]
    assert _gap_bins(got) == _gap_bins(events)
    # tokens -> events -> tokens is the identity
    assert np.array_equal(encode_events(got, TOK).tokens, enc.tokens)


@settings(max_examples=30, deadline=None)
@given(st.lists(st.integers(0, len(TOK.vocab) - 1), max_size=60), st.integers(0, 100))
def test_decode_never_crashes_on_arbitrary_tokens(ids: list[int], seed: int) -> None:
    out = decode(ids, T0, "h", TOK, ROLES, np.random.default_rng(seed))
    times = [e.time for e in out.events]
    assert times == sorted(times)
    if out.ended_with_death:
        assert out.events[-1].table == "death"


def test_encounter_stop_decodes_with_open_encounter_code() -> None:
    evs = visit("v", T0, "emergency", ENC_CODES[1], np.random.default_rng(0), n_inner=0)
    dec = decode(encode_events(evs, TOK).tokens, T0, "v", TOK, ROLES, np.random.default_rng(0))
    assert [e.code for e in dec.events] == [ENC_CODES[1], ENC_CODES[1]]
    assert {e.category for e in dec.events} == {"emergency"}


# ---------------------------------------------------------------- leakage


def _store(events: list[Event]) -> tuple[np.ndarray, np.ndarray]:
    enc = encode_events(events, TOK)
    return enc.tokens, enc.times


def test_input_never_reaches_past_index_time() -> None:
    events = patient_timeline("L", np.random.default_rng(5), n_visits=10)
    toks, times = _store(events)
    stops = [e.time for e in events if e.table == "encounters" and e.kind == "stop"]
    for idx in stops[1:-1]:
        cut = int(idx.timestamp())
        ids, start = build_input(toks, times, cut, "F", int(T0.timestamp()), TOK, 10_000)
        n = len(ids) - 2
        assert np.all(times[start : start + n] <= cut)
        # the next token is the gap to the next visit, and it is not in the input
        nxt = start + n
        assert nxt < len(toks)
        assert toks[nxt] in TOK.gap_ids
        assert times[nxt] > cut


def test_future_changes_leave_inputs_identical() -> None:
    rng = np.random.default_rng(9)
    events = patient_timeline("L", rng, n_visits=10)
    idx = [e.time for e in events if e.table == "encounters" and e.kind == "stop"][4]
    past = [e for e in events if e.time <= idx]
    other_future = list(patient_timeline("L", np.random.default_rng(99), 6))
    shifted = [
        Event(
            e.patient_id,
            idx + (e.time - other_future[0].time) + timedelta(days=1),
            e.table,
            e.code,
            e.value,
            e.unit,
            e.role,
            e.kind,
            e.category,
        )
        for e in other_future
    ]
    a = build_input(*_store(events), int(idx.timestamp()), "F", 0, TOK, 10_000)
    b = build_input(*_store(past + shifted), int(idx.timestamp()), "F", 0, TOK, 10_000)
    c = build_input(*_store(past), int(idx.timestamp()), "F", 0, TOK, 10_000)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[0], c[0])


def test_truncation_keeps_prefix_and_cuts_between_events() -> None:
    events = patient_timeline("L", np.random.default_rng(3), n_visits=12)
    toks, times = _store(events)
    cut = int(times[-1])
    for ctx in range(8, 40):
        ids, start = build_input(toks, times, cut, "M", int(T0.timestamp()), TOK, ctx)
        assert len(ids) <= ctx
        assert TOK.vocab[ids[0]] == "SEX_M"
        assert TOK.vocab[ids[1]].startswith("AGE_")
        first = int(ids[2])
        assert first not in TOK.q_ids
        assert first not in TOK.gap_ids
        assert np.array_equal(ids[2:], toks[start:].astype(np.int64))


def test_age_prefix_uses_window_start() -> None:
    birth = T0 - timedelta(days=int(30 * 365.25))
    events = patient_timeline("L", np.random.default_rng(4), n_visits=12)
    toks, times = _store(events)
    full, _ = build_input(toks, times, int(times[-1]), "F", int(birth.timestamp()), TOK, 10_000)
    short, start = build_input(toks, times, int(times[-1]), "F", int(birth.timestamp()), TOK, 12)
    age_full = (times[0] - birth.timestamp()) / (365.2425 * 86400)
    age_short = (times[start] - birth.timestamp()) / (365.2425 * 86400)
    assert full[1] == TOK.age_id(age_full)
    assert short[1] == TOK.age_id(age_short)


def test_every_class_in_fixture_has_tokens() -> None:
    for cls in CLASSES:
        assert f"encounters:{cls}/UNK" in TOK.index
