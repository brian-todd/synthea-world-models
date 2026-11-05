"""Events <-> tokens.

Encoding is vectorized over an event table (``encode_frame``), so the same code path serves
the whole corpus and the unit tests (``encode_events`` wraps a list of ``Event``).
Decoding (``decode``) turns sampled token ids back into ``Event`` objects, so the outcome
functions score simulated futures exactly as they label real ones.

Token timestamps: an event token and its value token carry the event's time; a gap token
carries the time of the event after it, so cutting a history at ``time <= index``
never includes the gap that follows the index time.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from synthea_world_models.core.events import Event, Kind, Role
from synthea_world_models.tokenizer.vocab import (
    DEATH,
    SECONDS_PER_YEAR,
    Tokenizer,
    event_token_expr,
    fallback_exprs,
)

EVENT_COLUMNS = ["patient_id", "time", "table", "code", "value", "unit", "kind", "category"]
POINT_START_TABLES = {"conditions": "start", "medications": "start", "careplans": "start"}


@dataclass
class Encoded:
    patient_ids: list[str]
    offsets: np.ndarray  # int64, len = n_patients + 1
    tokens: np.ndarray  # uint16
    times: np.ndarray  # int64 epoch seconds (UTC)


def _lookup(col: pl.Expr, index: Mapping[str, int]) -> pl.Expr:
    return col.replace_strict(index, default=None, return_dtype=pl.Int64)


def encode_frame(df: pl.DataFrame, tok: Tokenizer) -> Encoded:
    """Encode an event table sorted by ``patient_id, time`` and the same-time order."""
    if df.height == 0:
        empty = np.zeros(0)
        return Encoded([], np.zeros(1, np.int64), empty.astype(np.uint16), empty.astype(np.int64))
    fb1, fb2 = fallback_exprs()
    frame = df.select(
        pl.col("patient_id"),
        pl.col("time").dt.epoch("s").alias("t"),
        pl.col("table"),
        pl.col("code"),
        pl.col("value"),
        pl.coalesce(
            _lookup(event_token_expr(), tok.index),
            _lookup(fb1, tok.index),
            _lookup(fb2, tok.index),
        ).alias("eid"),
    )
    if frame["eid"].null_count():
        bad = frame.filter(pl.col("eid").is_null()).head(5)
        raise ValueError(f"events with no token or fallback: {bad}")

    n = frame.height
    eid = frame["eid"].to_numpy()
    t = frame["t"].to_numpy().astype(np.int64)
    pid = frame["patient_id"].to_numpy()

    # value bins for numeric observations whose code has cut points
    qbin = np.full(n, -1, dtype=np.int64)
    numeric = frame.with_row_index("row").filter(
        (pl.col("table") == "observations")
        & pl.col("value").is_not_null()
        & pl.col("code").is_in(list(tok.cuts))
    )
    for (code,), g in numeric.group_by(["code"]):
        rows = g["row"].to_numpy()
        qbin[rows] = np.searchsorted(tok.cuts[str(code)], g["value"].to_numpy(), side="right")

    new_patient = np.ones(n, dtype=bool)
    new_patient[1:] = pid[1:] != pid[:-1]
    if np.any(~new_patient & (np.diff(t, prepend=t[0]) < 0)):
        raise ValueError("events must be sorted by patient and time")
    has_gap = np.zeros(n, dtype=bool)
    has_gap[1:] = ~new_patient[1:] & (t[1:] != t[:-1])
    gap_ids = np.zeros(n, dtype=np.int64)
    gb = tok.gap_bin(np.diff(t, prepend=t[0]).astype(float))
    gap_ids[has_gap] = tok.gap_ids[gb[has_gap]]
    has_q = qbin >= 0

    width = has_gap.astype(np.int64) + 1 + has_q.astype(np.int64)
    end = np.cumsum(width)
    start = end - width
    total = int(end[-1])
    tokens = np.empty(total, dtype=np.uint16)
    times = np.empty(total, dtype=np.int64)
    tokens[start[has_gap]] = gap_ids[has_gap]
    times[start[has_gap]] = t[has_gap]
    ev_pos = start + has_gap
    tokens[ev_pos] = eid
    times[ev_pos] = t
    q_pos = ev_pos[has_q] + 1
    tokens[q_pos] = tok.q_ids[qbin[has_q]]
    times[q_pos] = t[has_q]

    first_rows = np.flatnonzero(new_patient)
    offsets = np.append(start[first_rows], total).astype(np.int64)
    return Encoded([str(p) for p in pid[first_rows]], offsets, tokens, times)


def events_to_frame(events: Sequence[Event]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "patient_id": [e.patient_id for e in events],
            "time": [e.time.astimezone(UTC) for e in events],
            "table": [e.table for e in events],
            "code": [e.code for e in events],
            "value": [e.value for e in events],
            "unit": [e.unit for e in events],
            "kind": [e.kind for e in events],
            "category": [e.category for e in events],
        },
        schema={
            "patient_id": pl.String,
            "time": pl.Datetime("us", "UTC"),
            "table": pl.String,
            "code": pl.String,
            "value": pl.Float64,
            "unit": pl.String,
            "kind": pl.String,
            "category": pl.String,
        },
    )


def encode_events(events: Sequence[Event], tok: Tokenizer) -> Encoded:
    """Encode events that are already in timeline order (one or more patients)."""
    return encode_frame(events_to_frame(events), tok)


# ---------------------------------------------------------------------- inputs


def build_input(
    tokens: np.ndarray,
    times: np.ndarray,
    cut_time_s: int,
    sex: str | None,
    birth_s: int,
    tok: Tokenizer,
    context_length: int | None = None,
) -> tuple[np.ndarray, int]:
    """Model input for a prediction at ``cut_time_s``: prefix + most recent history.

    Returns the token ids and the position in ``tokens`` where the window starts. Every token
    with time <= ``cut_time_s`` is history; if that doesn't fit, the oldest tokens are dropped,
    and the window never starts on a value or gap token.
    """
    n = int(np.searchsorted(times, cut_time_s, side="right"))
    return window_input(tokens, times, n, sex, birth_s, tok, context_length, cut_time_s)


def window_input(
    tokens: np.ndarray,
    times: np.ndarray,
    n: int,
    sex: str | None,
    birth_s: int,
    tok: Tokenizer,
    context_length: int | None = None,
    empty_time_s: int = 0,
) -> tuple[np.ndarray, int]:
    """Prefix + the most recent window of ``tokens[:n]`` (see ``build_input``)."""
    ctx = context_length or tok.config["context_length"]
    start = max(0, n - (ctx - 2))
    while start < n and (tokens[start] in tok.q_ids or tokens[start] in tok.gap_ids):
        start += 1
    first_time = times[start] if start < n else empty_time_s
    age = (int(first_time) - birth_s) / SECONDS_PER_YEAR
    prefix = np.array([tok.sex_id(sex), tok.age_id(age)], dtype=np.int64)
    return np.concatenate([prefix, tokens[start:n].astype(np.int64)]), start


# ---------------------------------------------------------------------- decoding


@dataclass
class Decoded:
    events: list[Event]
    invalid: dict[str, int] = field(default_factory=dict)
    ended_with_death: bool = False

    def flag(self, what: str) -> None:
        self.invalid[what] = self.invalid.get(what, 0) + 1


def parse_token(token: str) -> tuple[str, Kind, str, str | None]:
    """Token string -> (table, kind, code, category)."""
    if token == DEATH:
        return "death", "point", DEATH, None
    head, code = token.split(":", 1)
    if head == "encounters":
        cls, enc_code = code.split("/", 1)
        return "encounters", "start", enc_code, cls
    if head == "encounters.stop":
        return "encounters", "stop", "UNK", code
    if head.endswith(".stop"):
        return head.removesuffix(".stop"), "stop", code, None
    kind: Kind = "start" if head in POINT_START_TABLES else "point"
    return head, kind, code, None


def _next_kind(table: str, kind: str) -> str:
    if table == "encounters" and kind == "start":
        return "encounter_start"
    if table == "death":
        return "death"
    return "other"


def _sample_quantiles(q: Sequence[float], rng: np.random.Generator) -> float:
    pos = rng.random() * (len(q) - 1)
    return float(np.interp(pos, np.arange(len(q)), q))


def sample_gap(tok: Tokenizer, gap_bin: int, next_kind: str, rng: np.random.Generator) -> float:
    """A duration in seconds within the gap bin, conditional on the following event."""
    q = tok.gap_quantiles.get(f"{gap_bin}|{next_kind}") or tok.gap_quantiles[f"{gap_bin}|*"]
    s = _sample_quantiles(q, rng)
    lo = 1.0 if gap_bin == 0 else float(tok.gap_edges_s[gap_bin - 1])
    hi = float(tok.gap_edges_s[gap_bin]) - 1 if gap_bin < len(tok.gap_edges_s) else np.inf
    return float(np.clip(round(s), lo, hi))


def decode(
    ids: Sequence[int] | np.ndarray,
    start_time: datetime,
    patient_id: str,
    tok: Tokenizer,
    roles: Mapping[str, Role],
    rng: np.random.Generator,
    open_encounters: Mapping[str, str] | None = None,
    times: Sequence[int] | np.ndarray | None = None,
) -> Decoded:
    """Token ids following ``start_time`` -> events.

    Gap durations and values are sampled within their bins from train distributions. Decoding
    stops at ``DEATH``; anything after it is counted as invalid. ``open_encounters`` maps an
    encounter class to the code of an encounter still open at ``start_time`` so its stop
    token decodes with that code. If ``times`` (epoch seconds per token) is given, event
    times come from it instead of sampling gap durations; the simulator samples durations
    while generating, to know when the horizon is reached.
    """
    out = Decoded([])
    now = start_time
    pending_gap: int | None = None
    open_enc = dict(open_encounters or {})
    gap_lookup = {int(g): i for i, g in enumerate(tok.gap_ids)}
    q_lookup = {int(q): i for i, q in enumerate(tok.q_ids)}
    prefix = {int(p) for p in tok.prefix_ids} | {tok.pad_id}
    last_numeric: int | None = None  # index in out.events of an observation awaiting a value
    for j, i in enumerate(int(x) for x in ids):
        if out.ended_with_death:
            out.flag("after_death")
            continue
        if i in prefix:
            out.flag("prefix_or_pad")
            continue
        if i in gap_lookup:
            if pending_gap is not None:
                out.flag("double_gap")
            pending_gap = gap_lookup[i]
            last_numeric = None
            continue
        if i in q_lookup:
            if last_numeric is None:
                out.flag("orphan_value")
                continue
            ev = out.events[last_numeric]
            bins = tok.value_quantiles.get(ev.code, [])
            b = q_lookup[i]
            if b >= len(bins) or not bins[b]:
                out.flag("value_bin_out_of_range")
            else:
                out.events[last_numeric] = replace(ev, value=_sample_quantiles(bins[b], rng))
            last_numeric = None
            continue
        table, kind, code, category = parse_token(tok.vocab[i])
        if times is not None:
            now = datetime.fromtimestamp(int(times[j]), UTC)
            pending_gap = None
        elif pending_gap is not None:
            secs = sample_gap(tok, pending_gap, _next_kind(table, kind), rng)
            now = now + timedelta(seconds=secs)
            pending_gap = None
        if table == "encounters":
            if kind == "start":
                open_enc[category or ""] = code
            else:
                code = open_enc.pop(category or "", "UNK")
        if table == "observations":
            category = tok.categories.get(code)
        role = roles.get("death" if table == "death" else table, "observation")
        out.events.append(
            Event(
                patient_id=patient_id,
                time=now,
                table=table,
                code=code,
                unit=tok.units.get(code) if table == "observations" else None,
                role=role,
                kind=kind,
                category=category,
            )
        )
        last_numeric = len(out.events) - 1 if table == "observations" and code in tok.cuts else None
        if table == "death":
            out.ended_with_death = True
    if pending_gap is not None:
        out.flag("trailing_gap")
    return out
