"""Index times: seeded sampling and labels from real futures.

Works on an event table in the standard layout (``patient_id, time, table, code, value, unit,
role, kind, category``), so it doesn't depend on where the events came from. Eligibility is
per task (``tasks.index``).
"""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from synthea_world_models.core.events import Event
from synthea_world_models.core.outcomes import Outcome
from synthea_world_models.core.seeding import derive_seed


def deaths_from_events(events: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """``patient_id, death_time`` for patients with a death event."""
    return (
        events.lazy()
        .filter(pl.col("table") == "death")
        .group_by("patient_id")
        .agg(pl.col("time").min().alias("death_time"))
        .collect()
    )


def sample_index_times(candidates: pl.DataFrame, max_per_patient: int, seed: int) -> pl.DataFrame:
    """Keep up to ``max_per_patient`` candidates per patient, chosen at random.

    Each candidate gets a key ``derive_seed(seed, patient_id, index_time)``; the smallest keys
    per patient are kept. The choice depends only on the seed and the candidate itself, not on
    row order or on other patients. Adds ``n_index`` and ``weight = 1 / n_index``.
    """
    keys = [
        derive_seed(seed, "index", p, t.isoformat())
        for p, t in zip(candidates["patient_id"], candidates["index_time"], strict=True)
    ]
    return (
        candidates.with_columns(pl.Series("_key", keys, dtype=pl.UInt64))
        .with_columns(pl.col("_key").rank("ordinal").over("patient_id").alias("_rank"))
        .filter(pl.col("_rank") <= max_per_patient)
        .drop("_key", "_rank")
        .sort("patient_id", "index_time")
        .with_columns(pl.len().over("patient_id").alias("n_index"))
        .with_columns((1.0 / pl.col("n_index")).alias("weight"))
    )


def row_to_event(row: dict) -> Event:
    return Event(
        patient_id=row["patient_id"],
        time=row["time"],
        table=row["table"],
        code=row["code"],
        value=row.get("value"),
        unit=row.get("unit"),
        role=row.get("role") or "observation",
        kind=row.get("kind") or "point",
        category=row.get("category"),
    )


def _np_utc(t: datetime) -> np.datetime64:
    return np.datetime64(t.astimezone(UTC).replace(tzinfo=None), "us")


def futures(index: pl.DataFrame, events: pl.DataFrame, horizon: timedelta) -> list[list[Event]]:
    """Real future events in (index_time, index_time + horizon] for each index row.

    ``events`` may be pre-filtered to the tables the outcomes read (for speed); outcomes
    only ever see events inside the window either way.
    """
    ev = events.sort("patient_id", "time")
    by_patient = {
        p: (g["time"].to_numpy(), g.to_dicts())
        for (p,), g in ev.group_by(["patient_id"], maintain_order=True)
    }
    out: list[list[Event]] = []
    for p, t in zip(index["patient_id"], index["index_time"], strict=True):
        if p not in by_patient:
            out.append([])
            continue
        times, rows = by_patient[p]
        lo = np.searchsorted(times, _np_utc(t), side="right")
        hi = np.searchsorted(times, _np_utc(t + horizon), side="right")
        out.append([row_to_event(r) for r in rows[lo:hi]])
    return out


def label_index_times(
    index: pl.DataFrame, events: pl.DataFrame, outcomes: Sequence[Outcome]
) -> pl.DataFrame:
    """Add one boolean column per outcome, computed by ``Outcome.label`` on the real future."""
    horizon = max(o.horizon for o in outcomes)
    fut = futures(index, events, horizon)
    cols = {
        o.name: [o.label(t, f) for t, f in zip(index["index_time"], fut, strict=True)]
        for o in outcomes
    }
    return index.with_columns(
        pl.Series(name, vals, dtype=pl.Boolean) for name, vals in cols.items()
    )
