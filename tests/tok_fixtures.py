"""A small synthetic corpus and a tokenizer fit on it, for tokenizer tests."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from synthea_world_models.config import TokenizerConfig
from synthea_world_models.core.events import Event
from synthea_world_models.tokenizer.codec import events_to_frame
from synthea_world_models.tokenizer.vocab import Tokenizer, fit

T0 = datetime(2000, 1, 1, tzinfo=UTC)
CLASSES = ["wellness", "ambulatory", "emergency", "inpatient"]
ENC_CODES = ["E1", "E2"]
NUMERIC = ["8302-2", "29463-7"]
TEXT = {"72166-2": ["Never", "Former", "Current"]}
CONDITIONS = ["C1", "C2", "C3"]
MEDS = ["M1", "M2"]
PROCS = ["P1", "P2"]

TEST_CONFIG = TokenizerConfig(
    fit_population="fixture",
    context_length=64,
    min_code_count=3,
    n_value_bins=10,
    max_text_values=20,
    gap_edges_days=[30, 90, 182, 365],
    age_edges=[1, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90],
    gap_quantiles=11,
    value_quantiles=11,
    min_gap_pool=5,
)


def visit(
    pid: str, t: datetime, cls: str, code: str, rng: np.random.Generator, n_inner: int = 3
) -> list[Event]:
    """One encounter: start, a few same-time events, stop 15 minutes later."""
    out = [Event(pid, t, "encounters", code, role="action", kind="start", category=cls)]
    for _ in range(n_inner):
        r = rng.random()
        if r < 0.4:
            c = NUMERIC[int(rng.integers(len(NUMERIC)))]
            out.append(Event(pid, t, "observations", c, value=float(rng.normal(100, 20))))
        elif r < 0.6:
            base, values = next(iter(TEXT.items()))
            v = values[int(rng.integers(len(values)))]
            out.append(Event(pid, t, "observations", f"{base}={v}"))
        elif r < 0.8:
            c = CONDITIONS[int(rng.integers(len(CONDITIONS)))]
            out.append(Event(pid, t, "conditions", c, kind="start"))
        else:
            c = PROCS[int(rng.integers(len(PROCS)))]
            out.append(Event(pid, t, "procedures", c, role="action"))
    stop = t + timedelta(minutes=15)
    out.append(Event(pid, stop, "encounters", code, role="action", kind="stop", category=cls))
    return out


def patient_timeline(pid: str, rng: np.random.Generator, n_visits: int = 12) -> list[Event]:
    t = T0 + timedelta(days=int(rng.integers(0, 365)))
    events: list[Event] = []
    for _ in range(n_visits):
        cls = CLASSES[int(rng.integers(len(CLASSES)))]
        code = ENC_CODES[int(rng.integers(len(ENC_CODES)))]
        events += visit(pid, t, cls, code, rng)
        # gaps spanning all bins
        t += timedelta(days=float(rng.choice([3, 10, 45, 120, 250, 500])), hours=2)
    return events


def corpus(n_patients: int = 40, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    events: list[Event] = []
    for i in range(n_patients):
        events += patient_timeline(f"p{i:03d}", rng)
    return events_to_frame(events)


def fitted(n_patients: int = 40, seed: int = 0) -> tuple[Tokenizer, pl.DataFrame]:
    df = corpus(n_patients, seed)
    ids = set(df["patient_id"].to_list())
    tok = fit(df.lazy().with_columns(pl.lit(0).alias("ord")), ["F"] * len(ids), ids, TEST_CONFIG)
    return tok, df
