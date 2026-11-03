"""Outcomes, splits and index-time sampling: outcome edge cases and split integrity."""

import random
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from synthea_world_models.core.events import Event, Kind
from synthea_world_models.core.index_times import label_index_times, sample_index_times
from synthea_world_models.core.outcomes import DeathWithin
from synthea_world_models.core.splits import assign_splits, split_of
from synthea_world_models.tasks.spec import EventMatcher, OutcomeSpec

T = datetime(2020, 1, 1, 12, tzinfo=UTC)
H = timedelta(days=182)
UNPLANNED = ("emergency", "urgentcare", "inpatient")


def _return(name: str, categories: tuple[str, ...] | None = None):
    event = EventMatcher(table="encounters", kind="start", categories=categories)
    return OutcomeSpec(name=name, horizon_days=182, event=event).compile()


RETURN_ANY = _return("return_any")
RETURN_UNPLANNED = _return("return_unplanned", UNPLANNED)


def enc(t: datetime, cls: str = "ambulatory", kind: Kind = "start") -> Event:
    return Event("p", t, "encounters", "E", role="action", kind=kind, category=cls)


# ---------------------------------------------------------------- outcomes


def test_encounter_exactly_at_horizon_counts() -> None:
    assert RETURN_ANY.label(T, [enc(T + H)])
    assert not RETURN_ANY.label(T, [enc(T + H + timedelta(seconds=1))])


def test_encounter_at_index_time_does_not_count() -> None:
    assert not RETURN_ANY.label(T, [enc(T)])
    assert RETURN_ANY.label(T, [enc(T + timedelta(seconds=1))])


def test_only_encounter_starts_count() -> None:
    assert not RETURN_ANY.label(T, [enc(T + timedelta(days=1), kind="stop")])
    obs = Event("p", T + timedelta(days=1), "observations", "X")
    assert not RETURN_ANY.label(T, [obs])


def test_unplanned_class_filter() -> None:
    later = T + timedelta(days=10)
    assert not RETURN_UNPLANNED.label(T, [enc(later, "wellness"), enc(later, "ambulatory")])
    for cls in UNPLANNED:
        assert RETURN_UNPLANNED.label(T, [enc(later, cls)])


def test_death_in_window() -> None:
    death = Event("p", T + timedelta(days=30), "death", "DEATH", role="context")
    assert DeathWithin("death", H).label(T, [death])
    assert not DeathWithin("death", H).label(T, [enc(T + timedelta(days=30))])
    # sensitivity labeling: a return before death counts, events after death don't exist
    assert RETURN_ANY.label(T, [enc(T + timedelta(days=10)), death])
    assert not RETURN_ANY.label(T, [death])


def test_event_requires_timezone() -> None:
    with pytest.raises(ValueError, match="timezone"):
        Event("p", datetime(2020, 1, 1), "encounters", "E")  # noqa: DTZ001


# ---------------------------------------------------------------- splits


def test_splits_disjoint_stable_and_balanced() -> None:
    ids = [f"patient-{i}" for i in range(20_000)]
    a = assign_splits(ids, "salt")
    shuffled = ids[:]
    random.Random(0).shuffle(shuffled)
    assert assign_splits(shuffled, "salt") == a  # independent of order
    assert all(split_of(p, "salt") == s for p, s in list(a.items())[:100])
    counts = {s: sum(v == s for v in a.values()) / len(ids) for s in ("train", "val", "test")}
    assert counts["train"] == pytest.approx(0.8, abs=0.01)
    assert counts["val"] == pytest.approx(0.1, abs=0.01)
    assert counts["test"] == pytest.approx(0.1, abs=0.01)
    # each patient has exactly one split
    assert len(a) == len(set(ids))
    assert assign_splits(ids, "other-salt") != a


# ---------------------------------------------------------------- index times


def _candidates(n_patients: int, per_patient: int) -> pl.DataFrame:
    rows = [
        (f"p{i}", T + timedelta(days=j), f"e{i}-{j}", "ambulatory")
        for i in range(n_patients)
        for j in range(per_patient)
    ]
    return pl.DataFrame(
        rows,
        schema={
            "patient_id": pl.String,
            "index_time": pl.Datetime("us", "UTC"),
            "encounter_id": pl.String,
            "index_class": pl.String,
        },
        orient="row",
    )


def test_sampling_is_seeded_and_order_independent() -> None:
    cand = _candidates(30, 12)
    a = sample_index_times(cand, 5, seed=1)
    b = sample_index_times(cand.sample(fraction=1.0, shuffle=True, seed=3), 5, seed=1)
    assert a.equals(b)
    assert not a.equals(sample_index_times(cand, 5, seed=2))
    per = a.group_by("patient_id").agg(pl.len(), pl.col("weight").sum())
    assert per["len"].max() == 5
    assert per["weight"].to_list() == pytest.approx([1.0] * per.height)
    # a patient's choice doesn't depend on other patients
    alone = sample_index_times(cand.filter(pl.col("patient_id") == "p7"), 5, seed=1)
    assert (
        alone["index_time"].to_list()
        == a.filter(pl.col("patient_id") == "p7")["index_time"].to_list()
    )


def test_few_candidates_all_kept() -> None:
    got = sample_index_times(_candidates(3, 2), 5, seed=0)
    assert got.height == 6
    assert set(got["weight"].to_list()) == {0.5}


def test_labels_ignore_events_outside_window() -> None:
    idx = _candidates(1, 1)
    t = idx["index_time"].item()
    base = [enc(t + timedelta(days=100), "emergency")]
    outside = [
        enc(t - timedelta(days=1), "emergency"),
        enc(t, "emergency"),
        enc(t + H + timedelta(seconds=1), "emergency"),
    ]

    def events_frame(evs: list[Event]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "patient_id": ["p0"] * len(evs),
                "time": [e.time for e in evs],
                "table": [e.table for e in evs],
                "code": [e.code for e in evs],
                "kind": [e.kind for e in evs],
                "category": [e.category for e in evs],
                "role": [e.role for e in evs],
            },
            schema_overrides={"time": pl.Datetime("us", "UTC")},
        )

    outcomes = [RETURN_ANY, RETURN_UNPLANNED]
    a = label_index_times(idx, events_frame(base), outcomes)
    b = label_index_times(idx, events_frame(sorted(base + outside, key=lambda e: e.time)), outcomes)
    assert a.select("return_any", "return_unplanned").row(0) == (True, True)
    assert a.equals(b)
    none = label_index_times(idx, events_frame(sorted(outside, key=lambda e: e.time)), outcomes)
    assert none.select("return_any", "return_unplanned").row(0) == (False, False)


def test_age_groups() -> None:
    from synthea_world_models.datasets import age_group_expr

    ages = pl.DataFrame({"age": [0.0, 17.99, 18.0, 39.9, 40.0, 64.9, 65.0, 104.0]})
    got = ages.select(age_group_expr("age", [0, 18, 40, 65]).alias("g"))["g"].to_list()
    assert got == ["0-17", "0-17", "18-39", "18-39", "40-64", "40-64", "65+", "65+"]
