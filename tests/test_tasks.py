"""Task specs, the generic index builder and cohort filters."""

import random
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest
from pydantic import ValidationError

from synthea_world_models.config import CONFIG_DIR, load_data_config
from synthea_world_models.core.events import Event
from synthea_world_models.core.index_times import row_to_event
from synthea_world_models.synthea.events import events_sql
from synthea_world_models.tasks.index import apply_cohort, eligible, label
from synthea_world_models.tasks.spec import (
    CohortSpec,
    EventMatcher,
    IndexSpec,
    OutcomeSpec,
    PriorMatcher,
    TaskSpec,
    load_task,
)

T = datetime(2020, 1, 1, 12, tzinfo=UTC)
END = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
UNPLANNED = ("emergency", "urgentcare", "inpatient")
SCHEMA = {
    "patient_id": pl.String,
    "time": pl.Datetime("us", "UTC"),
    "table": pl.String,
    "code": pl.String,
    "value": pl.Float64,
    "kind": pl.String,
    "category": pl.String,
    "encounter_id": pl.String,
}


def ev(p, t, table, code="X", value=None, kind="point", category=None, enc=None) -> dict:
    return {
        "patient_id": p,
        "time": t,
        "table": table,
        "code": code,
        "value": value,
        "kind": kind,
        "category": category,
        "encounter_id": enc,
    }


def encounter(p: str, eid: str, start: datetime, stop: datetime, cls: str) -> list[dict]:
    eid = f"{p}{eid}"  # globally unique, as in Synthea
    return [
        ev(p, start, "encounters", "E", kind="start", category=cls, enc=eid),
        ev(p, stop, "encounters", "E", kind="stop", category=cls, enc=eid),
    ]


def frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SCHEMA)


def spec(**kw) -> IndexSpec:
    return IndexSpec(follow_up_days=182, seed=1, **kw)


# ------------------------------------------------------------------ matchers


def _random_events(n: int, seed: int) -> list[Event]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        table = rng.choice(["encounters", "observations", "conditions", "death"])
        out.append(
            Event(
                "p",
                T + timedelta(days=rng.randint(-10, 200)),
                table,
                rng.choice(["A", "B", "4548-4"]),
                value=rng.choice([None, 5.0, 6.5, 7.0]),
                kind=rng.choice(["point", "start", "stop"]),
                category=rng.choice([None, "inpatient", "ambulatory", "laboratory"]),
            )
        )
    return out


MATCHERS = [
    EventMatcher(table="encounters"),
    EventMatcher(table="encounters", kind="start", categories=UNPLANNED),
    EventMatcher(table="observations", codes=("4548-4",), value_min=6.5),
    EventMatcher(table="observations", value_max=6.5),
    EventMatcher(table="conditions", codes=("A", "B"), kind="start"),
    EventMatcher(table="death"),
]


@pytest.mark.parametrize("m", MATCHERS)
def test_matcher_expr_agrees_with_matches(m: EventMatcher) -> None:
    events = _random_events(400, seed=3)
    cols = ("patient_id", "time", "table", "code", "value", "kind", "category")
    df = pl.DataFrame([{c: getattr(e, c) for c in cols} for e in events])
    assert df.select(m.expr())[:, 0].to_list() == [m.matches(e) for e in events]


def test_value_range_needs_a_value() -> None:
    m = EventMatcher(table="observations", value_min=0)
    assert not m.matches(Event("p", T, "observations", "X"))
    assert m.matches(Event("p", T, "observations", "X", value=0.0))
    with pytest.raises(ValidationError):
        EventMatcher(table="observations", value_min=2, value_max=1)


def test_min_count_and_window() -> None:
    o = OutcomeSpec(
        name="two_ed",
        horizon_days=30,
        min_count=2,
        event=EventMatcher(table="encounters", kind="start", categories=("emergency",)),
    ).compile()

    def e(d: int) -> Event:
        return Event(
            "p", T + timedelta(days=d), "encounters", "E", kind="start", category="emergency"
        )

    assert not o.label(T, [e(1)])
    assert o.label(T, [e(1), e(30)])
    assert not o.label(T, [e(0), e(1)])  # at t doesn't count
    assert not o.label(T, [e(1), e(31)])


# ------------------------------------------------------------------ spec validation


def test_spec_validation() -> None:
    death = EventMatcher(table="death")
    with pytest.raises(ValidationError, match="death = 'include'"):
        OutcomeSpec(name="mortality", horizon_days=365, event=death)
    OutcomeSpec(name="mortality", horizon_days=365, event=death, death="include")
    o = OutcomeSpec(name="x", horizon_days=365, event=EventMatcher(table="encounters"))
    with pytest.raises(ValidationError, match="exceeds"):
        TaskSpec(name="t", index=spec(), outcomes=(o,))
    o2 = o.model_copy(update={"horizon_days": 30})
    with pytest.raises(ValidationError, match="duplicate"):
        TaskSpec(name="t", index=spec(), outcomes=(o2, o2))
    with pytest.raises(ValidationError):
        EventMatcher.model_validate({"table": "encounters", "class": "inpatient"})


def test_index_key_depends_on_spec_and_population() -> None:
    a = spec()
    assert a.key("main") == spec().key("main")
    assert a.key("main") != a.key("ood")
    assert a.key("main") != spec(min_age=18).key("main")


def test_return_6mo_task_loads() -> None:
    task = load_task("return_6mo")
    assert [o.name for o in task.outcomes] == ["return_any", "return_unplanned"]
    assert task.index.follow_up_days == 182
    assert task.death_horizons() == [182]


# ------------------------------------------------------------------ index sets


def _encounter_rows() -> list[dict]:
    rows: list[dict] = []
    # p1: first encounter (no prior), then two more; the last stops too late for follow-up
    rows += encounter("p1", "a", T, T + DAY, "wellness")
    rows += encounter("p1", "b", T + 10 * DAY, T + 11 * DAY, "ambulatory")
    rows += encounter("p1", "c", T + 20 * DAY, T + 20 * DAY, "emergency")
    rows += encounter("p1", "d", END - 100 * DAY, END - 99 * DAY, "ambulatory")
    # p2: two encounters stopping at the same instant; later start wins; dies later
    rows += encounter("p2", "a", T, T + DAY, "wellness")
    rows += encounter("p2", "b", T + 2 * DAY, T + 5 * DAY, "inpatient")
    rows += encounter("p2", "c", T + 4 * DAY, T + 5 * DAY, "emergency")
    rows += encounter("p2", "d", T + 30 * DAY, T + 31 * DAY, "ambulatory")
    rows.append(ev("p2", T + 31 * DAY, "death", "DEATH"))
    # p3: one encounter only
    rows += encounter("p3", "a", T, T + DAY, "wellness")
    return rows


def test_eligibility_rules() -> None:
    events = frame(_encounter_rows())
    patients = pl.DataFrame({"patient_id": ["p1", "p2", "p3"], "birthdate": [date(1980, 1, 1)] * 3})
    got = eligible(events, patients, spec(), END).sort("patient_id", "index_time")
    assert got.select("patient_id", "encounter_id", "index_class").rows() == [
        ("p1", "p1b", "ambulatory"),
        ("p1", "p1c", "emergency"),
        ("p2", "p2c", "emergency"),
    ]


def test_prior_encounter_and_alive_are_strict() -> None:
    m = timedelta(minutes=30)
    rows: list[dict] = []
    rows += encounter("a", "first", T, T + m, "wellness")
    rows += encounter("a", "same_start", T, T + 2 * m, "ambulatory")  # not prior: same start
    rows += encounter("a", "ok", T + DAY, T + DAY + m, "ambulatory")
    rows += encounter("b", "1", T, T + m, "ambulatory")
    rows += encounter("b", "2", T + DAY, T + DAY + m, "ambulatory")  # dies at its stop
    rows += encounter("b", "3", T + 2 * DAY, T + 2 * DAY + m, "ambulatory")  # after death
    rows.append(ev("b", T + DAY + m, "death", "DEATH"))
    patients = pl.DataFrame({"patient_id": ["a", "b"], "birthdate": [date(1980, 1, 1)] * 2})
    got = eligible(frame(rows), patients, spec(), END)
    assert got["encounter_id"].to_list() == ["aok"]


def test_non_encounter_trigger_anchors_on_its_encounter() -> None:
    rows = _encounter_rows()
    # a diagnosis in p1's first encounter (no prior) and in its second (prior: "a")
    rows.append(ev("p1", T + DAY, "conditions", "D", kind="start", enc="p1a"))
    rows.append(ev("p1", T + 11 * DAY, "conditions", "D", kind="start", enc="p1b"))
    rows.append(ev("p3", T + 3 * DAY, "conditions", "D", kind="start"))  # no encounter: anchor t
    events = frame(rows)
    patients = pl.DataFrame({"patient_id": ["p1", "p2", "p3"], "birthdate": [date(1980, 1, 1)] * 3})
    s = spec(trigger=EventMatcher(table="conditions", codes=("D",)))
    got = eligible(events, patients, s, END).sort("patient_id", "index_time")
    assert got.select("patient_id", "index_time", "index_class").rows() == [
        ("p1", T + 11 * DAY, "ambulatory"),
        ("p3", T + 3 * DAY, None),
    ]
    s2 = spec(trigger=EventMatcher(table="conditions"), require_prior_encounter=False)
    assert eligible(events, patients, s2, END).height == 3


def test_age_and_date_limits() -> None:
    events = frame(_encounter_rows())
    patients = pl.DataFrame(
        {
            "patient_id": ["p1", "p2", "p3"],
            "birthdate": [date(2005, 1, 1), date(1950, 1, 1), date(1950, 1, 1)],
        }
    )
    assert set(eligible(events, patients, spec(min_age=18), END)["patient_id"]) == {"p2"}
    assert set(eligible(events, patients, spec(max_age=18), END)["patient_id"]) == {"p1"}
    late = spec(min_date=T + 15 * DAY)
    assert eligible(events, patients, late, END)["encounter_id"].to_list() == ["p1c"]


# ------------------------------------------------------------------ cohorts and labels


def _index(times: list[tuple[str, datetime]]) -> pl.DataFrame:
    return pl.DataFrame(
        {"patient_id": [p for p, _ in times], "index_time": [t for _, t in times]},
        schema={"patient_id": pl.String, "index_time": pl.Datetime("us", "UTC")},
    )


def test_cohort_filters_with_lookback() -> None:
    events = frame(
        [
            ev("p1", T, "conditions", "DM", kind="start"),
            ev("p2", T + 100 * DAY, "conditions", "DM", kind="start"),
        ]
    )
    idx = _index([("p1", T), ("p1", T + 400 * DAY), ("p2", T + 50 * DAY), ("p3", T)])
    dm = PriorMatcher(table="conditions", codes=("DM",))
    excl = apply_cohort(idx, events, CohortSpec(exclude_prior=(dm,)))
    # at the index time counts as prior; p2's diagnosis is after its index time
    assert excl.select("patient_id", "index_time").rows() == [("p2", T + 50 * DAY), ("p3", T)]
    recent = dm.model_copy(update={"lookback_days": 365})
    req = apply_cohort(idx, events, CohortSpec(require_prior=(recent,)))
    assert req.select("patient_id", "index_time").rows() == [("p1", T)]


def test_labels_from_task_include_death_columns() -> None:
    a1c = OutcomeSpec(
        name="a1c_high",
        horizon_days=90,
        event=EventMatcher(table="observations", codes=("4548-4",), value_min=6.5),
    )
    mort = OutcomeSpec(
        name="mortality", horizon_days=180, event=EventMatcher(table="death"), death="include"
    )
    task = TaskSpec(name="t", index=spec(), outcomes=(a1c, mort))
    events = frame(
        [
            ev("p1", T + 10 * DAY, "observations", "4548-4", value=6.4),
            ev("p1", T + 20 * DAY, "observations", "4548-4", value=6.5),
            ev("p2", T + 10 * DAY, "observations", "4548-4", value=8.0),
            ev("p2", T + 100 * DAY, "death", "DEATH"),
        ]
    )
    idx = _index([("p1", T), ("p1", T + 15 * DAY), ("p2", T + 50 * DAY)])
    out = label(idx, events, task)
    assert out["a1c_high"].to_list() == [True, True, False]
    assert out["mortality"].to_list() == [False, False, True]
    assert out["death_90d"].to_list() == [False, False, True]
    assert "death_180d" not in out.columns


def test_row_to_event_round_trip_keeps_value() -> None:
    r = ev("p", T, "observations", "4548-4", value=7.0)
    assert row_to_event(r).value == 7.0


# ------------------------------------------------------------------ simulability and counts


def test_matching_tokens() -> None:
    from synthea_world_models.tasks.simulability import matching_tokens
    from tests.tok_fixtures import fitted

    tok, _ = fitted()
    start = EventMatcher(table="encounters", kind="start", categories=("inpatient",))
    toks = matching_tokens(start, tok)
    assert toks
    assert all(t.startswith("encounters:inpatient/") and "UNK" not in t for t in toks)
    stop = EventMatcher(table="encounters", kind="stop", categories=("inpatient",), codes=("E1",))
    assert matching_tokens(stop, tok) == ["encounters.stop:inpatient"]
    assert matching_tokens(EventMatcher(table="conditions", codes=("C1",)), tok) == [
        "conditions:C1"
    ]
    assert matching_tokens(EventMatcher(table="conditions", codes=("nope",)), tok) == []
    assert matching_tokens(EventMatcher(table="death"), tok) == ["DEATH"]
    # value ranges don't restrict tokens (values are drawn within bins)
    obs = EventMatcher(table="observations", codes=("8302-2",), value_min=1e9)
    assert matching_tokens(obs, tok) == ["observations:8302-2"]


def test_threshold_bins() -> None:
    from synthea_world_models.tasks.simulability import threshold_bins
    from tests.tok_fixtures import fitted

    tok, _ = fitted()
    cuts = tok.cuts["8302-2"]
    on = threshold_bins(
        EventMatcher(table="observations", codes=("8302-2",), value_min=cuts[2]), tok
    )
    assert on[0]["on_cut"]
    assert on[0]["bin"] == 3
    mid = (cuts[2] + cuts[3]) / 2
    inside = threshold_bins(
        EventMatcher(table="observations", codes=("8302-2",), value_max=mid), tok
    )
    assert not inside[0]["on_cut"]
    assert inside[0]["bin"] == 3
    assert 0 < inside[0]["bin_share_on_outcome_side"] < 1


def test_audit_sample_is_order_independent() -> None:
    from synthea_world_models.tasks.simulability import audit_sample

    idx = _index([(f"p{i}", T + i * DAY) for i in range(50)])
    a = audit_sample(idx, 10)
    b = audit_sample(idx.reverse(), 10)
    assert a.height == 10
    assert a.equals(b)
    assert audit_sample(idx, 100).height == 50


def test_split_counts_primary_set_and_weights() -> None:
    from synthea_world_models.tasks.build import split_counts

    o = OutcomeSpec(name="y", horizon_days=30, event=EventMatcher(table="encounters"))
    task = TaskSpec(name="t", index=spec(), outcomes=(o,))
    rows = pl.DataFrame(
        {
            "patient_id": ["a", "a", "b", "c"],
            "split": ["test"] * 4,
            "y": [True, False, True, False],
            "death_30d": [False, False, False, True],
        }
    )
    (c,) = split_counts(rows, task)
    assert (c["index_times"], c["patients"], c["positives"], c["deaths_excluded"]) == (3, 2, 2, 1)
    assert c["rate"] == pytest.approx((0.5 + 1.0) / 2)  # a: 1/2, b: 1


def test_load_task_path_is_relative_to_the_working_directory(monkeypatch) -> None:
    monkeypatch.chdir(CONFIG_DIR)
    assert load_task("tasks/return_6mo.toml").name == "return_6mo"
    monkeypatch.chdir(CONFIG_DIR.parent)
    assert load_task("configs/tasks/return_6mo.toml").name == "return_6mo"


def test_events_sql_keeps_observations_without_exclusions() -> None:
    cfg = load_data_config()
    assert "NOT IN ('QALY'" in events_sql(cfg)
    empty = cfg.model_copy(update={"exclude_observation_codes": []})
    assert "NOT IN" not in events_sql(empty)
