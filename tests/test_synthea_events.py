from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pytest

from synthea_world_models.config import load_data_config
from synthea_world_models.synthea.events import events_sql, register_interim
from tests.synthea_fixtures import encounter, patient, write_interim


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


def events_for(tmp_path: Path, data: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    write_interim(tmp_path, data)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    register_interim(con, tmp_path)
    con.execute(f"CREATE TABLE events AS {events_sql(load_data_config())}")
    rel = con.sql('SELECT * FROM events ORDER BY patient_id, time, ord, "table", code')
    cols = rel.columns
    return [dict(zip(cols, r, strict=True)) for r in rel.fetchall()]


def test_date_only_starts_and_stops(tmp_path: Path) -> None:
    evs = events_for(
        tmp_path,
        {
            "patients": [patient("p")],
            "encounters": [encounter("e1", "p", "2020-03-01 10:00:00", "2020-03-01 10:15:00")],
            "conditions": [
                # same date as the encounter: takes the encounter's START time
                {
                    "start": "2020-03-01",
                    "stop": "2020-03-05",
                    "patient": "p",
                    "encounter": "e1",
                    "code": "C_SAME",
                },
                # a later date: end of that day
                {"start": "2020-03-02", "patient": "p", "encounter": "e1", "code": "C_LATER"},
            ],
        },
    )
    by = {(e["code"], e["kind"]): e["time"] for e in evs}
    assert by[("C_SAME", "start")] == ts("2020-03-01 10:00:00")
    assert by[("C_SAME", "stop")] == ts("2020-03-05 23:59:59")
    assert by[("C_LATER", "start")] == ts("2020-03-02 23:59:59")


def test_same_time_order(tmp_path: Path) -> None:
    t = "2020-03-01 10:00:00"
    evs = events_for(
        tmp_path,
        {
            "patients": [patient("p", deathdate="2020-03-01")],
            # zero-length encounter so its stop shares the timestamp
            "encounters": [encounter("e1", "p", t, t)],
            "conditions": [{"start": "2020-03-01", "patient": "p", "encounter": "e1", "code": "C"}],
            "observations": [
                {
                    "date": t,
                    "patient": "p",
                    "encounter": "e1",
                    "code": "O",
                    "value": "1.5",
                    "type": "numeric",
                    "category": "vital-signs",
                }
            ],
            "procedures": [{"start": t, "stop": t, "patient": "p", "encounter": "e1", "code": "P"}],
            "immunizations": [{"date": t, "patient": "p", "encounter": "e1", "code": "I"}],
            "medications": [
                {"start": t, "stop": t, "patient": "p", "encounter": "e1", "code": "M"}
            ],
        },
    )
    at_t = [(e["table"], e["kind"]) for e in evs if e["time"] == ts(t)]
    assert at_t == [
        ("encounters", "start"),
        ("conditions", "start"),
        ("observations", "point"),
        ("procedures", "point"),
        ("immunizations", "point"),
        ("medications", "start"),
        ("medications", "stop"),
        ("encounters", "stop"),
    ]
    assert evs[-1]["table"] == "death"
    assert evs[-1]["time"] == ts("2020-03-01 23:59:59")
    obs = next(e for e in evs if e["table"] == "observations")
    assert obs["value"] == 1.5
    assert obs["value_text"] is None
    assert obs["category"] == "vital-signs"


def test_roles_and_encounter_class(tmp_path: Path) -> None:
    evs = events_for(
        tmp_path,
        {
            "patients": [patient("p")],
            "encounters": [
                encounter("e1", "p", "2020-01-01 00:00:00", "2020-01-01 01:00:00", cls="emergency")
            ],
            "conditions": [{"start": "2020-01-01", "patient": "p", "encounter": "e1", "code": "C"}],
        },
    )
    enc = [e for e in evs if e["table"] == "encounters"]
    assert {e["category"] for e in enc} == {"emergency"}
    assert {e["role"] for e in enc} == {"action"}
    assert next(e for e in evs if e["table"] == "conditions")["role"] == "observation"


def test_death_cleaning(tmp_path: Path) -> None:
    evs = events_for(
        tmp_path,
        {
            "patients": [patient("p", deathdate="2020-05-10")],
            "encounters": [
                # in progress at death: STOP clamped to the death time
                encounter(
                    "e_inp", "p", "2020-05-10 20:00:00", "2020-05-11 03:00:00", cls="inpatient"
                ),
                # death certification days later: dropped entirely
                encounter(
                    "e_cert",
                    "p",
                    "2020-05-15 09:00:00",
                    "2020-05-15 09:15:00",
                    cls="wellness",
                    code="308646001",
                ),
            ],
            "observations": [
                {
                    "date": "2020-05-15 09:00:00",
                    "patient": "p",
                    "encounter": "e_cert",
                    "code": "69453-9",
                    "value": "COPD",
                    "type": "text",
                    "category": "exam",
                },
                # quality-of-life metrics are excluded by config
                {
                    "date": "2020-01-01 00:00:00",
                    "patient": "p",
                    "code": "QALY",
                    "value": "30",
                    "type": "numeric",
                },
            ],
        },
    )
    death = ts("2020-05-10 23:59:59")
    assert all(e["time"] <= death for e in evs)
    assert {e["encounter_id"] for e in evs if e["table"] == "encounters"} == {"e_inp"}
    stop = next(e for e in evs if e["table"] == "encounters" and e["kind"] == "stop")
    assert stop["time"] == death
    assert [e["table"] for e in evs][-2:] == ["encounters", "death"]
    assert not any(e["code"] in {"QALY", "69453-9"} for e in evs)


def test_medication_stop_before_start_clamped(tmp_path: Path) -> None:
    evs = events_for(
        tmp_path,
        {
            "patients": [patient("p")],
            "encounters": [encounter("e1", "p", "2020-01-10 00:00:00", "2020-01-10 01:00:00")],
            "medications": [
                {
                    "start": "2020-01-10 00:00:00",
                    "stop": "2020-01-04 00:00:00",
                    "patient": "p",
                    "encounter": "e1",
                    "code": "M",
                }
            ],
        },
    )
    med = {e["kind"]: e["time"] for e in evs if e["table"] == "medications"}
    assert med["stop"] == med["start"]


@pytest.mark.parametrize("missing_stop", [True, False])
def test_open_records_have_no_stop_event(tmp_path: Path, missing_stop: bool) -> None:
    evs = events_for(
        tmp_path,
        {
            "patients": [patient("p")],
            "encounters": [encounter("e1", "p", "2020-01-10 00:00:00", "2020-01-10 01:00:00")],
            "medications": [
                {
                    "start": "2020-01-10 00:00:00",
                    "stop": None if missing_stop else "2020-02-10 00:00:00",
                    "patient": "p",
                    "encounter": "e1",
                    "code": "M",
                }
            ],
        },
    )
    kinds = sorted(e["kind"] for e in evs if e["table"] == "medications")
    assert kinds == (["start"] if missing_stop else ["start", "stop"])
