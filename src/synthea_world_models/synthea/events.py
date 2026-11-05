"""Interim Parquet -> one row per event.

Columns: ``patient_id, time, table, code, value, value_text, unit, role, encounter_id, kind,
category, ord``.

- Records with START and STOP become separate ``start`` and ``stop`` events (encounters,
  conditions, medications, careplans). Procedures are point events at START: their STOP is
  minutes later and carries no extra information we use.
- Date-only starts (conditions, careplans) take their encounter's START time when the dates
  match, otherwise 23:59:59 that day. Date-only stops go at 23:59:59. Death is at
  23:59:59 on DEATHDATE.
- ``category`` is the encounter class for encounters and the observation category for
  observations.
- Cleaning: events after death are dropped (Synthea writes a "Death
  Certification" encounter days after death), except that an encounter in progress at
  death has its STOP clamped to the death time. Medication STOPs before START (a Synthea
  artifact) are clamped to START.
- ``ord`` fixes the order of events with the same timestamp: encounter start,
  condition starts, observations, procedures, immunizations, medication and careplan starts,
  non-encounter stops, encounter stop, death. Remaining ties break on table, code and value.
"""

from pathlib import Path

import duckdb

from synthea_world_models.config import DataConfig

END_OF_DAY = "INTERVAL '23 hours 59 minutes 59 seconds'"

ORD = {
    "encounter_start": 0,
    "condition_start": 1,
    "observation": 2,
    "procedure": 3,
    "immunization": 4,
    "other_start": 5,
    "other_stop": 6,
    "encounter_stop": 7,
    "death": 8,
}

TABLES = (
    "patients",
    "encounters",
    "conditions",
    "medications",
    "procedures",
    "observations",
    "immunizations",
    "careplans",
)


def register_interim(con: duckdb.DuckDBPyConnection, interim_dir: Path) -> None:
    """Create one view per interim Parquet table."""
    for t in TABLES:
        con.execute(f"CREATE OR REPLACE VIEW {t} AS SELECT * FROM '{interim_dir / t}.parquet'")


def _date_start(alias: str) -> str:
    """Time for a date-only START: the encounter's START if on the same (UTC) date."""
    return (
        f"CASE WHEN {alias}.start = e.start::DATE THEN e.start "
        f"ELSE ({alias}.start::TIMESTAMP + {END_OF_DAY})::TIMESTAMPTZ END"
    )


def _eod(col: str) -> str:
    return f"({col}::TIMESTAMP + {END_OF_DAY})::TIMESTAMPTZ"


def events_sql(cfg: DataConfig) -> str:
    r = cfg.roles
    excluded = ", ".join(f"'{c}'" for c in cfg.exclude_observation_codes)
    kept_observations = f"WHERE code NOT IN ({excluded})" if excluded else ""
    cols = (
        'patient_id, time, "table", code, value, value_text, unit, role, encounter_id, kind, '
        "category, ord"
    )
    parts = [
        # encounters
        f"""SELECT patient, start, 'encounters', code, NULL::DOUBLE, NULL, NULL,
            '{r["encounters"]}', id, 'start', encounterclass, {ORD["encounter_start"]}
            FROM encounters""",
        f"""SELECT patient, stop, 'encounters', code, NULL::DOUBLE, NULL, NULL,
            '{r["encounters"]}', id, 'stop', encounterclass, {ORD["encounter_stop"]} FROM encounters
            WHERE stop IS NOT NULL""",
        # conditions (date-only)
        f"""SELECT c.patient, {_date_start("c")}, 'conditions', c.code, NULL::DOUBLE, NULL, NULL,
            '{r["conditions"]}', c.encounter, 'start', NULL, {ORD["condition_start"]}
            FROM conditions c LEFT JOIN encounters e ON c.encounter = e.id""",
        f"""SELECT patient, {_eod("stop")}, 'conditions', code, NULL::DOUBLE, NULL, NULL,
            '{r["conditions"]}', encounter, 'stop', NULL, {ORD["other_stop"]}
            FROM conditions WHERE stop IS NOT NULL""",
        # observations
        f"""SELECT patient, date, 'observations', code,
            CASE WHEN type = 'numeric' THEN TRY_CAST(value AS DOUBLE) END,
            CASE WHEN type <> 'numeric' THEN value END, units, '{r["observations"]}', encounter,
            'point', category, {ORD["observation"]}
            FROM observations {kept_observations}""",
        # procedures, immunizations
        f"""SELECT patient, start, 'procedures', code, NULL::DOUBLE, NULL, NULL,
            '{r["procedures"]}', encounter, 'point', NULL, {ORD["procedure"]} FROM procedures""",
        f"""SELECT patient, date, 'immunizations', code, NULL::DOUBLE, NULL, NULL,
            '{r["immunizations"]}', encounter, 'point', NULL, {ORD["immunization"]}
            FROM immunizations""",
        # medications
        f"""SELECT patient, start, 'medications', code, NULL::DOUBLE, NULL, NULL,
            '{r["medications"]}', encounter, 'start', NULL, {ORD["other_start"]}
            FROM medications""",
        f"""SELECT patient, greatest(stop, start), 'medications', code, NULL::DOUBLE, NULL, NULL,
            '{r["medications"]}', encounter, 'stop', NULL, {ORD["other_stop"]} FROM medications
            WHERE stop IS NOT NULL""",
        # careplans (date-only)
        f"""SELECT c.patient, {_date_start("c")}, 'careplans', c.code, NULL::DOUBLE, NULL, NULL,
            '{r["careplans"]}', c.encounter, 'start', NULL, {ORD["other_start"]}
            FROM careplans c LEFT JOIN encounters e ON c.encounter = e.id""",
        f"""SELECT patient, {_eod("stop")}, 'careplans', code, NULL::DOUBLE, NULL, NULL,
            '{r["careplans"]}', encounter, 'stop', NULL, {ORD["other_stop"]}
            FROM careplans WHERE stop IS NOT NULL""",
        # death
        f"""SELECT id, {_eod("deathdate")}, 'death', 'DEATH', NULL::DOUBLE, NULL, NULL,
            '{r["death"]}', NULL, 'point', NULL, {ORD["death"]}
            FROM patients WHERE deathdate IS NOT NULL""",
    ]
    union = "\nUNION ALL\n".join(parts)
    death = (
        f"(SELECT id, {_eod('deathdate')} AS death_ts FROM patients WHERE deathdate IS NOT NULL)"
    )
    return f"""
        WITH u AS (SELECT * FROM ({union}) AS u({cols})),
        d AS {death},
        enc_start AS (SELECT id, start FROM encounters),
        cleaned AS (
            SELECT u.* REPLACE (
                CASE WHEN u."table" = 'encounters' AND u.kind = 'stop' AND u.time > d.death_ts
                     THEN d.death_ts ELSE u.time END AS time)
            FROM u LEFT JOIN d ON u.patient_id = d.id
            LEFT JOIN enc_start s ON u."table" = 'encounters' AND u.kind = 'stop'
                                  AND u.encounter_id = s.id
            WHERE d.death_ts IS NULL OR u.time <= d.death_ts
               OR (u."table" = 'encounters' AND u.kind = 'stop' AND s.start <= d.death_ts))
        SELECT * FROM cleaned
        ORDER BY patient_id, time, ord, "table", code, value NULLS FIRST,
                 value_text NULLS FIRST, encounter_id NULLS FIRST, kind
    """
