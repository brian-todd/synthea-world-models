"""Build tiny interim Parquet datasets by hand, typed by ``synthea.schema``."""

from pathlib import Path
from typing import Any

import duckdb

from synthea_world_models.synthea.schema import SCHEMAS, parquet_name


def write_interim(directory: Path, data: dict[str, list[dict[str, Any]]]) -> Path:
    """Write one Parquet file per table; tables missing from ``data`` are written empty.

    Row dicts use lower-case column names; missing columns are NULL. Values are given as
    strings and cast to the schema type.
    """
    directory.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    for table, schema in SCHEMAS.items():
        cols = [(parquet_name(c.name), c.type) for c in schema]
        con.execute(f"CREATE TABLE {table} ({', '.join(f'{n} {t}' for n, t in cols)})")
        for row in data.get(table, []):
            unknown = set(row) - {n for n, _ in cols}
            assert not unknown, f"{table}: unknown columns {unknown}"
            values = [row.get(n) for n, _ in cols]
            placeholders = ", ".join(f"CAST(? AS {t})" for _, t in cols)
            con.execute(f"INSERT INTO {table} VALUES ({placeholders})", values)
        con.execute(f"COPY {table} TO '{directory / table}.parquet' (FORMAT parquet)")
    return directory


def encounter(
    id: str, patient: str, start: str, stop: str, cls: str = "ambulatory", code: str = "E1"
) -> dict[str, Any]:
    return {
        "id": id,
        "patient": patient,
        "start": start,
        "stop": stop,
        "encounterclass": cls,
        "code": code,
    }


def patient(id: str, birthdate: str = "1980-01-01", deathdate: str | None = None) -> dict[str, Any]:
    return {
        "id": id,
        "birthdate": birthdate,
        "deathdate": deathdate,
        "race": "white",
        "ethnicity": "nonhispanic",
        "gender": "F",
        "state": "Massachusetts",
    }
