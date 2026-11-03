"""Synthea CSVs -> typed Parquet in ``data/interim/<pop>/``.

Every table is read with explicit types from ``schema.py``. Ingest fails if a header differs
from the schema, a value doesn't parse, a required column has nulls, or the row count differs
from the generation manifest.
"""

import csv
import json
from pathlib import Path
from typing import Any

import duckdb

from synthea_world_models.synthea.schema import SCHEMAS, parquet_name


class SchemaError(RuntimeError):
    pass


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    return con


def read_header(path: Path) -> list[str]:
    with path.open(newline="") as f:
        return next(csv.reader(f))


def ingest_table(
    con: duckdb.DuckDBPyConnection, table: str, csv_path: Path, out_path: Path
) -> dict[str, Any]:
    schema = SCHEMAS[table]
    expected = [c.name for c in schema]
    header = read_header(csv_path)
    if header != expected:
        raise SchemaError(f"{csv_path}: header {header} != schema {expected}")

    columns = "{" + ", ".join(f"'{c.name}': '{c.type}'" for c in schema) + "}"
    select = ", ".join(f'"{c.name}" AS {parquet_name(c.name)}' for c in schema)
    src = (
        f"read_csv('{csv_path}', header=true, auto_detect=false, delim=',', quote='\"', "
        f"escape='\"', columns={columns}, strict_mode=true)"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY (SELECT {select} FROM {src}) TO '{out_path}' (FORMAT parquet)")

    nulls_sql = ", ".join(f"count(*) - count({parquet_name(c.name)})" for c in schema)
    row = con.execute(f"SELECT count(*), {nulls_sql} FROM '{out_path}'").fetchone()
    assert row is not None
    rows, *nulls = row
    null_counts = {parquet_name(c.name): int(n) for c, n in zip(schema, nulls, strict=True)}
    missing = {
        parquet_name(c.name): null_counts[parquet_name(c.name)]
        for c in schema
        if c.required and null_counts[parquet_name(c.name)]
    }
    if missing:
        raise SchemaError(f"{csv_path}: nulls in required columns {missing}")
    return {"rows": int(rows), "nulls": null_counts, "bytes": out_path.stat().st_size}


def ingest_population(raw_dir: Path, out_dir: Path, tables: list[str]) -> dict[str, Any]:
    manifest = json.loads((raw_dir / "manifest.json").read_text())
    con = connect()
    results: dict[str, Any] = {}
    for table in tables:
        csv_path = raw_dir / "csv" / f"{table}.csv"
        info = ingest_table(con, table, csv_path, out_dir / f"{table}.parquet")
        expected_rows = manifest["files"][f"csv/{table}.csv"]["rows"]
        if info["rows"] != expected_rows:
            raise SchemaError(f"{table}: {info['rows']} rows, manifest says {expected_rows}")
        results[table] = info
    summary = {"raw_dir": str(raw_dir), "raw_manifest_files": manifest["files"], "tables": results}
    (out_dir / "ingest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
