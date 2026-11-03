"""Processed datasets per population (``swm data build``).

``data/processed/<pop>/``:

- ``events.parquet``: the cleaned event table (``synthea/events.py``). Text-valued
  observations carry their value in the code, ``<loinc>=<value>``; the tokenizer decides,
  from train only, which of those get their own token.
- ``patients.parquet``: ``patient_id, sex, birthdate, death_time, race, ethnicity, split``.
  Race and ethnicity are kept for subgroup reporting only; they are never model inputs.

Index times and labels are per task (``tasks``).
"""

from pathlib import Path

import duckdb
import polars as pl

from synthea_world_models.config import DataConfig, resolve
from synthea_world_models.core.splits import assign_splits
from synthea_world_models.synthea.events import END_OF_DAY, events_sql, register_interim

PROCESSED = Path("data/processed")
INTERIM = Path("data/interim")


def processed_dir(population: str) -> Path:
    return resolve(PROCESSED) / population


def build_events(population: str, cfg: DataConfig) -> Path:
    """Write the population's ``events.parquet`` and ``patients.parquet`` (with splits)."""
    out = processed_dir(population)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    register_interim(con, resolve(INTERIM) / population)
    con.execute(f"""
        COPY (
            SELECT * REPLACE (
                CASE WHEN "table" = 'observations' AND value_text IS NOT NULL
                     THEN code || '=' || value_text ELSE code END AS code)
            FROM ({events_sql(cfg)})
        ) TO '{out / "events.parquet"}' (FORMAT parquet, ROW_GROUP_SIZE 1000000)""")
    patients = con.sql(f"""
            SELECT id AS patient_id, gender AS sex, birthdate,
                   (deathdate::TIMESTAMP + {END_OF_DAY})::TIMESTAMPTZ AS death_time,
                   race, ethnicity
            FROM patients ORDER BY id""").pl()
    if population in cfg.splits.test_only_populations:
        split = pl.lit(population)
    else:
        mapping = assign_splits(patients["patient_id"].to_list(), cfg.splits.salt)
        split = pl.col("patient_id").replace_strict(mapping)
    patients = patients.with_columns(split.alias("split"))
    patients.write_parquet(out / "patients.parquet")
    return out


def load_patients(population: str) -> pl.DataFrame:
    return pl.read_parquet(processed_dir(population) / "patients.parquet")


def age_group_expr(col: str, edges: list[int]) -> pl.Expr:
    """Label age groups by their lower edges; ages below the first edge get null."""
    expr = pl.lit(None, dtype=pl.String)
    # build from the lowest edge up, so the outermost (first-checked) branch is the highest
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else None
        label = f"{lo}-{hi - 1}" if hi is not None else f"{lo}+"
        expr = pl.when(pl.col(col) >= lo).then(pl.lit(label)).otherwise(expr)
    return expr


def age_at(time_col: str) -> pl.Expr:
    return (pl.col(time_col).dt.date() - pl.col("birthdate")).dt.total_days() / 365.2425
