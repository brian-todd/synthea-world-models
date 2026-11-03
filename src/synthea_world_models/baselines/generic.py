"""Generic baseline features for any task, from events at or before t.

- ``age``, ``male``, ``index_class`` (the anchor encounter's class; categorical)
- bag of codes: per vocabulary code (a point or start event code with its own token),
  its count in (t - 30 d, t], (t - 365 d, t] and all history
- common labs: the latest value and days since it, for the ``n_labs`` numeric observation codes
  with the most train patients
- days since the last encounter start of each class
- task-aware: per outcome (except death), days since the last matching event and its count in
  each window

The vocabulary, labs and classes come from the train population's code catalog (train
patients only), so every population gets the same columns. Counts are sparse; "days since" and
lab values are NaN when there is no such event.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import scipy.sparse as sp

from synthea_world_models.tasks.codes import load_catalog
from synthea_world_models.tasks.spec import OutcomeSpec

WINDOWS = (("30d", 30), ("1y", 365), ("all", None))
DAY_S = 86_400.0
_UNSAFE = re.compile(r'[\[\]{}:,"\s]')  # LightGBM rejects JSON characters in feature names


def safe(name: str) -> str:
    return _UNSAFE.sub("_", name)


@dataclass(frozen=True)
class Vocab:
    codes: pl.DataFrame  # table, code, col
    labs: list[str]
    classes: list[str]

    @classmethod
    def from_catalog(cls, population: str, tokenizer: str, n_labs: int = 50) -> Vocab:
        cat = load_catalog(population, tokenizer)
        codes = (
            cat.filter(pl.col("has_token") & (pl.col("table") != "death"))
            .sort("table", "code")
            .select("table", "code")
            .with_row_index("col")
            .with_columns(pl.col("col").cast(pl.Int64))
        )
        labs = (
            cat.filter((pl.col("table") == "observations") & pl.col("binned"))
            .sort(["n_patients", "code"], descending=[True, False])
            .head(n_labs)["code"]
            .to_list()
        )
        enc = cat.filter((pl.col("table") == "encounters") & pl.col("categories").is_not_null())
        classes = sorted({c for s in enc["categories"].to_list() for c in s.split(",") if c})
        return cls(codes, labs, classes)


@dataclass
class Features:
    x: sp.csr_matrix
    names: list[str]
    categorical: list[str] = field(default_factory=list)

    def rows(self, mask: np.ndarray) -> sp.csr_matrix:
        return self.x[np.flatnonzero(mask)]


def _con(events_path: Path, rows: pl.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    idx = rows.select("patient_id", "index_time").with_row_index("row")
    con.register("idx", idx.to_arrow())
    con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{events_path}')")
    return con


def _window_counts() -> str:
    """Count columns over events ``e`` joined to index times ``i``."""
    cols = []
    for name, days in WINDOWS:
        cond = "TRUE" if days is None else f"e.time > i.index_time - INTERVAL {days} DAY"
        cols.append(f'count(*) FILTER (WHERE {cond}) AS "n_{name}"')
    return ", ".join(cols)


def bag_of_codes(con: duckdb.DuckDBPyConnection, vocab: Vocab, n_rows: int) -> sp.csr_matrix:
    con.register("vocab", vocab.codes.to_arrow())
    long = con.sql(f"""
        WITH e AS (
            SELECT ev.patient_id, ev.time, v.col
            FROM ev JOIN vocab v ON v."table" = ev."table" AND v.code = ev.code
            WHERE ev.kind IN ('start', 'point'))
        SELECT i.row, e.col, {_window_counts()}
        FROM idx i JOIN e ON e.patient_id = i.patient_id AND e.time <= i.index_time
        GROUP BY ALL""").pl()
    n_codes = vocab.codes.height
    r = long["row"].to_numpy()
    c = long["col"].to_numpy()
    blocks = []
    for name, _ in WINDOWS:
        v = long[f"n_{name}"].to_numpy().astype(np.float32)
        nz = v > 0
        blocks.append(sp.csr_matrix((v[nz], (r[nz], c[nz])), shape=(n_rows, n_codes)))
    return sp.hstack(blocks, format="csr")


def bag_names(vocab: Vocab) -> list[str]:
    base = [f"{t}={c}" for t, c in vocab.codes.select("table", "code").iter_rows()]
    return [f"n_{w}|{b}" for w, _ in WINDOWS for b in base]


def _since(time_col: str = "t_last") -> str:
    return f"epoch(i.index_time - {time_col}) / {DAY_S}"


def dense_features(
    con: duckdb.DuckDBPyConnection,
    rows: pl.DataFrame,
    vocab: Vocab,
    outcomes: list[OutcomeSpec],
    events: pl.LazyFrame,
) -> pl.DataFrame:
    n = rows.height
    out = pl.DataFrame({"row": np.arange(n, dtype=np.uint32)})
    labs = pl.DataFrame({"code": vocab.labs})
    con.register("labs", labs.to_arrow())
    lab = con.sql(f"""
        SELECT i.row, e.code, arg_max(e.value, e.time) AS value, {_since("max(e.time)")} AS days
        FROM idx i JOIN ev e ON e.patient_id = i.patient_id AND e.time <= i.index_time
        WHERE e."table" = 'observations' AND e.value IS NOT NULL
          AND e.code IN (SELECT code FROM labs)
        GROUP BY i.row, i.index_time, e.code""").pl()
    for code in vocab.labs:
        part = lab.filter(pl.col("code") == code).select(
            "row",
            pl.col("value").alias(f"lab_value|{code}"),
            pl.col("days").alias(f"lab_days|{code}"),
        )
        out = out.join(part, on="row", how="left")
    enc = con.sql(f"""
        SELECT i.row, e.category AS cls, {_since("max(e.time)")} AS days
        FROM idx i JOIN ev e ON e.patient_id = i.patient_id AND e.time <= i.index_time
        WHERE e."table" = 'encounters' AND e.kind = 'start'
        GROUP BY i.row, i.index_time, e.category""").pl()
    for c in vocab.classes:
        part = enc.filter(pl.col("cls") == c).select("row", pl.col("days").alias(f"enc_days|{c}"))
        out = out.join(part, on="row", how="left")
    for o in outcomes:
        if o.event.table == "death":
            continue
        m = events.filter(o.event.expr()).select("patient_id", "time").collect()
        con.register("m", m.to_arrow())
        part = con.sql(f"""
            SELECT i.row, {_since("max(e.time)")} AS "days", {_window_counts()}
            FROM idx i JOIN m e ON e.patient_id = i.patient_id AND e.time <= i.index_time
            GROUP BY i.row, i.index_time""").pl()
        con.unregister("m")
        part = part.rename({c: f"task_{c}|{o.name}" for c in part.columns if c != "row"})
        out = out.join(part, on="row", how="left").with_columns(
            pl.col(f"task_n_{w}|{o.name}").fill_null(0) for w, _ in WINDOWS
        )
    return out.sort("row").drop("row")


def generic_features(
    events_path: Path, rows: pl.DataFrame, vocab: Vocab, outcomes: list[OutcomeSpec]
) -> Features:
    """One feature row per task row (same order)."""
    con = _con(events_path, rows)
    events = pl.scan_parquet(events_path)
    codes = {c: i for i, c in enumerate(vocab.classes)}
    head = rows.select(
        pl.col("age").cast(pl.Float64),
        (pl.col("sex") == "M").cast(pl.Float64).alias("male"),
        pl.col("index_class").replace_strict(codes, default=len(codes)).cast(pl.Float64),
    )
    dense = pl.concat([head, dense_features(con, rows, vocab, outcomes, events)], how="horizontal")
    bag = bag_of_codes(con, vocab, rows.height)
    x = sp.hstack([sp.csr_matrix(dense.to_numpy().astype(np.float32)), bag], format="csr")
    names = [safe(c) for c in dense.columns] + [safe(c) for c in bag_names(vocab)]
    if len(set(names)) != len(names):
        raise ValueError("feature names collide after sanitizing")
    return Features(x, names, ["index_class"])
