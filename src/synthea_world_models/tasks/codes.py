"""Code lookup for writing task specs (``swm codes search``).

A catalog row per (table, event code): Synthea's description, train counts (events and
patients, point and start events only), and how the tokenizer sees the code: whether it has its
own token, and whether its values are binned into deciles.
"""

from pathlib import Path

import duckdb
import polars as pl

from synthea_world_models.config import resolve
from synthea_world_models.datasets import INTERIM, processed_dir
from synthea_world_models.tokenizer.codec import parse_token
from synthea_world_models.tokenizer.store import tokenizer_path
from synthea_world_models.tokenizer.vocab import DEATH, Tokenizer

DESCRIBED = (
    "conditions",
    "encounters",
    "observations",
    "procedures",
    "immunizations",
    "medications",
    "careplans",
)


def descriptions(population: str) -> pl.DataFrame:
    """``table, code, description``: the most common description per code in the raw data."""
    interim = resolve(INTERIM) / population
    con = duckdb.connect()
    parts = [
        f"SELECT '{t}' AS \"table\", CAST(code AS VARCHAR) AS code, description "
        f"FROM '{interim / t}.parquet'"
        for t in DESCRIBED
    ]
    sql = f"""
        SELECT "table", code, mode(description) AS description
        FROM ({" UNION ALL ".join(parts)}) GROUP BY ALL"""
    return con.sql(sql).pl()


def train_counts(population: str) -> pl.DataFrame:
    """``table, code, base_code, n_events, n_patients, categories`` over train patients'
    point and start events. ``categories`` are encounter classes or observation categories."""
    pdir = processed_dir(population)
    train = pl.scan_parquet(pdir / "patients.parquet").filter(pl.col("split") == "train")
    ev = (
        pl.scan_parquet(pdir / "events.parquet")
        .select("patient_id", "table", "code", "kind", "category")
        .filter(pl.col("kind") != "stop")
        .join(train.select("patient_id"), on="patient_id", how="semi")
    )
    return (
        ev.group_by("table", "code")
        .agg(
            pl.len().alias("n_events"),
            pl.col("patient_id").n_unique().alias("n_patients"),
            pl.col("category").drop_nulls().unique().sort().str.join(",").alias("categories"),
        )
        .with_columns(pl.col("code").str.split("=").list.first().alias("base_code"))
        .collect()
    )


def token_view(tok: Tokenizer) -> pl.DataFrame:
    """``table, code, tokens, binned`` for codes that have their own tokens."""
    rows: dict[tuple[str, str], list[str]] = {}
    for t in tok.vocab:
        if ":" not in t and t != DEATH:
            continue
        table, kind, code, _ = parse_token(t)
        if kind == "stop" or code == "UNK":
            continue
        rows.setdefault((table, code), []).append(t)
    return pl.DataFrame(
        {
            "table": [k[0] for k in rows],
            "code": [k[1] for k in rows],
            "tokens": list(rows.values()),
            "binned": [k[1] in tok.cuts for k in rows],
        },
        schema={
            "table": pl.String,
            "code": pl.String,
            "tokens": pl.List(pl.String),
            "binned": pl.Boolean,
        },
    )


def catalog(population: str, tokenizer: str) -> pl.DataFrame:
    tok = Tokenizer.load(tokenizer_path(tokenizer))
    counts = train_counts(population)
    desc = descriptions(population).rename({"code": "base_code"})
    out = (
        counts.join(desc, on=["table", "base_code"], how="left")
        .join(token_view(tok), on=["table", "code"], how="left")
        .with_columns(
            pl.col("tokens").is_not_null().alias("has_token"),
            pl.col("binned").fill_null(False),
        )
    )
    return out.select(
        "table",
        "code",
        "description",
        "categories",
        "n_events",
        "n_patients",
        "has_token",
        "binned",
        "tokens",
    ).sort("n_events", descending=True)


def search(
    cat: pl.DataFrame, query: str, table: str | None = None, limit: int | None = 30
) -> pl.DataFrame:
    """Rows whose code or description contains every word of ``query`` (case-insensitive)."""
    hay = pl.concat_str(
        pl.col("code"),
        pl.col("description").fill_null(""),
        pl.col("categories").fill_null(""),
        separator=" ",
    )
    hay = hay.str.to_lowercase()
    keep = pl.lit(True)
    for w in query.lower().split():
        keep &= hay.str.contains(w, literal=True)
    if table is not None:
        keep &= pl.col("table") == table
    out = cat.filter(keep)
    return out.head(limit) if limit else out


def cache_path(population: str, tokenizer: str) -> Path:
    return processed_dir(population) / f"codes_{tokenizer}.parquet"


def load_catalog(population: str, tokenizer: str, rebuild: bool = False) -> pl.DataFrame:
    p = cache_path(population, tokenizer)
    if rebuild or not p.exists():
        catalog(population, tokenizer).write_parquet(p)
    return pl.read_parquet(p)
