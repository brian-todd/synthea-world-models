"""Index sets, labels and cohort filters.

``build_index_set`` finds eligible trigger events (``IndexSpec``) and samples up to
``per_patient`` per patient.
"""

from datetime import datetime, timedelta

import polars as pl

from synthea_world_models.core.index_times import (
    deaths_from_events,
    label_index_times,
    sample_index_times,
)
from synthea_world_models.core.outcomes import DeathWithin, Outcome
from synthea_world_models.datasets import age_at, age_group_expr, processed_dir
from synthea_world_models.tasks.spec import (
    CohortSpec,
    EventMatcher,
    IndexSpec,
    PriorMatcher,
    TaskSpec,
    death_column,
)

SCAN_COLUMNS = ["patient_id", "time", "table", "code", "value", "kind", "category", "encounter_id"]


def scan_events(population: str, *matchers: EventMatcher) -> pl.DataFrame:
    """Events matching any of ``matchers``, plus every encounter START and death."""
    keep = (pl.col("table") == "death") | (
        (pl.col("table") == "encounters") & (pl.col("kind") == "start")
    )
    for m in matchers:
        keep |= m.expr()
    path = processed_dir(population) / "events.parquet"
    return pl.scan_parquet(path).select(SCAN_COLUMNS).filter(keep).collect()


def _encounter_starts(events: pl.DataFrame) -> pl.DataFrame:
    return (
        events.filter((pl.col("table") == "encounters") & (pl.col("kind") == "start"))
        .group_by("patient_id", "encounter_id")
        .agg(
            pl.col("time").min().alias("anchor"),
            pl.col("category").first().alias("index_class"),
        )
    )


def eligible(
    events: pl.DataFrame, patients: pl.DataFrame, spec: IndexSpec, end: datetime
) -> pl.DataFrame:
    """Candidates before sampling: ``patient_id, index_time, encounter_id, index_class``."""
    trig = events.filter(spec.trigger.expr()).select(
        "patient_id", pl.col("time").alias("index_time"), "encounter_id"
    )
    trig = trig.join(
        _encounter_starts(events), on=["patient_id", "encounter_id"], how="left"
    ).with_columns(pl.coalesce("anchor", "index_time").alias("anchor"))
    starts = events.filter((pl.col("table") == "encounters") & (pl.col("kind") == "start"))
    first = starts.group_by("patient_id").agg(pl.col("time").min().alias("first_start"))
    c = trig.join(first, on="patient_id", how="left").join(
        deaths_from_events(events), on="patient_id", how="left"
    )
    keep = (pl.col("death_time").is_null() | (pl.col("death_time") > pl.col("index_time"))) & (
        pl.col("index_time") + timedelta(days=spec.follow_up_days) <= end
    )
    if spec.require_prior_encounter:
        keep &= pl.col("first_start").is_not_null() & (pl.col("anchor") > pl.col("first_start"))
    c = c.filter(keep)
    # One index time per (patient, instant): the latest anchor, then the largest encounter id.
    c = (
        c.sort(
            ["patient_id", "index_time", "anchor", "encounter_id"],
            descending=[False, False, True, True],
            nulls_last=True,
        )
        .unique(subset=["patient_id", "index_time"], keep="first", maintain_order=True)
        .select("patient_id", "index_time", "encounter_id", "index_class")
    )
    if spec.min_date is not None:
        c = c.filter(pl.col("index_time") >= spec.min_date)
    if spec.max_date is not None:
        c = c.filter(pl.col("index_time") < spec.max_date)
    if spec.min_age is not None or spec.max_age is not None:
        c = c.join(patients.select("patient_id", "birthdate"), on="patient_id", how="left")
        if spec.min_age is not None:
            c = c.filter(age_at("index_time") >= spec.min_age)
        if spec.max_age is not None:
            c = c.filter(age_at("index_time") < spec.max_age)
        c = c.drop("birthdate")
    return c


def build_index_set(
    events: pl.DataFrame,
    patients: pl.DataFrame,
    spec: IndexSpec,
    end: datetime,
    age_groups: list[int],
) -> pl.DataFrame:
    """Sampled index times with patient columns, ``age``, ``age_group`` and ``n_candidates``."""
    cand = eligible(events, patients, spec, end)
    idx = sample_index_times(cand, spec.per_patient, spec.seed)
    idx = (
        idx.join(patients, on="patient_id", how="left")
        .with_columns(age_at("index_time").alias("age"))
        .with_columns(age_group_expr("age", age_groups).alias("age_group"))
        .with_columns(pl.lit(spec.follow_up_days, dtype=pl.Int32).alias("follow_up_days"))
    )
    n = cand.group_by("patient_id").len().rename({"len": "n_candidates"})
    return idx.join(n, on="patient_id", how="left")


def task_outcomes(task: TaskSpec) -> list[Outcome]:
    """The task's compiled outcomes plus a death-in-window outcome per horizon that needs it."""
    out: list[Outcome] = list(task.compiled())
    out += [DeathWithin(death_column(d), timedelta(days=d)) for d in task.death_horizons()]
    return out


def label(index: pl.DataFrame, events: pl.DataFrame, task: TaskSpec) -> pl.DataFrame:
    """One boolean column per outcome, plus ``death_<h>d`` columns (``Outcome.label``)."""
    keep = pl.col("table") == "death"
    for o in task.outcomes:
        keep |= o.event.expr()
    return label_index_times(index, events.filter(keep), task_outcomes(task))


def _prior_flag(index: pl.DataFrame, events: pl.DataFrame, m: PriorMatcher) -> pl.Series:
    """Whether each index row has a matching event at or before t (within the lookback)."""
    hits = (
        events.filter(m.expr())
        .select("patient_id", pl.col("time").alias("_hit"))
        .unique()
        .sort("patient_id", "_hit")
    )
    j = (
        index.select("patient_id", "index_time")
        .with_row_index("_row")
        .sort("patient_id", "index_time")
        .join_asof(
            hits,
            left_on="index_time",
            right_on="_hit",
            by="patient_id",
            strategy="backward",
            check_sortedness=False,
        )
    )
    ok = pl.col("_hit").is_not_null()
    if m.lookback_days is not None:
        ok &= pl.col("_hit") > pl.col("index_time") - timedelta(days=m.lookback_days)
    return j.sort("_row").select(ok.alias("flag"))["flag"]


def apply_cohort(index: pl.DataFrame, events: pl.DataFrame, cohort: CohortSpec) -> pl.DataFrame:
    """Keep rows that have every ``require_prior`` match and no ``exclude_prior`` match.

    The cohort is a subset of the index set; ``n_index`` and ``weight`` are recomputed
    over the rows kept, so each patient still weighs 1 in total.
    """
    keep = pl.Series([True] * index.height)
    for m in cohort.require_prior:
        keep &= _prior_flag(index, events, m)
    for m in cohort.exclude_prior:
        keep &= ~_prior_flag(index, events, m)
    return (
        index.filter(keep)
        .with_columns(pl.len().over("patient_id").cast(pl.UInt32).alias("n_index"))
        .with_columns((1.0 / pl.col("n_index")).alias("weight"))
    )


def cohort_matchers(cohort: CohortSpec) -> list[EventMatcher]:
    """Every matcher the cohort filters read (for ``scan_events``)."""
    return [*cohort.require_prior, *cohort.exclude_prior]
