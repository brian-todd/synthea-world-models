"""Task specs: event matchers, outcomes, index sets, cohorts.

A task is a TOML file in ``configs/tasks/``: one index set (when to predict) and one or more
outcomes (what to predict). Specs are plain data; ``OutcomeSpec.compile`` turns an outcome into
the ``Outcome`` protocol that labels real futures and scores simulated ones alike.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Self

import polars as pl
from pydantic import Field, model_validator

from synthea_world_models.config import CONFIG_DIR, StrictModel, load_config
from synthea_world_models.core.events import Event, Kind
from synthea_world_models.core.outcomes import in_window

Table = Literal[
    "encounters",
    "conditions",
    "observations",
    "procedures",
    "immunizations",
    "medications",
    "careplans",
    "death",
]
TASKS_DIR = CONFIG_DIR / "tasks"


class EventMatcher(StrictModel):
    """Which events count. Unset fields match anything.

    ``codes`` are exact event codes (text observations have codes ``<loinc>=<value>``).
    ``categories`` are encounter classes, or observation categories (``laboratory``, ...).
    A value range (inclusive) only matches events that have a numeric value.
    """

    table: Table
    kind: Kind | None = None
    codes: tuple[str, ...] | None = Field(default=None, min_length=1)
    categories: tuple[str, ...] | None = Field(default=None, min_length=1)
    value_min: float | None = None
    value_max: float | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (
            self.value_min is not None
            and self.value_max is not None
            and self.value_min > self.value_max
        ):
            raise ValueError("value_min > value_max")
        return self

    @property
    def has_value_range(self) -> bool:
        return self.value_min is not None or self.value_max is not None

    def matches(self, e: Event) -> bool:
        if e.table != self.table:
            return False
        if self.kind is not None and e.kind != self.kind:
            return False
        if self.codes is not None and e.code not in self.codes:
            return False
        if self.categories is not None and e.category not in self.categories:
            return False
        if self.has_value_range:
            if e.value is None:
                return False
            if self.value_min is not None and e.value < self.value_min:
                return False
            if self.value_max is not None and e.value > self.value_max:
                return False
        return True

    def expr(self) -> pl.Expr:
        """The same test as ``matches``, over an event table."""
        x = pl.col("table") == self.table
        if self.kind is not None:
            x &= pl.col("kind") == self.kind
        if self.codes is not None:
            x &= pl.col("code").is_in(list(self.codes))
        if self.categories is not None:
            x &= pl.col("category").is_in(list(self.categories))
        if self.value_min is not None:
            x &= pl.col("value") >= self.value_min
        if self.value_max is not None:
            x &= pl.col("value") <= self.value_max
        if self.has_value_range:
            x &= pl.col("value").is_not_null()
        return x.fill_null(False)


class OutcomeSpec(StrictModel):
    """At least ``min_count`` matching events in (t, t + horizon].

    ``death``: ``exclude`` puts index times with a death in the window in a sensitivity set
    and leaves them out of the primary set. ``include`` keeps them in the primary
    set, labeled from events before death; mortality outcomes must use it.
    """

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    horizon_days: int = Field(gt=0)
    event: EventMatcher
    min_count: int = Field(default=1, ge=1)
    death: Literal["exclude", "include"] = "exclude"
    description: str = ""

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.event.table == "death" and self.death != "include":
            raise ValueError(f"{self.name}: a death outcome needs death = 'include'")
        return self

    def compile(self) -> EventOutcome:
        return EventOutcome(
            self.name, timedelta(days=self.horizon_days), self.event, self.min_count
        )


@dataclass(frozen=True)
class EventOutcome:
    """An ``Outcome`` compiled from an ``OutcomeSpec``."""

    name: str
    horizon: timedelta
    event: EventMatcher
    min_count: int = 1

    def label(self, index_time: datetime, future: Sequence[Event]) -> bool:
        n = 0
        for e in future:
            if in_window(index_time, self.horizon, e.time) and self.event.matches(e):
                n += 1
                if n >= self.min_count:
                    return True
        return False


def encounter_stop() -> EventMatcher:
    return EventMatcher(table="encounters", kind="stop")


class IndexSpec(StrictModel):
    """When to predict: at the time of a trigger event, if eligible, sampled per patient.

    Eligibility:
    - the patient is alive at the index time (death strictly later);
    - ``require_prior_encounter``: an encounter started strictly before the trigger's anchor.
      The anchor is the start of the encounter the trigger belongs to (for an encounter STOP,
      that encounter itself), or the trigger's time if it has no encounter;
    - full follow-up: index time + ``follow_up_days`` on or before the data end date;
    - age at the index time in [min_age, max_age) and index time in [min_date, max_date).

    Triggers at the same instant give one index time, attributed to the latest anchor.
    Up to ``per_patient`` eligible times are kept per patient by smallest hash key.
    """

    trigger: EventMatcher = Field(default_factory=encounter_stop)
    follow_up_days: int = Field(gt=0)
    require_prior_encounter: bool = True
    min_age: float | None = None
    max_age: float | None = None
    min_date: datetime | None = None
    max_date: datetime | None = None
    per_patient: int = Field(default=5, gt=0)
    seed: int

    @model_validator(mode="after")
    def _check(self) -> Self:
        for d in (self.min_date, self.max_date):
            if d is not None and d.tzinfo is None:
                raise ValueError("index dates must be timezone-aware")
        return self

    def key(self, population: str) -> str:
        """Content hash identifying this index set in a population."""
        payload = json.dumps(
            {"population": population, "index": self.model_dump(mode="json")}, sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


class PriorMatcher(EventMatcher):
    """A matcher over history: events at or before the index time, within the lookback."""

    lookback_days: int | None = Field(default=None, gt=0)


class CohortSpec(StrictModel):
    """Filters applied after sampling, so a cohort is a subset of its index set."""

    require_prior: tuple[PriorMatcher, ...] = ()
    exclude_prior: tuple[PriorMatcher, ...] = ()


class Populations(StrictModel):
    """Models are fit on ``train`` (by split); each other ``eval`` population is a test set."""

    train: str = "main"
    eval: tuple[str, ...] = ("main", "ood")


class TaskSpec(StrictModel):
    """One index set (when to predict) and one or more outcomes (what to predict)."""

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    description: str = ""
    populations: Populations = Field(default_factory=Populations)
    index: IndexSpec
    cohort: CohortSpec = Field(default_factory=CohortSpec)
    outcomes: tuple[OutcomeSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        names = [o.name for o in self.outcomes]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: duplicate outcome names")
        for o in self.outcomes:
            if o.horizon_days > self.index.follow_up_days:
                raise ValueError(
                    f"{o.name}: horizon {o.horizon_days} d exceeds the index set's follow-up "
                    f"of {self.index.follow_up_days} d"
                )
        return self

    def compiled(self) -> list[EventOutcome]:
        return [o.compile() for o in self.outcomes]

    def death_horizons(self) -> list[int]:
        """Horizons (days) that need a death-in-window column."""
        return sorted({o.horizon_days for o in self.outcomes if o.death == "exclude"})


def death_column(days: int) -> str:
    return f"death_{days}d"


def load_task(name_or_path: str | Path) -> TaskSpec:
    """A task by name (``configs/tasks/<name>.toml``) or a path from the working directory."""
    p = Path(name_or_path)
    p = p.resolve() if p.suffix == ".toml" else TASKS_DIR / f"{name_or_path}.toml"
    task = load_config(TaskSpec, p)
    if p.stem != task.name:
        raise ValueError(f"task file {p.name} defines task {task.name!r}")
    return task
