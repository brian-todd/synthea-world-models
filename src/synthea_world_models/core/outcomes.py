"""Outcomes are functions over event sequences.

The same functions label a patient's real future and score simulated futures, so label and
prediction logic can't drift apart. The window is (index_time, index_time + horizon]: an
encounter at the index time itself doesn't count, one at exactly the horizon does.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from synthea_world_models.core.events import Event


class Outcome(Protocol):
    # ``name`` and ``horizon`` are read-only so frozen dataclasses satisfy the protocol.
    @property
    def name(self) -> str: ...
    @property
    def horizon(self) -> timedelta: ...

    def label(self, index_time: datetime, future: Sequence[Event]) -> bool: ...


def in_window(index_time: datetime, horizon: timedelta, t: datetime) -> bool:
    return index_time < t <= index_time + horizon


@dataclass(frozen=True)
class DeathWithin:
    """Death in the window. Used to exclude deaths from an outcome's primary set."""

    name: str
    horizon: timedelta

    def label(self, index_time: datetime, future: Sequence[Event]) -> bool:
        return any(
            e.table == "death" and in_window(index_time, self.horizon, e.time) for e in future
        )
