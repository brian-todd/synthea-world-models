"""The event record shared by real timelines and simulated futures.

``kind`` (point, start or stop) and ``category`` (encounter class or observation category) let
outcomes match decoded simulated events the same way as real ones.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

Role = Literal["action", "observation", "context"]
Kind = Literal["point", "start", "stop"]


@dataclass(frozen=True, slots=True)
class Event:
    patient_id: str
    time: datetime
    table: str
    code: str
    value: float | None = None
    unit: str | None = None
    role: Role = "observation"
    kind: Kind = "point"
    category: str | None = None

    def __post_init__(self) -> None:
        if self.time.tzinfo is None:
            raise ValueError("Event.time must be timezone-aware")
