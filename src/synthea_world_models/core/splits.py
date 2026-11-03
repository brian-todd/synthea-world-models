"""Patient-level splits from a salted hash of the patient ID (80/10/10)."""

import hashlib
from collections.abc import Iterable
from typing import Literal

Split = Literal["train", "val", "test"]


def bucket(patient_id: str, salt: str) -> int:
    digest = hashlib.sha256(f"{salt}:{patient_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100


def split_of(patient_id: str, salt: str, train: int = 80, val: int = 10) -> Split:
    b = bucket(patient_id, salt)
    if b < train:
        return "train"
    if b < train + val:
        return "val"
    return "test"


def assign_splits(patient_ids: Iterable[str], salt: str) -> dict[str, Split]:
    return {p: split_of(p, salt) for p in patient_ids}
