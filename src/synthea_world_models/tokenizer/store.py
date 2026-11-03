"""Flat token storage per population.

``data/tokens/<tokenizer>/<population>/``:

- ``tokens.npy`` (uint16), ``times.npy`` (int64 epoch seconds): every patient's full
  timeline, concatenated
- ``patients.parquet``: ``patient_id, split, sex, birth_s, start, end`` (token slice)

Arrays are opened as read-only memmaps. The prefix isn't stored; ``codec.build_input`` adds it
for each window.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

from synthea_world_models.config import resolve
from synthea_world_models.tokenizer.codec import EVENT_COLUMNS, encode_frame
from synthea_world_models.tokenizer.vocab import Tokenizer

TOKENIZERS = Path("data/tokenizers")
TOKENS = Path("data/tokens")


def tokenizer_path(name: str) -> Path:
    return resolve(TOKENIZERS) / name / "tokenizer.json"


def store_dir(tokenizer_name: str, population: str) -> Path:
    return resolve(TOKENS) / tokenizer_name / population


def build_store(
    events_path: Path,
    patients: pl.DataFrame,
    tok: Tokenizer,
    out_dir: Path,
    chunk_size: int = 500,
) -> dict[str, int]:
    """Encode every patient in ``patients`` (columns ``patient_id, split, sex, birthdate``)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = sorted(patients["patient_id"].to_list())
    tokens: list[np.ndarray] = []
    times: list[np.ndarray] = []
    spans: dict[str, tuple[int, int]] = {}
    offset = 0
    scan = pl.scan_parquet(events_path).select(EVENT_COLUMNS)
    for i in tqdm(range(0, len(pids), chunk_size), desc=f"encode {out_dir.name}"):
        chunk = pids[i : i + chunk_size]
        df = scan.filter(pl.col("patient_id").is_in(chunk)).collect()
        enc = encode_frame(df, tok)
        for j, p in enumerate(enc.patient_ids):
            spans[p] = (offset + int(enc.offsets[j]), offset + int(enc.offsets[j + 1]))
        tokens.append(enc.tokens)
        times.append(enc.times)
        offset += len(enc.tokens)
    np.save(out_dir / "tokens.npy", np.concatenate(tokens))
    np.save(out_dir / "times.npy", np.concatenate(times))
    birth = pl.col("birthdate").cast(pl.Datetime("us", "UTC")).dt.epoch("s")
    meta = (
        patients.select("patient_id", "split", "sex", birth.alias("birth_s"))
        .with_columns(
            pl.col("patient_id")
            .replace_strict({p: s[0] for p, s in spans.items()}, default=0)
            .cast(pl.Int64)
            .alias("start"),
            pl.col("patient_id")
            .replace_strict({p: s[1] for p, s in spans.items()}, default=0)
            .cast(pl.Int64)
            .alias("end"),
        )
        .sort("patient_id")
    )
    meta.write_parquet(out_dir / "patients.parquet")
    summary = {"patients": meta.height, "tokens": offset, "vocab": len(tok.vocab)}
    (out_dir / "store.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


@dataclass
class TokenStore:
    tokens: np.ndarray
    times: np.ndarray
    patients: pl.DataFrame

    @classmethod
    def open(cls, directory: Path) -> TokenStore:
        return cls(
            np.load(directory / "tokens.npy", mmap_mode="r"),
            np.load(directory / "times.npy", mmap_mode="r"),
            pl.read_parquet(directory / "patients.parquet"),
        )

    def __post_init__(self) -> None:
        self.row = {p: i for i, p in enumerate(self.patients["patient_id"])}
        self._start = self.patients["start"].to_numpy()
        self._end = self.patients["end"].to_numpy()

    def patient(self, patient_id: str) -> tuple[np.ndarray, np.ndarray]:
        r = self.row[patient_id]
        s, e = self._start[r], self._end[r]
        return self.tokens[s:e], self.times[s:e]

    def info(self, patient_id: str) -> dict:
        return self.patients.row(self.row[patient_id], named=True)
