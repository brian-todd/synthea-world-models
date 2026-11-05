"""Simulation runs over a task's index set (``swm wm simulate``).

A run stores its futures for ``swm wm score`` (``wm.score``):

- ``estimates.parquet``: one row per index time (``key, patient_id, index_time, ...``);
- ``futures.parquet``: one row per future (``key, sample, stop, n_tokens``);
- ``future_tokens.npy``, ``future_times.npy`` (seconds from the index time) and
  ``future_offsets.npy`` (where each future starts).
"""

import json
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from synthea_world_models.config import WorldModelConfig
from synthea_world_models.runs import RunContext
from synthea_world_models.tasks.build import index_set_path
from synthea_world_models.tokenizer.store import TokenStore, store_dir
from synthea_world_models.tokenizer.vocab import Tokenizer
from synthea_world_models.wm.model import GPT
from synthea_world_models.wm.simulate import Future, Item, Simulator


def index_frame(population: str, index_key: str, split: str | None) -> pl.DataFrame:
    """A task index set (``swm task build``) with ``key`` and ``index_s`` columns."""
    path = index_set_path(population, index_key)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `swm task build` first")
    idx = pl.read_parquet(path)
    if split is not None and split != "all":
        splits = sorted(idx["split"].unique().to_list())
        idx = idx.filter(pl.col("split") == split)
        if idx.is_empty():
            raise ValueError(f"{population} has no index times in split {split!r}, only {splits}")
    return idx.with_columns(pl.col("index_time").dt.epoch("s").alias("index_s")).with_row_index(
        "key"
    )


def items(idx: pl.DataFrame, store: TokenStore) -> Iterator[Item]:
    """Each index time's history up to and including the index time."""
    for row in idx.select("key", "patient_id", "index_s").iter_rows(named=True):
        info = store.info(row["patient_id"])
        tokens, times = store.patient(row["patient_id"])
        n = int(np.searchsorted(times, row["index_s"], side="right"))
        yield Item(
            row["key"],
            row["patient_id"],
            row["index_s"],
            np.asarray(tokens[:n]),
            np.asarray(times[:n]),
            info["sex"],
            info["birth_s"],
        )


def history_lengths(idx: pl.DataFrame, store: TokenStore) -> pl.DataFrame:
    n = []
    for pid, t in zip(idx["patient_id"], idx["index_s"], strict=True):
        _, times = store.patient(pid)
        n.append(int(np.searchsorted(times, t, side="right")))
    return pl.DataFrame({"key": idx["key"], "n_history": n})


class FutureWriter:
    """Collects the futures of a simulation run and writes them (see the module docstring)."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.futures: list[dict[str, Any]] = []
        self.tokens: list[np.ndarray] = []
        self.times: list[np.ndarray] = []

    def __call__(self, item: Item, futures: list[Future]) -> None:
        self.rows.append(
            {
                "key": item.key,
                "mean_tokens": float(np.mean([len(f.tokens) for f in futures])),
                "cap_hits": sum(f.stop == "cap" for f in futures),
            }
        )
        for j, f in enumerate(futures):
            self.futures.append(
                {"key": item.key, "sample": j, "stop": f.stop, "n_tokens": len(f.tokens)}
            )
            self.tokens.append(f.tokens)
            self.times.append((f.times - item.index_s).astype(np.int32))

    def write(self, out: Path, idx: pl.DataFrame) -> None:
        est = pl.DataFrame(self.rows).sort("key")
        idx.join(est, on="key", how="inner").write_parquet(out / "estimates.parquet")
        pl.DataFrame(self.futures).write_parquet(out / "futures.parquet")
        lengths = np.array([len(t) for t in self.tokens], dtype=np.int64)
        np.save(out / "future_offsets.npy", np.concatenate([[0], np.cumsum(lengths)]))
        np.save(
            out / "future_tokens.npy",
            np.concatenate(self.tokens) if self.tokens else np.zeros(0, np.uint16),
        )
        np.save(
            out / "future_times.npy",
            np.concatenate(self.times) if self.times else np.zeros(0, np.int32),
        )


def run_simulation(
    model: GPT,
    tok: Tokenizer,
    cfg: WorldModelConfig,
    population: str,
    idx: pl.DataFrame,
    days: int,
    run: RunContext,
    device: torch.device,
) -> dict[str, Any]:
    """Simulate K futures for each row of ``idx`` (``index_frame``) and store them."""
    store = TokenStore.open(store_dir(cfg.tokenizer, population))
    # longest histories first, so groups running together read similar KV spans; results
    # don't depend on the order
    idx = idx.join(history_lengths(idx, store), on="key").sort(
        "n_history", "key", descending=[True, False]
    )
    sim = Simulator(model, tok, cfg.simulate, timedelta(days=days), device)
    writer = FutureWriter()
    bar = tqdm(total=idx.height, desc=f"simulate {population}")
    stats = sim.run(items(idx, store), writer, progress=bar.update)
    bar.close()
    writer.write(run.dir, idx)
    summary = {
        "index_times": idx.height,
        **stats.as_dict(),
        "kv_cache_gb": sim.cache.nbytes / 1e9,
        "n_samples": cfg.simulate.n_samples,
        "max_new_tokens": cfg.simulate.max_new_tokens,
    }
    run.log(event="simulate", **summary)
    run.path("summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary
