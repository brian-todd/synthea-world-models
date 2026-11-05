"""Scoring stored simulated futures against a task's outcomes (``swm wm score``).

A simulation run stores every future (``future_tokens.npy``, ``future_times.npy`` as offsets
from the index time, ``future_offsets.npy``, ``futures.parquet``). Scoring decodes each future
(values from ``decode_rng``, so rescoring reproduces them; encounter stops take the code of
the encounter open in the history) and labels it with each compiled outcome, so a new outcome
costs a CPU pass, not a GPU run.

A future's death time is its DEATH token's offset, so a run at horizon H scores any outcome
with horizon h <= H: the future "died in the window" if it ended at DEATH within h. A DEATH
at offset 0 (sampled with no gap) counts as a death right after the index time.

Per (index time, outcome) the scores are counts:
- ``k``: futures; ``n_dead``: futures that died within h;
- ``r_all``: futures with the outcome; ``r_alive``: those among futures that didn't die.

``p_sim`` (primary) is r_alive / (k - n_dead), or r_all / k if every future died; for
``death = "include"`` outcomes it is r_all / k. ``p_sim_sens`` is r_all / k.
"""

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from tqdm import tqdm

from synthea_world_models.core.events import Role
from synthea_world_models.runs import RunContext, run_config
from synthea_world_models.tasks.build import load_task_rows
from synthea_world_models.tasks.sets import primary
from synthea_world_models.tasks.spec import OutcomeSpec, TaskSpec
from synthea_world_models.tokenizer.codec import decode
from synthea_world_models.tokenizer.store import TokenStore, store_dir, tokenizer_path
from synthea_world_models.tokenizer.vocab import Tokenizer
from synthea_world_models.wm.simulate import STOP_DEATH, TokenTables, decode_rng

DAY_S = 86_400
SCORE_KEYS = ("patient_id", "index_time")
SIM_COLS = ("p_sim", "p_sim_sens", "n", "k", "n_dead")


@dataclass
class StoredFutures:
    """A simulation run's futures, in the order they were written."""

    tokens: np.ndarray
    times: np.ndarray  # int32 offsets from the index time, per token
    offsets: np.ndarray  # (n_futures + 1,)
    futures: pl.DataFrame  # key, sample, stop, ...
    index: pl.DataFrame  # key, patient_id, index_time, index_s
    seed: int
    horizon_days: int

    @classmethod
    def open(cls, run: Path) -> StoredFutures:
        conf = run_config(run)
        est = pl.read_parquet(
            run / "estimates.parquet", columns=["key", "patient_id", "index_time"]
        )
        return cls(
            np.load(run / "future_tokens.npy", mmap_mode="r"),
            np.load(run / "future_times.npy", mmap_mode="r"),
            np.load(run / "future_offsets.npy"),
            pl.read_parquet(run / "futures.parquet", columns=["key", "sample", "stop"]),
            est.with_columns(pl.col("index_time").dt.epoch("s").alias("index_s")),
            int(conf["model"]["simulate"]["seed"]),
            int(conf["settings"]["horizon_days"]),
        )

    def death_offsets(self) -> np.ndarray:
        """Seconds from the index time to DEATH per future; -1 if it didn't die."""
        died = (self.futures["stop"] == STOP_DEATH).to_numpy()
        last = np.maximum(self.offsets[1:] - 1, 0)
        out = np.full(len(died), -1, dtype=np.int64)
        out[died] = np.asarray(self.times[last[died]], dtype=np.int64)
        return out


def score(
    stored: StoredFutures,
    outcomes: list[OutcomeSpec],
    store: TokenStore,
    tok: Tokenizer,
    roles: Mapping[str, Role],
    keys: set[int] | None = None,
    progress: bool = True,
) -> pl.DataFrame:
    """Counts per (key, outcome): ``k, n_dead, r_alive, r_all``. ``keys`` limits the index times."""
    for o in outcomes:
        if o.horizon_days > stored.horizon_days:
            raise ValueError(
                f"{o.name}: horizon {o.horizon_days} d exceeds the run's {stored.horizon_days} d"
            )
    compiled = [o.compile() for o in outcomes]
    tables = TokenTables(tok)
    death_s = stored.death_offsets()
    info = {r[0]: r[1:] for r in stored.index.select("key", "patient_id", "index_s").iter_rows()}
    fut = stored.futures.with_row_index("_i")
    if keys is not None:
        fut = fut.filter(pl.col("key").is_in(list(keys)))
    rows: list[dict[str, Any]] = []
    groups = fut.group_by("key", maintain_order=True)
    bar = tqdm(total=fut["key"].n_unique(), desc="score", leave=False, disable=not progress)
    for (key,), g in groups:
        pid, index_s = info[key]
        hist, htimes = store.patient(pid)
        n_hist = int(np.searchsorted(htimes, index_s, side="right"))
        open_enc = tables.open_encounters(np.asarray(hist[:n_hist]))
        t0 = datetime.fromtimestamp(index_s, UTC)
        labels = np.zeros((len(compiled), g.height), dtype=bool)
        dead_at = np.empty(g.height, dtype=np.int64)
        for j, (i, sample) in enumerate(g.select("_i", "sample").iter_rows()):
            a, b = int(stored.offsets[i]), int(stored.offsets[i + 1])
            times = np.asarray(stored.times[a:b], dtype=np.int64) + index_s
            if death_s[i] == 0:
                times[-1] += 1  # the window excludes the index time itself
            d = decode(
                np.asarray(stored.tokens[a:b]),
                t0,
                pid,
                tok,
                roles,
                decode_rng(stored.seed, pid, index_s, int(sample)),
                open_enc,
                times=times,
            )
            for m, o in enumerate(compiled):
                labels[m, j] = o.label(t0, d.events)
            dead_at[j] = death_s[i]
        for m, o in enumerate(outcomes):
            dead = (dead_at >= 0) & (dead_at <= o.horizon_days * DAY_S)
            y = labels[m]
            rows.append(
                {
                    "key": key,
                    "outcome": o.name,
                    "k": g.height,
                    "n_dead": int(dead.sum()),
                    "r_alive": int(y[~dead].sum()),
                    "r_all": int(y.sum()),
                }
            )
        bar.update(1)
    bar.close()
    schema = {
        "key": pl.UInt32,
        "outcome": pl.String,
        "k": pl.Int64,
        "n_dead": pl.Int64,
        "r_alive": pl.Int64,
        "r_all": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema)


def probabilities(scores: pl.DataFrame, outcomes: list[OutcomeSpec]) -> pl.DataFrame:
    """Add ``n, p_sim, p_sim_sens`` (see the module docstring); ``n`` is p_sim's denominator."""
    include = [o.name for o in outcomes if o.death == "include"]
    alive = pl.col("k") - pl.col("n_dead")
    primary = (~pl.col("outcome").is_in(include)) & (alive > 0)
    n = pl.when(primary).then(alive).otherwise(pl.col("k"))
    r = pl.when(primary).then(pl.col("r_alive")).otherwise(pl.col("r_all"))
    return scores.with_columns(
        n.alias("n"),
        (r / n).alias("p_sim"),
        (pl.col("r_all") / pl.col("k")).alias("p_sim_sens"),
    )


def score_run(
    run: Path,
    outcomes: list[OutcomeSpec],
    store: TokenStore,
    tok: Tokenizer,
    roles: Mapping[str, Role],
    task_rows: pl.DataFrame | None = None,
    progress: bool = True,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score a run's futures. With ``task_rows`` (patient_id, index_time), only those index
    times are scored, and every one must be in the run."""
    stored = StoredFutures.open(run)
    keys = None
    if task_rows is not None:
        m = task_rows.select("patient_id", "index_time").join(
            stored.index, on=["patient_id", "index_time"], how="left"
        )
        missing = m["key"].null_count()
        if missing:
            raise ValueError(f"{missing} task index times are not in run {run.name}")
        keys = set(m["key"].to_list())
    t0 = time.perf_counter()
    raw = score(stored, outcomes, store, tok, roles, keys, progress)
    secs = time.perf_counter() - t0
    out = probabilities(raw, outcomes).join(
        stored.index.select("key", "patient_id", "index_time"), on="key", how="left"
    )
    n_idx = out["key"].n_unique()
    first = out.filter(pl.col("outcome") == outcomes[0].name)
    stats = {
        "index_times": n_idx,
        "futures": int(first["k"].sum()),
        "seconds": secs,
        "seconds_per_index_time": secs / n_idx if n_idx else None,
    }
    return out, stats


def predictions(
    scores: pl.DataFrame, rows: pl.DataFrame, task: TaskSpec, set_name: str
) -> pl.DataFrame:
    """Rows in the baselines' layout (``patient_id, index_time, split, set, outcome, label,
    p_sim, p_sim_sens, n, k, n_dead``). ``death = "exclude"`` outcomes give a primary set
    (real deaths in the window removed) and ``<set>_sensitivity``; ``include`` outcomes give
    one set."""
    out = []
    for o in task.outcomes:
        base = rows.select(
            *SCORE_KEYS, "split", pl.col(o.name).alias("label"), primary(o).alias("_primary")
        ).join(
            scores.filter(pl.col("outcome") == o.name).select(*SCORE_KEYS, "outcome", *SIM_COLS),
            on=["patient_id", "index_time"],
            how="inner",
            validate="1:1",
        )
        if base.height != rows.height:
            raise ValueError(f"{o.name}: {rows.height - base.height} task rows have no scores")
        out.append(base.filter("_primary").with_columns(pl.lit(set_name).alias("set")))
        if o.death == "exclude":
            out.append(base.with_columns(pl.lit(f"{set_name}_sensitivity").alias("set")))
    return pl.concat(out).select(*SCORE_KEYS, "split", "set", "outcome", "label", *SIM_COLS)


def score_task(
    task: TaskSpec, sim_runs: list[Path], roles: Mapping[str, Role], run: RunContext
) -> list[dict[str, Any]]:
    """Score each simulation run against the task's rows in its population and split; writes
    ``scores.parquet``, ``predictions.parquet`` and ``summary.json`` to ``run``."""
    scores, preds, stats = [], [], []
    for sim in sim_runs:
        conf = run_config(sim)
        pop, split, tokenizer = conf["population"], conf["split"], conf["model"]["tokenizer"]
        tok = Tokenizer.load(tokenizer_path(tokenizer))
        store = TokenStore.open(store_dir(tokenizer, pop))
        rows = load_task_rows(pop, task.name)
        if split != "all":
            rows = rows.filter(pl.col("split") == split)
        sc, st = score_run(sim, list(task.outcomes), store, tok, roles, rows)
        # other populations' sets are named after the population (``tasks.sets``)
        set_name = split if pop == task.populations.train else pop
        scores.append(sc.with_columns(pl.lit(sim.name).alias("sim_run")))
        preds.append(predictions(sc, rows, task, set_name))
        stats.append({"sim_run": sim.name, "set": set_name, **st})
        run.log(event="score", sim_run=sim.name, **st)
    pl.concat(scores).write_parquet(run.path("scores.parquet"))
    pl.concat(preds).write_parquet(run.path("predictions.parquet"))
    run.path("summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
