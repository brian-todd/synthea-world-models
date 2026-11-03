"""Simulation runs identified by their settings, so a matching run is reused.

A run's settings are everything that determines its futures: the training run, the index
set (by content hash, ``IndexSpec.key``), population, split, horizon, K, temperature, token
cap, seed, re-prefill slack and subset size. Batch layout (``rows``) is left out: futures
don't depend on it.
"""

from pathlib import Path
from typing import Any

from synthea_world_models.config import RUNS_DIR, SimulateConfig
from synthea_world_models.runs import is_finished, run_config

SIM_FIELDS = ("n_samples", "temperature", "max_new_tokens", "seed", "reprefill_slack")


def settings(
    source_run: str | Path,
    index_key: str,
    population: str,
    split: str,
    horizon_days: int,
    sim: SimulateConfig,
    limit: int | None,
) -> dict[str, Any]:
    """The settings recorded in a simulation run's config and matched on reuse."""
    s = sim.model_dump()
    return {
        "source_run": Path(source_run).name,
        "index_key": index_key,
        "population": population,
        "split": split,
        "horizon_days": horizon_days,
        **{f: s[f] for f in SIM_FIELDS},
        "limit": limit,
        "stop_at_death": True,  # always; kept so runs that recorded it still match
    }


def find_simulation(wanted: dict[str, Any], runs_dir: Path = RUNS_DIR) -> Path | None:
    """The newest finished simulation run with exactly these settings."""
    if not runs_dir.exists():
        return None
    for d in sorted(runs_dir.iterdir(), reverse=True):
        if d.is_dir() and is_finished(d) and run_config(d).get("settings") == wanted:
            return d
    return None
