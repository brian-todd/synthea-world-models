"""Analysis sets for one outcome of a task.

The train population gives ``train``, ``val`` and ``test`` (by split); every other evaluation
population gives one set named after it (all its rows). For a
``death = "exclude"`` outcome the primary sets drop index times with a real death in the
outcome's window, and each evaluation set also has ``<set>_sensitivity`` with every row.
"""

import numpy as np
import polars as pl

from synthea_world_models.tasks.spec import OutcomeSpec, TaskSpec, death_column

KEY_COLS = ("patient_id", "index_time", "split", "set", "outcome", "label")


def primary(outcome: OutcomeSpec) -> pl.Expr:
    """Rows in the outcome's primary set: for ``death = "exclude"``, those without a real
    death in the outcome's window; otherwise all."""
    if outcome.death == "exclude":
        return ~pl.col(death_column(outcome.horizon_days))
    return pl.lit(True)


def analysis_sets(
    task: TaskSpec, outcome: OutcomeSpec, frames: dict[str, pl.DataFrame]
) -> dict[str, tuple[str, np.ndarray]]:
    """``set name -> (population, row mask)`` over ``frames`` (task rows per population)."""
    train_pop = task.populations.train

    def keep(pop: str) -> np.ndarray:
        return frames[pop].with_columns(primary(outcome).alias("_keep"))["_keep"].to_numpy()

    split = frames[train_pop]["split"].to_numpy()
    out: dict[str, tuple[str, np.ndarray]] = {
        s: (train_pop, (split == s) & keep(train_pop)) for s in ("train", "val", "test")
    }
    for pop in task.populations.eval:
        if pop != train_pop:
            out[pop] = (pop, keep(pop))
    if outcome.death == "exclude":
        out["test_sensitivity"] = (train_pop, split == "test")
        for pop in task.populations.eval:
            if pop != train_pop:
                out[f"{pop}_sensitivity"] = (pop, np.ones(frames[pop].height, dtype=bool))
    return out


def prediction_frame(
    df: pl.DataFrame, mask: np.ndarray, outcome: str, set_name: str, preds: dict[str, np.ndarray]
) -> pl.DataFrame:
    """Rows in the shared predictions layout: ``patient_id, index_time, split, set, outcome,
    label, p_<model>...``."""
    return (
        df.filter(pl.Series(mask))
        .select("patient_id", "index_time", "split", pl.col(outcome).alias("label"))
        .with_columns(
            pl.lit(set_name).alias("set"),
            pl.lit(outcome).alias("outcome"),
            *[pl.Series(f"p_{m}", p) for m, p in preds.items()],
        )
        .select(*KEY_COLS, *[f"p_{m}" for m in preds])
    )
