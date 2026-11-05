"""The index builder reproduces reference index files row for row.

Needs ``data/processed/<pop>/index_<days>d.parquet``: index times and labels from an earlier,
independent implementation of the ``return_6mo`` task's rules. Those files label each follow-up
length at that horizon, so the 730-day check sets the horizons to match.
"""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from synthea_world_models.config import load_data_config
from synthea_world_models.datasets import load_patients, processed_dir
from synthea_world_models.tasks.index import build_index_set, label, scan_events
from synthea_world_models.tasks.spec import TaskSpec, load_task

pytestmark = pytest.mark.integration


def _task(days: int) -> TaskSpec:
    task = load_task("return_6mo")
    if days == task.index.follow_up_days:
        return task
    return task.model_copy(
        update={
            "index": task.index.model_copy(update={"follow_up_days": days}),
            "outcomes": tuple(o.model_copy(update={"horizon_days": days}) for o in task.outcomes),
        }
    )


@pytest.mark.parametrize(
    ("population", "days"), [("dev", 182), ("dev", 730), ("main", 182), ("ood", 182)]
)
def test_index_equals_reference(population: str, days: int) -> None:
    path = processed_dir(population) / f"index_{days}d.parquet"
    if not path.exists():
        pytest.skip(f"no {population} index file")
    task, cfg = _task(days), load_data_config()
    events = scan_events(population, task.index.trigger, *(o.event for o in task.outcomes))
    idx = build_index_set(
        events, load_patients(population), task.index, cfg.end_date, cfg.age_groups
    )
    idx = label(idx, events, task).rename({f"death_{days}d": "death_in_window"})
    old = pl.read_parquet(path).drop("n_index", "weight")
    assert set(idx.columns) == set(old.columns)
    assert_frame_equal(idx.select(old.columns), old)
