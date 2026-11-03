"""Task report helpers: simulation denominators and set order."""

from datetime import UTC, datetime

import polars as pl

from synthea_world_models.report import task as T
from synthea_world_models.tasks.spec import EventMatcher, IndexSpec, OutcomeSpec, TaskSpec

NOW = datetime(2020, 1, 1, tzinfo=UTC)


def _task() -> TaskSpec:
    a = OutcomeSpec(name="a", horizon_days=30, event=EventMatcher(table="encounters"))
    d = OutcomeSpec(name="d", horizon_days=30, event=EventMatcher(table="death"), death="include")
    return TaskSpec(name="t", index=IndexSpec(follow_up_days=30, seed=0), outcomes=(a, d))


def test_sim_frame_denominators(tmp_path) -> None:
    rows = [  # set, outcome, k, n_dead
        ("test", "a", 32, 32),  # all died: smoothing uses 0 surviving futures
        ("test_sensitivity", "a", 32, 32),
        ("test", "d", 32, 5),  # include: every future counts
    ]
    pl.DataFrame(
        {
            "patient_id": ["p"] * 3,
            "index_time": [NOW] * 3,
            "split": ["test"] * 3,
            "set": [r[0] for r in rows],
            "outcome": [r[1] for r in rows],
            "label": [False] * 3,
            "p_sim": [0.25, 0.25, 0.5],
            "p_sim_sens": [0.75, 0.75, 0.5],
            "n": [32, 32, 32],
            "k": [r[2] for r in rows],
            "n_dead": [r[3] for r in rows],
        }
    ).write_parquet(tmp_path / "predictions.parquet")
    f = T.sim_frame(_task(), tmp_path)
    assert f["n_sim"].to_list() == [0.0, 32.0, 32.0]
    assert f["p_simulation"].to_list() == [0.25, 0.75, 0.5]


def test_eval_sets_order() -> None:
    preds = pl.DataFrame(
        {"outcome": ["a"] * 4, "set": ["ood", "test_sensitivity", "test", "ood_sensitivity"]}
    )
    assert T.eval_sets(preds, "a") == ["test", "ood", "test_sensitivity", "ood_sensitivity"]
