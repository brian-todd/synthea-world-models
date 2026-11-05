"""Task report helpers: simulation denominators and set order."""

import json
from datetime import UTC, datetime
from pathlib import Path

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
        ("test", "a", 32, 32),  # all died: p_sim falls back to r_all / k, so n is k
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
    f = T.sim_frame(tmp_path)
    assert f["n_sim"].to_list() == [32.0, 32.0, 32.0]
    assert f["p_simulation"].to_list() == [0.25, 0.75, 0.5]


def test_eval_sets_order() -> None:
    preds = pl.DataFrame(
        {"outcome": ["a"] * 4, "set": ["ood", "test_sensitivity", "test", "ood_sensitivity"]}
    )
    assert T.eval_sets(preds, "a") == ["test", "ood", "test_sensitivity", "ood_sensitivity"]


def _run(root: Path, dirname: str, name: str) -> None:
    (root / dirname).mkdir()
    (root / dirname / "status.json").write_text(json.dumps({"name": name, "state": "finished"}))


def test_latest_overrides_pins_but_not_options(tmp_path: Path) -> None:
    for role in ("baselines", "probe", "score"):
        name = T.run_names("t")[role]
        _run(tmp_path, f"1-{name}", name)
        _run(tmp_path, f"2-{name}", name)
    names = T.run_names("t")
    pins = {r: f"1-{n}" for r, n in names.items()}
    got = T.resolve_runs("t", pins, {}, latest=False, runs_dir=tmp_path)
    assert {r: p.name for r, p in got.items()} == pins
    given = {"probe": f"1-{names['probe']}"}
    got = T.resolve_runs("t", pins, given, latest=True, runs_dir=tmp_path)
    assert got["probe"].name == given["probe"]
    assert got["score"].name == f"2-{names['score']}"
