"""On the ``return_6mo`` task, the task probe reproduces reference probe predictions (from an
earlier, independent implementation; ``tests/golden/return_6mo.json``) exactly.

Needs the built ``return_6mo`` task, the pinned runs in ``tests/golden/return_6mo.json`` and cached
embeddings (``swm task probe return_6mo --run <training run>`` writes them once).
"""

import json
from pathlib import Path
from typing import Any, cast

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from synthea_world_models.config import RUNS_DIR, WorldModelConfig, resolve
from synthea_world_models.runs import RunContext
from synthea_world_models.tasks.build import task_path
from synthea_world_models.tasks.spec import load_task
from synthea_world_models.wm.probe import embeddings_path, run_task_probe

pytestmark = pytest.mark.integration

GOLDEN = Path(__file__).parent / "golden" / "return_6mo.json"
KEYS = ["set", "outcome", "patient_id", "index_time"]


class _Run:
    def __init__(self, d: Path) -> None:
        self.dir = d

    @classmethod
    def at(cls, d: Path) -> RunContext:
        return cast(RunContext, cls(d))

    def log(self, **_: Any) -> None:
        pass

    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)


def _pinned(name: str) -> Path:
    run = resolve(RUNS_DIR) / json.loads(GOLDEN.read_text())["runs"][name]
    if not (run / "predictions.parquet").exists() or not task_path("main", "return_6mo").exists():
        pytest.skip(f"pinned {name} run or the return_6mo task is missing")
    return run


def _same(old: Path, new: Path, cols: list[str]) -> None:
    a = pl.read_parquet(old).select(*KEYS, "label", *cols).sort(KEYS)
    b = pl.read_parquet(new)
    b = b.filter(pl.col("set").is_in(a["set"].unique().implode())).select(a.columns).sort(KEYS)
    assert_frame_equal(a, b, check_exact=True)


def test_task_probe_reproduces_probe(tmp_path) -> None:
    old = _pinned("probe")
    train = json.loads(GOLDEN.read_text())["runs"]["train"]
    task = load_task("return_6mo")
    if not embeddings_path("main", train, task.index.key("main")).exists():
        pytest.skip("no cached embeddings; run `swm task probe return_6mo` once")
    cfg = WorldModelConfig.model_validate(
        json.loads((old / "config.json").read_text())["config"]["model"]
    )

    def no_embedder(*_: Any) -> Any:
        raise AssertionError("embeddings should come from the cache")

    run_task_probe(task, cfg, train, no_embedder, _Run.at(tmp_path))
    _same(old / "predictions.parquet", tmp_path / "predictions.parquet", ["p_probe"])
