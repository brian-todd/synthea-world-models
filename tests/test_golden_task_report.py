"""The task report reproduces reference results.

``tests/golden/return_6mo.json`` holds recalibration maps and discrimination numbers that an
earlier, independent implementation computed for the ``return_6mo`` task, and the runs they came
from. ``report.task`` must reproduce every number from the same baselines and probe
predictions and a ``swm wm score`` run over the same simulations. Needs those runs in
``runs/``.
"""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from synthea_world_models.config import RUNS_DIR, load_eval_config
from synthea_world_models.report import task as T
from synthea_world_models.tasks.build import task_path
from synthea_world_models.tasks.spec import load_task

pytestmark = pytest.mark.integration
GOLDEN = Path(__file__).parent / "golden" / "return_6mo.json"
REL = 1e-9
SIZE_KEYS = ("index_times", "patients", "rate")


def _close(actual: Any, expected: Any, path: str = "") -> list[str]:
    """Paths where two JSON-like values differ (floats within ``REL``)."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            return [f"{path}: keys differ"]
        return [d for k in expected for d in _close(actual[k], expected[k], f"{path}.{k}")]
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [f"{path}: lengths differ"]
        return [
            d
            for i, (a, e) in enumerate(zip(actual, expected, strict=True))
            for d in _close(a, e, f"{path}[{i}]")
        ]
    if isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
            actual, expected, rel_tol=REL, abs_tol=REL
        ):
            return [f"{path}: {actual!r} != {expected!r}"]
        return []
    return [] if actual == expected else [f"{path}: {actual!r} != {expected!r}"]


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    return json.loads(GOLDEN.read_text())


@pytest.fixture(scope="module")
def runs(golden: dict[str, Any]) -> dict[str, Path]:
    pins = {
        "baselines": golden["runs"]["baselines"],
        "probe": golden["runs"]["probe"],
        "score": golden["task_runs"]["score"],
    }
    if not task_path("main", "return_6mo").exists():
        pytest.skip("the return_6mo task isn't built")
    try:
        return T.resolve_runs("return_6mo", pins, latest=False, runs_dir=RUNS_DIR)
    except FileNotFoundError as e:
        pytest.skip(str(e))


def test_score_run_uses_pinned_simulations(runs: dict[str, Path], golden: dict[str, Any]) -> None:
    sims = json.loads((runs["score"] / "config.json").read_text())["config"]["sim_runs"]
    want = {golden["runs"][k] for k in ("sim_val", "sim_test", "sim_ood")}
    assert {Path(s).name for s in sims} == want
    assert T.training_run(runs) == golden["runs"]["train"]


def test_recalibration(runs: dict[str, Path], golden: dict[str, Any]) -> None:
    maps = T.recalibration(T.sim_frame(load_task("return_6mo"), runs["score"]))
    actual = [
        {"outcome": o, "sensitivity": s, "a": f.a, "b": f.b} for (o, s), f in sorted(maps.items())
    ]
    assert _close(actual, golden["recalibration"]) == []


def test_discrimination(runs: dict[str, Path], golden: dict[str, Any]) -> None:
    task = load_task("return_6mo")
    preds = T.joined_predictions(task, runs, T.recalibration(T.sim_frame(task, runs["score"])))
    res = T.discrimination(task, preds, load_eval_config())
    actual = {
        o: {
            "evals": v["evals"],
            "sizes": {s: {k: z[k] for k in SIZE_KEYS} for s, z in v["sizes"].items()},
            "mean_p": v["mean_p"],
        }
        for o, v in res.items()
    }
    assert _close(json.loads(json.dumps(actual)), golden["discrimination"]) == []
