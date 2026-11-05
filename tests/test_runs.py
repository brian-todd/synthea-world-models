import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest

from synthea_world_models.runs import RunContext, finished_run, git_info, latest_run


def test_run_directory_contents(tmp_path: Path) -> None:
    with RunContext("unit-test", {"a": 1}, seed=7, runs_dir=tmp_path) as run:
        run.log(step=1, loss=0.5)
        run.log(step=2, loss=0.25)
        r1, n1 = random.random(), np.random.rand()  # noqa: NPY002
    files = {p.name for p in run.dir.iterdir()}
    assert {"config.json", "git.json", "env.json", "metrics.jsonl", "status.json"} <= files
    assert json.loads((run.dir / "config.json").read_text()) == {"seed": 7, "config": {"a": 1}}
    assert json.loads((run.dir / "status.json").read_text())["state"] == "finished"
    lines = (run.dir / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(ln)["step"] for ln in lines] == [1, 2]
    assert "commit" in json.loads((run.dir / "git.json").read_text())

    with RunContext("unit-test", {"a": 1}, seed=7, runs_dir=tmp_path) as run2:
        assert (random.random(), np.random.rand()) == (r1, n1)  # noqa: NPY002
    assert run2.dir != run.dir


def test_failed_run_recorded(tmp_path: Path) -> None:
    with pytest.raises(ZeroDivisionError), RunContext("boom", {}, seed=0, runs_dir=tmp_path) as run:
        _ = 1 / 0
    status = json.loads((run.dir / "status.json").read_text())
    assert status["state"] == "failed"
    assert "ZeroDivisionError" in status["error"]


def test_bad_name_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="slug"):
        RunContext("../escape", {}, seed=0, runs_dir=tmp_path)


def _status(root: Path, dirname: str, name: str, state: str) -> Path:
    d = root / dirname
    d.mkdir()
    (d / "status.json").write_text(json.dumps({"name": name, "state": state}))
    return d


def test_latest_and_pinned_runs_must_have_finished(tmp_path: Path) -> None:
    _status(tmp_path, "20260101T000000Z-baselines", "baselines", "finished")
    newest_ok = _status(tmp_path, "20260102T000000Z-baselines", "baselines", "finished")
    failed = _status(tmp_path, "20260103T000000Z-baselines", "baselines", "failed")
    _status(tmp_path, "20260104T000000Z-baselines-other", "baselines-other", "finished")
    assert latest_run("baselines", tmp_path) == newest_ok
    with pytest.raises(FileNotFoundError):
        latest_run("missing", tmp_path)
    assert finished_run(newest_ok.name, tmp_path) == newest_ok
    for name in (failed.name, "nonexistent"):
        with pytest.raises(FileNotFoundError):
            finished_run(name, tmp_path)


def test_untracked_files_are_not_dirty(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "notes.md").write_text("x")
    info, _ = git_info(tmp_path)
    assert info["dirty"] is False
    assert info["untracked"] == ["notes.md"]
    subprocess.run(["git", "add", "notes.md"], cwd=tmp_path, check=True)
    assert git_info(tmp_path)[0]["dirty"] is True
