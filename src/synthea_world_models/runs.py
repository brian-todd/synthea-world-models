"""Run directories: every command that produces results runs inside a ``RunContext``.

A run directory ``runs/<UTC timestamp>-<name>/`` holds:

- ``config.json``: the resolved config
- ``git.json``: commit, branch, dirty flag and untracked files (plus ``diff.patch`` if dirty)
- ``env.json``: Python, package, CUDA and GPU versions, and the ``uv.lock`` hash
- ``metrics.jsonl``: metrics appended as the run goes
- ``status.json``: start and end times, and whether the run finished or failed
"""

import hashlib
import json
import platform
import random
import re
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
from pydantic import BaseModel

from synthea_world_models.config import REPO_ROOT, RUNS_DIR

TRACKED_PACKAGES = (
    "torch",
    "numpy",
    "duckdb",
    "polars",
    "pyarrow",
    "scikit-learn",
    "lightgbm",
    "pydantic",
)


def utc_now() -> datetime:
    return datetime.now(UTC)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and all CUDA devices)."""
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)  # noqa: NPY002 - seed the legacy global RNG other libraries use
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _git(*args: str, cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=30
        )
    except subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired:
        return None
    return out.stdout


def git_info(repo: Path = REPO_ROOT) -> tuple[dict[str, Any], str | None]:
    """Return git metadata and, if the tree has changes to tracked files, a diff against HEAD."""
    commit = _git("rev-parse", "HEAD", cwd=repo)
    branch = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=repo)
    status = _git("status", "--porcelain", cwd=repo) or ""
    lines = status.splitlines()
    untracked = [ln[3:] for ln in lines if ln.startswith("??")]
    dirty = len(untracked) < len(lines)
    diff = _git("diff", "HEAD", "--binary", cwd=repo) if commit and dirty else None
    info = {
        "commit": commit.strip() if commit else None,
        "branch": branch.strip() if branch else None,
        "dirty": dirty,
        "untracked": untracked,
    }
    return info, diff or None


def env_info(repo: Path = REPO_ROOT) -> dict[str, Any]:
    import torch

    packages = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    lock = repo / "uv.lock"
    cuda = torch.cuda.is_available()
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "torch_cuda": torch.version.cuda,
        "cuda_available": cuda,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
    }


def _to_jsonable(config: BaseModel | Mapping[str, Any]) -> Any:
    if isinstance(config, BaseModel):
        return config.model_dump(mode="json")
    return json.loads(json.dumps(config, default=str))


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=False, default=str) + "\n")


class RunContext:
    """Create a run directory, seed everything, and record config, git state and environment.

    Use as a context manager::

        with RunContext("baselines", config, seed=0) as run:
            run.log(auroc=0.71, split="val")
    """

    def __init__(
        self,
        name: str,
        config: BaseModel | Mapping[str, Any],
        seed: int,
        runs_dir: Path = RUNS_DIR,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"run name must be a simple slug, got {name!r}")
        self.name = name
        self.config = config
        self.seed = seed
        self.runs_dir = runs_dir
        self.started: datetime | None = None
        self._dir: Path | None = None

    @property
    def dir(self) -> Path:
        if self._dir is None:
            raise RuntimeError("RunContext has not been entered")
        return self._dir

    def __enter__(self) -> Self:
        self.started = utc_now()
        stamp = self.started.strftime("%Y%m%dT%H%M%SZ")
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        base = self.runs_dir / f"{stamp}-{self.name}"
        path, n = base, 1
        while True:
            try:
                path.mkdir()
                break
            except FileExistsError:
                n += 1
                path = base.with_name(f"{base.name}-{n}")
        self._dir = path

        seed_everything(self.seed)
        _write_json(path / "config.json", {"seed": self.seed, "config": _to_jsonable(self.config)})
        info, diff = git_info()
        _write_json(path / "git.json", info)
        if diff:
            (path / "diff.patch").write_text(diff)
        _write_json(path / "env.json", env_info())
        self._write_status("running")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._write_status("finished" if exc_type is None else "failed", error=exc)

    def _write_status(self, state: str, error: BaseException | None = None) -> None:
        status: dict[str, Any] = {
            "name": self.name,
            "state": state,
            "started": self.started.isoformat() if self.started else None,
        }
        if state != "running":
            status["ended"] = utc_now().isoformat()
        if error is not None:
            status["error"] = repr(error)
        _write_json(self.dir / "status.json", status)

    def log(self, **metrics: Any) -> None:
        """Append one JSON line of metrics, stamped with the current UTC time."""
        record = {"time": utc_now().isoformat(), **metrics}
        with (self.dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def path(self, *parts: str) -> Path:
        """Return a path inside the run directory, creating parent directories."""
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


# ---------------------------------------------------------------------- finding runs


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def run_config(run_dir: Path) -> dict[str, Any]:
    """The config a run was started with (``config.json``'s ``config``)."""
    return read_json(run_dir / "config.json")["config"]


def run_status(run_dir: Path) -> dict[str, Any]:
    """``status.json``, or ``{}`` if the run has none."""
    path = run_dir / "status.json"
    return read_json(path) if path.exists() else {}


def is_finished(run_dir: Path) -> bool:
    return run_status(run_dir).get("state") == "finished"


def latest_run(name: str, runs_dir: Path = RUNS_DIR) -> Path:
    """The newest run directory with this name that finished."""
    for d in sorted(runs_dir.iterdir(), reverse=True):
        s = run_status(d)
        if s.get("name") == name and s.get("state") == "finished":
            return d
    raise FileNotFoundError(f"no finished run named {name!r} in {runs_dir}")


def finished_run(dirname: str, runs_dir: Path = RUNS_DIR) -> Path:
    """A pinned run directory, which must exist and have finished."""
    d = runs_dir / dirname
    if not is_finished(d):
        raise FileNotFoundError(f"run {dirname!r} in {runs_dir} is missing or unfinished")
    return d
