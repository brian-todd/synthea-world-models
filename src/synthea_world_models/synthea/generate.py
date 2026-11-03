"""Run Synthea for one population and write a manifest next to its output.

Output layout for population ``<pop>``::

    data/raw/<pop>/csv/<table>.csv   Synthea's CSV export
    data/raw/<pop>/synthea.log       Synthea's stdout and stderr
    data/raw/<pop>/manifest.json     argv, jar, java, seeds, git, timings, per-file hashes
"""

import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import duckdb

from synthea_world_models.config import PopulationConfig, SyntheaConfig, resolve
from synthea_world_models.runs import git_info
from synthea_world_models.synthea.fetch import sha256_file, verify_jar


def population_dir(cfg: SyntheaConfig, population: str) -> Path:
    return resolve(cfg.raw_dir) / population


def build_command(cfg: SyntheaConfig, pop: PopulationConfig, out_dir: Path) -> list[str]:
    """Synthea's standard command, plus flags that trim export without changing the simulation."""
    files = ",".join(f"{t}.csv" for t in cfg.tables)
    return [
        str(cfg.java),
        *cfg.jvm_args,
        "-jar",
        str(resolve(cfg.jar.path)),
        "-p",
        str(pop.size),
        "-s",
        str(pop.seed),
        "-cs",
        str(pop.clinician_seed),
        "-r",
        cfg.reference_date,
        "-e",
        cfg.end_date,
        "--exporter.csv.export=true",
        "--exporter.years_of_history=0",
        "--exporter.fhir.export=false",
        "--exporter.hospital.fhir.export=false",
        "--exporter.practitioner.fhir.export=false",
        f"--exporter.csv.included_files={files}",
        f"--exporter.baseDirectory={out_dir}/",
        pop.state,
    ]


def java_version(java: Path) -> str:
    out = subprocess.run([str(java), "-version"], capture_output=True, text=True, check=True)
    return out.stderr.strip()


def table_digest(csv: Path) -> dict[str, Any]:
    """Row count and an order-independent content hash of a CSV.

    Synthea is multithreaded, so row order can vary between runs with the same seeds; the
    hash is a sum of per-row hashes over all columns read as text, so it depends only on
    the multiset of rows.
    """
    con = duckdb.connect()
    rel = con.read_csv(str(csv), all_varchar=True, header=True)
    cols = ", ".join(f'"{c}"' for c in rel.columns)
    q = f"SELECT count(*), sum(hash({cols})::HUGEINT) % 18446744073709551616 FROM rel"
    row = con.execute(q).fetchone()
    assert row is not None
    n, h = row
    return {"rows": int(n), "columns": list(rel.columns), "content_hash": f"{int(h or 0):016x}"}


def describe_outputs(out_dir: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name in {"manifest.json", "synthea.log"}:
            continue
        rel = str(path.relative_to(out_dir))
        entry: dict[str, Any] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        if path.suffix == ".csv":
            entry |= table_digest(path)
        files[rel] = entry
    return files


def generate(
    cfg: SyntheaConfig, population: str, out_dir: Path | None = None, force: bool = False
) -> Path:
    """Generate ``population`` into ``out_dir`` (default ``data/raw/<population>``).

    Refuses to write into a non-empty directory unless ``force`` is set, in which case the
    directory is removed first.
    """
    pop = cfg.populations[population]
    out_dir = (out_dir or population_dir(cfg, population)).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        if not force:
            raise FileExistsError(f"{out_dir} is not empty; pass force=True to regenerate")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jar = resolve(cfg.jar.path)
    verify_jar(jar, cfg.jar)
    argv = build_command(cfg, pop, out_dir)
    git, _ = git_info()
    started = datetime.now(UTC)
    log_path = out_dir / "synthea.log"
    # Run from the output directory so anything Synthea writes relative to cwd stays there.
    with log_path.open("w") as log:
        proc = subprocess.run(argv, cwd=out_dir, stdout=log, stderr=subprocess.STDOUT)
    ended = datetime.now(UTC)
    if proc.returncode != 0:
        tail = "".join(log_path.read_text().splitlines(keepends=True)[-30:])
        raise RuntimeError(f"Synthea exited with {proc.returncode}:\n{tail}")

    manifest = {
        "population": population,
        "config": pop.model_dump(mode="json"),
        "argv": argv,
        "jar": {"version": cfg.jar.version, "sha256": cfg.jar.sha256, "path": str(jar)},
        "java_version": java_version(cfg.java),
        "reference_date": cfg.reference_date,
        "end_date": cfg.end_date,
        "git": git,
        "python": sys.version,
        "duckdb": metadata.version("duckdb"),
        "started": started.isoformat(),
        "ended": ended.isoformat(),
        "seconds": round((ended - started).total_seconds(), 1),
        "files": describe_outputs(out_dir),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out_dir


def compare_manifests(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Differences in CSV content between two manifests (empty if the content matches)."""
    diffs = []
    fa = {k: v for k, v in a["files"].items() if k.endswith(".csv")}
    fb = {k: v for k, v in b["files"].items() if k.endswith(".csv")}
    for name in sorted(fa.keys() | fb.keys()):
        if name not in fa or name not in fb:
            diffs.append(f"{name}: present in only one run")
            continue
        for key in ("rows", "columns", "content_hash"):
            if fa[name][key] != fb[name][key]:
                diffs.append(f"{name}: {key} differs ({fa[name][key]} vs {fb[name][key]})")
    return diffs
