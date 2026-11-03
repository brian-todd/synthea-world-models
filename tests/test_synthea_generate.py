import json
from pathlib import Path

import pytest

from synthea_world_models.config import load_synthea_config
from synthea_world_models.synthea.generate import (
    build_command,
    compare_manifests,
    describe_outputs,
)
from synthea_world_models.synthea.ingest import SchemaError, connect, ingest_table


def test_command_matches_brief_and_plan(tmp_path: Path) -> None:
    cfg = load_synthea_config()
    argv = build_command(cfg, cfg.populations["dev"], tmp_path)
    assert argv[0] == str(cfg.java)
    assert "-Duser.timezone=UTC" in argv[: argv.index("-jar")]
    joined = " ".join(argv)
    for part in (
        "-p 1000",
        "-s 42",
        "-cs 4242",
        "-r 20260101",
        "-e 20260101",
        "--exporter.csv.export=true",
        "--exporter.years_of_history=0",
        "--exporter.fhir.export=false",
    ):
        assert part in joined
    assert argv[-1] == "Massachusetts"
    assert f"--exporter.baseDirectory={tmp_path}/" in argv


def _csv(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_content_hash_ignores_row_order(tmp_path: Path) -> None:
    _csv(tmp_path / "a" / "csv" / "t.csv", "X,Y\n1,a\n2,b\n")
    _csv(tmp_path / "b" / "csv" / "t.csv", "X,Y\n2,b\n1,a\n")
    _csv(tmp_path / "c" / "csv" / "t.csv", "X,Y\n2,b\n1,c\n")
    ma, mb, mc = ({"files": describe_outputs(tmp_path / d)} for d in "abc")
    assert compare_manifests(ma, mb) == []
    diffs = compare_manifests(ma, mc)
    assert len(diffs) == 1
    assert "content_hash" in diffs[0]
    json.dumps(ma)  # manifest entries are JSON-serializable


def test_ingest_rejects_header_drift(tmp_path: Path) -> None:
    csv = _csv(
        tmp_path / "immunizations.csv",
        "DATE,PATIENT,ENCOUNTER,CODE,DESCRIPTION,COST\n"
        "2020-01-01T00:00:00Z,p,e,140,Influenza,1.0\n",
    )
    with pytest.raises(SchemaError, match="header"):
        ingest_table(connect(), "immunizations", csv, tmp_path / "out.parquet")


def test_ingest_types_and_required_columns(tmp_path: Path) -> None:
    header = "DATE,PATIENT,ENCOUNTER,CODE,DESCRIPTION,BASE_COST\n"
    ok = _csv(tmp_path / "ok.csv", header + '2020-01-01T05:06:07Z,p,e,140,"Flu, seasonal",1.5\n')
    info = ingest_table(connect(), "immunizations", ok, tmp_path / "ok.parquet")
    assert info["rows"] == 1
    con = connect()
    row = con.execute(f"SELECT date, description FROM '{tmp_path / 'ok.parquet'}'").fetchone()
    assert row is not None
    assert row[0].isoformat() == "2020-01-01T05:06:07+00:00"
    assert row[1] == "Flu, seasonal"

    bad = _csv(tmp_path / "bad.csv", header + "2020-01-01T05:06:07Z,,e,140,Flu,1.5\n")
    with pytest.raises(SchemaError, match="required"):
        ingest_table(connect(), "immunizations", bad, tmp_path / "bad.parquet")
