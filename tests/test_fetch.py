import hashlib
from pathlib import Path

import pytest

from synthea_world_models.config import JarConfig
from synthea_world_models.synthea.fetch import ChecksumError, fetch_jar


def _jar(src: Path, dest: Path, payload: bytes, sha: str | None = None) -> JarConfig:
    return JarConfig(
        version="test",
        url=src.as_uri(),
        sha256=sha or hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        path=dest,
    )


def test_fetch_verifies_and_reuses(tmp_path: Path) -> None:
    payload = b"not really a jar" * 100
    src = tmp_path / "src.jar"
    src.write_bytes(payload)
    dest = tmp_path / "out" / "synthea.jar"
    jar = _jar(src, dest, payload)
    assert fetch_jar(jar, progress=False) == dest
    assert dest.read_bytes() == payload
    src.unlink()  # second call must not download
    assert fetch_jar(jar, progress=False) == dest


def test_fetch_rejects_bad_hash(tmp_path: Path) -> None:
    payload = b"tampered"
    src = tmp_path / "src.jar"
    src.write_bytes(payload)
    dest = tmp_path / "synthea.jar"
    with pytest.raises(ChecksumError):
        fetch_jar(_jar(src, dest, payload, sha="0" * 64), progress=False)
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()
