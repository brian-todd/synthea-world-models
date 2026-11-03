"""Download the pinned Synthea jar and verify its size and SHA-256."""

import hashlib
import urllib.request
from pathlib import Path

from tqdm import tqdm

from synthea_world_models.config import JarConfig, resolve

CHUNK = 1 << 20


class ChecksumError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def verify_jar(path: Path, jar: JarConfig) -> None:
    """Raise ``ChecksumError`` unless ``path`` matches the pinned size and hash."""
    size = path.stat().st_size
    if size != jar.size:
        raise ChecksumError(f"{path}: size {size}, expected {jar.size}")
    digest = sha256_file(path)
    if digest != jar.sha256:
        raise ChecksumError(f"{path}: sha256 {digest}, expected {jar.sha256}")


def fetch_jar(jar: JarConfig, force: bool = False, progress: bool = True) -> Path:
    """Download the jar to its configured path, unless a verified copy is already there.

    The download goes to a ``.part`` file and is renamed only after verification, so a
    partial or corrupt download never sits at the final path.
    """
    dest = resolve(jar.path)
    if dest.exists() and not force:
        verify_jar(dest, jar)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with (
            urllib.request.urlopen(jar.url, timeout=60) as resp,
            part.open("wb") as out,
            tqdm(
                total=jar.size, unit="B", unit_scale=True, desc=dest.name, disable=not progress
            ) as bar,
        ):
            while chunk := resp.read(CHUNK):
                out.write(chunk)
                bar.update(len(chunk))
        verify_jar(part, jar)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)
    return dest
