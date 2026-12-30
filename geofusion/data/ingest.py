"""Ingestion function of Equation 1.

Every raw modality m_i acquired at time t is registered as
I(m_i, t) = (x_it, timestamp, ID_i). The identifier is derived from the content
of the files, so the provenance chain can be checked against the raw data later.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ModalityRecord:
    identifier: str
    source: str
    timestamp: str
    files: list[str]
    sha256: str

    def as_dict(self):
        return asdict(self)


def sha256_files(files) -> str:
    digest = hashlib.sha256()
    for name in files:
        with open(name, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _content_files(name: str) -> list[str]:
    """Files that belong to a source: shapefile sidecars and geodatabase folders included."""
    path = Path(name)
    if path.is_dir():
        return sorted(str(p) for p in path.rglob("*") if p.is_file())
    if path.suffix.lower() == ".shp":
        parts = {".shp", ".shx", ".dbf", ".prj"}
        return sorted(str(p) for p in path.parent.glob(path.stem + ".*") if p.suffix.lower() in parts)
    return [name]


def ingest(source: str, files: list[str], date) -> ModalityRecord:
    content = [part for name in files for part in _content_files(name)]
    checksum = sha256_files(content)
    return ModalityRecord(f"{source}-{checksum[:16]}", source, str(date), [Path(f).name for f in content], checksum)
