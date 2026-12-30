"""Configuration loading and validation.

Settings are read from one YAML file. Access is strict: a missing key raises an
error, so no setting falls back silently to a value written in the code.
"""

from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
from pathlib import Path

import yaml

VECTOR_AND_RASTER_SOURCES = ("labels", "R1", "R2", "V1", "V2", "V3", "V4", "V5")


class ConfigError(Exception):
    """The configuration is incomplete or inconsistent."""


class Node(dict):
    """Dictionary with attribute access that raises on unknown keys."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise ConfigError(f"Setting '{key}' is missing. Available here: {sorted(map(str, self))}") from None

    def __setattr__(self, key, value):
        self[key] = value


def _wrap(value):
    if isinstance(value, dict):
        return Node({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def load_config(path: str | Path) -> Node:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    with open(path, encoding="utf-8") as handle:
        return _wrap(yaml.safe_load(handle))


def expand_files(pattern: str) -> list[str]:
    """Resolve a file, a folder or a glob pattern to a sorted list of files."""
    path = Path(pattern).expanduser()
    if path.is_dir() and path.suffix.lower() != ".gdb":
        rasters = {".tif", ".tiff", ".asc", ".jp2", ".img", ".vrt"}
        return sorted(str(p) for p in path.iterdir() if p.suffix.lower() in rasters)
    if path.exists():
        return [str(path)]
    return sorted(glob.glob(str(path), recursive=True))


def _check_date(value, name, problems):
    if value is None:
        problems.append(f"{name}: date is not set")
        return
    try:
        dt.date.fromisoformat(str(value))
    except ValueError:
        problems.append(f"{name}: '{value}' is not a YYYY-MM-DD date")


def _check_path(value, name, problems, folder=False):
    if value is None:
        problems.append(f"{name}: path is not set")
    elif folder and not Path(value).expanduser().is_dir():
        problems.append(f"{name}: folder not found: {value}")
    elif not folder and not expand_files(value):
        problems.append(f"{name}: no file found at {value}")


def path_problems(cfg: Node, sites: list[str]) -> list[str]:
    """List every path, date or column name that still has to be set."""
    problems = []
    if cfg.paths.output_dir is None:
        problems.append("paths.output_dir: path is not set")
    for site in sites:
        entry = cfg.paths[site]
        prefix = f"paths.{site}"
        _check_path(entry.study_area.path, f"{prefix}.study_area", problems)
        _check_path(entry.wards.path, f"{prefix}.wards", problems)
        if entry.wards.id_field is None:
            problems.append(f"{prefix}.wards: id_field is not set")
        if entry.labels.risk_field is None:
            problems.append(f"{prefix}.labels: risk_field is not set")
        for source in VECTOR_AND_RASTER_SOURCES:
            _check_path(entry[source].path, f"{prefix}.{source}", problems)
            _check_date(entry[source].date, f"{prefix}.{source}", problems)
        for i, scene in enumerate(entry.R3):
            _check_path(scene.path, f"{prefix}.R3[{i}]", problems, folder=True)
            _check_date(scene.date, f"{prefix}.R3[{i}]", problems)
    return problems


def site_layers(cfg: Node, site: str) -> list[Node]:
    """Layers of a site, checked against the number the site is expected to have."""
    names = [layer.name for layer in cfg.layers]
    if len(set(names)) != len(names):
        raise ConfigError("Layer names must be unique")
    excluded = set(cfg.sites[site].excluded_layers)
    unknown = excluded - set(names)
    if unknown:
        raise ConfigError(f"sites.{site}.excluded_layers names unknown layers: {sorted(unknown)}")
    layers = [layer for layer in cfg.layers if layer.name not in excluded]
    expected = cfg.sites[site].expected_layers
    if len(layers) != expected:
        raise ConfigError(f"Site '{site}' defines {len(layers)} layers but expects {expected}")
    for layer in layers:
        if layer.group not in cfg.layer_groups:
            raise ConfigError(f"Layer '{layer.name}' has unknown group '{layer.group}'")
    return layers


def require_inputs(cfg: Node, sites: list[str]) -> None:
    """Stop unless every input of the given sites is set and present."""
    problems = path_problems(cfg, sites)
    if problems:
        listing = "\n".join(f"  - {p}" for p in problems)
        raise ConfigError(
            f"{len(problems)} input(s) must be set in the configuration file before anything can run:\n{listing}"
        )
    for site in sites:
        site_layers(cfg, site)


def fingerprint(*parts) -> str:
    """Short stable hash of configuration sections, used to name cached files."""
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]
