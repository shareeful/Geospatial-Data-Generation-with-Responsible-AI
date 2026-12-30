"""Harmonisation operator: turns the raw modalities of a site into one feature table."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rasterio.warp import Resampling
from scipy import ndimage

from ..config import ConfigError, expand_files, fingerprint, site_layers
from .grid import Grid, build_grid, match_field, read_vector
from .ingest import ingest
from .sentinel2 import Sentinel2
from .terrain import Terrain, fill_nearest
from .vectors import LineNetwork, flood_presence, risk_labels

log = logging.getLogger(__name__)


@dataclass
class SiteData:
    """All study-area pixels of one site after harmonisation."""

    name: str
    grid: Grid
    rows: np.ndarray
    cols: np.ndarray
    features: np.ndarray          # pixels x layers
    labels: np.ndarray            # class index
    zones: np.ndarray             # ward index
    clear_share: np.ndarray       # share of Sentinel-2 dates on which the pixel is cloud-free
    layers: list[dict]            # name, source, group, quality, identifiers
    records: list[dict]           # ingestion records of the raw modalities
    zone_names: list[str]
    class_names: list[str]

    @property
    def coordinates(self):
        return self.grid.centres(self.rows, self.cols)

    @property
    def zone_pixels(self):
        return np.bincount(self.zones, minlength=len(self.zone_names))

    @property
    def clear(self):
        """Pixels that are valid before any cloud-gap recovery."""
        return self.clear_share >= 1.0

    def layer_index(self, sources=None, without=()):
        """Column numbers of the layers from given raw sources."""
        return np.array([i for i, layer in enumerate(self.layers)
                         if (sources is None or layer["source"] in sources) and layer["source"] not in without])

    def to_map(self, values, fill=np.nan):
        image = np.full(self.grid.shape, fill, dtype="float64")
        image[self.rows, self.cols] = values
        return image


def _cache_file(cfg, site) -> Path:
    key = fingerprint(cfg.paths[site], cfg.harmonisation, cfg.labels, cfg.sites[site], site_layers(cfg, site))
    return Path(cfg.paths.output_dir).expanduser() / "cache" / f"{site}_{key}.npz"


def load_site(cfg, site: str) -> SiteData:
    """Harmonised data of a site, read from the cache when the inputs are unchanged."""
    path = _cache_file(cfg, site)
    if not path.is_file():
        data = harmonise(cfg, site)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"grid": vars(data.grid), "layers": data.layers, "records": data.records,
                "zone_names": data.zone_names, "class_names": data.class_names}
        partial = path.with_name(f"{path.stem}.{os.getpid()}.npz")
        np.savez_compressed(partial, rows=data.rows, cols=data.cols, features=data.features, labels=data.labels,
                            zones=data.zones, clear_share=data.clear_share, meta=json.dumps(meta))
        partial.replace(path)
        return data
    with np.load(path) as stored:
        meta = json.loads(str(stored["meta"]))
        grid = Grid(**meta.pop("grid"))
        arrays = {key: stored[key] for key in ("rows", "cols", "features", "labels", "zones", "clear_share")}
    return SiteData(name=site, grid=grid, **arrays, **meta)


def harmonise(cfg, site: str) -> SiteData:
    settings, paths = cfg.harmonisation, cfg.paths[site]
    crs, resolution = settings.crs, settings.resolution_m

    area = read_vector(paths.study_area, crs)
    inner = build_grid(area, crs, resolution)
    pad = int(np.ceil(settings.edge_buffer_m / resolution))
    grid = inner.padded(pad)
    crop = (slice(pad, pad + inner.height), slice(pad, pad + inner.width))

    wards = read_vector(paths.wards, crs)
    ward_field = match_field(wards, paths.wards.id_field, paths.wards.path)
    codes = sorted(wards[ward_field].astype(str).unique())
    zone_map = grid.rasterise(((g, codes.index(str(c))) for g, c in zip(wards.geometry, wards[ward_field])),
                              fill=-1, dtype="int16")
    inside = grid.rasterise(((g, 1) for g in area.geometry), fill=0, dtype="uint8").astype(bool)
    outside_wards = int((inside & (zone_map < 0)).sum())
    if outside_wards:
        log.warning("%s: %d study-area pixels lie in no ward and are left out", site, outside_wards)
    study = inside & (zone_map >= 0)
    if not study.any():
        raise ConfigError(f"The wards of '{site}' do not overlap its study area")

    log.info("%s: %d pixels at %g m, %d wards", site, study.sum(), resolution, len(codes))
    records, columns, meta = [], [], []

    def register(source, files, date):
        record = ingest(source, files, date)
        records.append(record.as_dict())
        return record.identifier

    satellite = Sentinel2(paths.R3, grid, settings.sentinel2)
    records.extend(record.as_dict() for record in satellite.records)

    dem_files, lc_files = expand_files(paths.R1.path), expand_files(paths.R2.path)
    edges = ndimage.morphological_gradient(zone_map, size=3) != 0
    distance = ndimage.distance_transform_edt(~edges, sampling=resolution)
    terrain = Terrain(grid.read_raster(dem_files, Resampling.average), distance <= settings.dem.seam_width_m,
                      resolution, settings.dem)
    landcover = grid.read_raster(lc_files, Resampling.mode, categorical=True)
    landcover[landcover < 0] = np.nan

    identifiers = {"R1": register("R1", dem_files, paths.R1.date), "R2": register("R2", lc_files, paths.R2.date)}
    networks, floods = {}, {}
    for source in ("V1", "V2", "V3", "V4", "V5"):
        frame = read_vector(paths[source], crs)
        identifiers[source] = register(source, expand_files(paths[source].path), paths[source].date)
        if source in ("V1", "V2"):
            networks[source] = LineNetwork(frame, grid, settings.lines.sample_spacing_m)
        else:
            size = settings.flood.filter_size_px if source in settings.flood.filtered_sources else None
            floods[source] = flood_presence(frame, grid, size)

    for spec in site_layers(cfg, site):
        origin = identifiers.get(spec.source)
        if spec.source == "R3":
            values, valid, origin = satellite.layer(spec)
        elif spec.source == "R1":
            values, valid = terrain.layer(spec.op), terrain.valid
        elif spec.source == "R2":
            valid = np.isfinite(landcover)
            values = np.where(valid, np.isin(landcover, settings.landcover.classes[spec["class"]]), np.nan)
        elif spec.source in networks:
            network = networks[spec.source]
            values = network.proximity() if spec.op == "proximity" else network.density(spec.radius_m)
            valid = np.isfinite(values)
        else:
            values = floods[spec.source]
            valid = np.isfinite(values)

        quality = float(valid[study].mean())
        satellite_layer = spec.source == "R3"
        threshold = settings.quality.tau_satellite if satellite_layer else settings.quality.tau_static
        kept = quality >= threshold
        log.info("%s: %-28s valid %5.1f%%  %s", site, spec.name, 100 * quality, "kept" if kept else "rejected")
        meta.append({"name": spec.name, "source": spec.source, "group": spec.group, "identifiers": origin,
                     "valid_share": quality, "threshold": threshold, "retained": kept})
        if kept:
            columns.append(fill_nearest(np.where(study, values, np.nan))[crop][study[crop]].astype("float32"))

    label_frame = read_vector(paths.labels, crs)
    register("labels", expand_files(paths.labels.path), paths.labels.date)
    labels = risk_labels(label_frame, grid, paths.labels.risk_field, cfg.labels, paths.labels.path)

    rows, cols = np.nonzero(study[crop])
    zones = zone_map[crop][rows, cols]
    present = np.unique(zones)
    zones = np.searchsorted(present, zones)
    rejected = [layer["name"] for layer in meta if not layer["retained"]]
    if rejected:
        log.warning("%s: layers rejected by the quality check: %s", site, ", ".join(rejected))
    return SiteData(
        name=site, grid=inner, rows=rows, cols=cols, features=np.column_stack(columns),
        labels=labels[crop][rows, cols].astype("int64"), zones=zones.astype("int64"),
        clear_share=satellite.valid[(slice(None), *crop)][:, rows, cols].mean(axis=0),
        layers=[layer for layer in meta if layer["retained"]], records=records,
        zone_names=[codes[i] for i in present], class_names=list(cfg.labels.classes))
