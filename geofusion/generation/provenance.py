"""Task 2.5: lineage of synthetic samples and the Provenance Completeness Score."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def file_digest(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_fusion(fusion, path):
    np.savez(path, mean=fusion.mean, scale=fusion.scale, components=fusion.components,
             explained=fusion.explained, layers=json.dumps(fusion.layers))


def write_synthetic(folder: Path, model, fusion, features, labels, class_names) -> dict:
    """Store the generator, the fusion basis and the tagged synthetic dataset."""
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state(), folder / "generator.pt")
    save_fusion(fusion, folder / "fusion.npz")
    generator_hash = file_digest(folder / "generator.pt")
    table = pd.DataFrame(features, columns=[f"PC{i + 1}" for i in range(features.shape[1])])
    table.insert(0, "sample_id", [f"{generator_hash[:12]}-{i:06d}" for i in range(len(table))])
    table["risk_class"] = np.array(class_names)[labels]
    table["training_epoch"] = model.epoch
    table["generator_hash"] = generator_hash
    table["pca_hash"] = fusion.digest
    table.to_csv(folder / "synthetic.csv.gz", index=False)
    return {"generator_hash": generator_hash, "pca_hash": fusion.digest,
            "dataset_hash": file_digest(folder / "synthetic.csv.gz")}


def _stored_fusion_digest(path) -> tuple[str, list[dict]]:
    with np.load(path) as stored:
        layers = json.loads(str(stored["layers"]))
        digest = hashlib.sha256()
        for name in ("mean", "scale", "components"):
            digest.update(np.ascontiguousarray(stored[name], dtype="float64").tobytes())
    digest.update("|".join(layer["name"] for layer in layers).encode())
    return digest.hexdigest(), layers


def provenance_completeness(folder: Path, records, class_names, logged_epochs) -> float:
    """Share of synthetic samples whose lineage can be followed back to the raw modalities.

    Every link is checked against the stored files: sample tag, generator
    checkpoint, training epoch, loading matrix, quality-assured layers, and the
    registered raw modalities with identifier and timestamp.
    """
    table = pd.read_csv(folder / "synthetic.csv.gz")
    generator_hash = file_digest(folder / "generator.pt")
    pca_hash, layers = _stored_fusion_digest(folder / "fusion.npz")
    known = {record["identifier"] for record in records if record["timestamp"] and record["sha256"]}
    layers_traced = all(layer["retained"] and layer["identifiers"]
                        and set(layer["identifiers"].split(";")) <= known for layer in layers)
    scores = table.filter(regex=r"^PC\d+$")
    complete = (
        table["sample_id"].notna() & ~table["sample_id"].duplicated()
        & table["risk_class"].isin(class_names)
        & table["training_epoch"].isin(logged_epochs)
        & (table["generator_hash"] == generator_hash)
        & (table["pca_hash"] == pca_hash)
        & np.isfinite(scores).all(axis=1)
    )
    return float((complete & layers_traced).mean())
