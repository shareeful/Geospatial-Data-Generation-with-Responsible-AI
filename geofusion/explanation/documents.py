"""Task 4.2: Synthetic Datasheet, Model Card and Provenance Certificate."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import rasterio

from ..generation.provenance import file_digest


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def _number(value, digits=3):
    return "n/a" if value is None or value != value else f"{value:.{digits}f}"


def _write_map(path, site, predicted):
    image = site.to_map(predicted, fill=-1).astype("int16")
    with rasterio.open(path, "w", driver="GTiff", height=image.shape[0], width=image.shape[1], count=1,
                       dtype="int16", crs=site.grid.crs, transform=site.grid.transform, nodata=-1,
                       compress="deflate") as target:
        target.write(image, 1)
        target.update_tags(classes=json.dumps(dict(enumerate(site.class_names))))


def _datasheet(cfg, site, metrics, seed):
    layers = _table(["Layer", "Source", "Group", "Valid share", "Threshold"],
                    [(x["name"], x["source"], x["group"], _number(x["valid_share"]), x["threshold"])
                     for x in site.layers])
    classes = _table(["Class", "Share in synthetic data", "Share in study area"],
                     [(name, _number(share), _number((site.labels == i).mean(), 4))
                      for i, (name, share) in enumerate(zip(site.class_names, metrics["class_share"]))])
    return f"""# Synthetic Datasheet: {site.name}

## Purpose
Synthetic flood-risk training data that stands in for restricted real records in the fused, PCA-compressed
feature space. Each record is a feature vector with a risk class. It is not an image and has no coordinates.

## Composition
- Records: {cfg.cgan.synthetic_samples}
- Features: {metrics['components']} principal components of {len(site.layers)} harmonised layers
- Seed: {seed}

{classes}

## Preprocessing
Layers were reprojected to {cfg.harmonisation.crs} at {cfg.harmonisation.resolution_m} m, checked for validity,
standardised and compressed with PCA ({cfg.fusion.pca_variance:.1%} of variance). Training records were
geo-stratified over {len(site.zone_names)} wards and class-balanced. Coordinates were coarsened to
{cfg.anonymity.cell_m} m cells with at least {cfg.anonymity.k} observations.

{layers}

## Privacy
- Mechanism: DP-SGD on the discriminator, clipping norm {cfg.privacy.clip_norm}, noise multiplier {metrics['sigma']}
- Budget spent: epsilon {_number(metrics['epsilon'])} at delta {cfg.privacy.delta}
- Scope: one row of the training matrix. Protection is weaker for rows repeated by oversampling. The scaler, the
  PCA basis and the ward-level fairness statistic are computed without noise, so the value bounds the clipped and
  noised gradient computation and is not an end-to-end guarantee.
- Membership inference AUC: {_number(metrics['mia_auc'])} (shadow-model attack; 0.5 means no signal was found by
  this attack, not that memorisation is absent)

## Known biases
- Geographic Gini Index of attributed ward coverage: {_number(metrics['ggi'])}
- Classes are balanced by design and do not follow the natural prevalence.
- The flood vector layers are related to the risk labels, so results with all layers do not show that flood risk
  can be predicted from the other modalities alone.

## Intended use
Training and comparing flood-risk classifiers in the same feature space.

## Not suitable for
Property-level decisions, estimation of real class prevalence, analysis of pixel texture, or sites whose fusion
basis differs from the one stored with this dataset.
"""


def _model_card(cfg, site, metrics):
    classes = _table(["Class", "Test pixels", "Precision", "Recall", "F1"],
                     [(name, metrics["class_pixels"][i], _number(metrics["class_precision"][i]),
                       _number(metrics["class_recall"][i]), _number(metrics["class_f1"][i]))
                      for i, name in enumerate(site.class_names)])
    zones = _table(["Ward", "Macro F1", f"TPR {cfg.labels.positive_class}"],
                   [(name, _number(metrics["zone_f1"][i]), _number(metrics["zone_tpr"][i]))
                    for i, name in enumerate(site.zone_names)])
    settings = cfg.classifier
    return f"""# Model Card: flood-risk classifier, {site.name}

## Model
Random Forest, {settings.n_estimators} trees, maximum depth {settings.max_depth}, class weight
{settings.class_weight}. Trained only on synthetic data and tested on real held-out pixels.

## Performance on real test pixels
- Overall accuracy: {_number(metrics['overall_accuracy'])}
- Macro F1: {_number(metrics['macro_f1'])}
- Cohen's kappa: {_number(metrics['kappa'])}

{classes}

## Fairness
- sEOD: {_number(metrics['seod'])}
- ZPR: {_number(metrics['zpr'])} at a tolerance of {cfg.fairness.tau_zpr}

{zones}

## Known limits and failure modes
- Training and test pixels are not separated in space here, so these values are optimistic for new locations.
  See the results under spatially blocked validation.
- Wards with few pixels of class {cfg.labels.positive_class} have uncertain or missing true positive rates.
- Predictions near land-cover transitions are the least stable.

## Intended use
Screening and prioritisation in support of expert assessment. Not a replacement for a statutory flood-risk
assessment.
"""


def write_documents(folder: Path, cfg, site, spec, metrics, arrays):
    target = folder / "documents"
    target.mkdir()
    (target / "synthetic_datasheet.md").write_text(_datasheet(cfg, site, metrics, spec.seed), encoding="utf-8")
    (target / "model_card.md").write_text(_model_card(cfg, site, metrics), encoding="utf-8")
    prediction = None
    if "map" in arrays:
        _write_map(target / "risk_map.tif", site, arrays["map"])
        prediction = {"file": "risk_map.tif", "sha256": file_digest(target / "risk_map.tif")}
    certificate = {
        "issued": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "site": site.name, "seed": spec.seed, "provenance_completeness": metrics["pcs"],
        "chain": [
            {"step": "prediction", "map": prediction, "classes": site.class_names},
            {"step": "classifier", "type": "random_forest", "settings": dict(cfg.classifier),
             "trained_on": metrics["hashes"]["dataset_hash"]},
            {"step": "synthetic_dataset", "file": "synthetic.csv.gz", "sha256": metrics["hashes"]["dataset_hash"],
             "records": cfg.cgan.synthetic_samples, "sample_tags": ["risk_class", "training_epoch", "generator_hash",
                                                                    "pca_hash"]},
            {"step": "generator", "file": "generator.pt", "sha256": metrics["hashes"]["generator_hash"],
             "epochs": metrics["epochs"], "feedback_iterations": len(metrics["trajectory"]),
             "epsilon": metrics["epsilon"], "delta": cfg.privacy.delta, "noise_multiplier": metrics["sigma"],
             "clip_norm": cfg.privacy.clip_norm},
            {"step": "pca", "file": "fusion.npz", "digest": metrics["hashes"]["pca_hash"],
             "components": metrics["components"], "modality_contribution_traceability": metrics["mct"]},
            {"step": "harmonised_layers", "layers": site.layers},
            {"step": "raw_modalities", "records": site.records},
        ],
    }
    with open(target / "provenance_certificate.json", "w", encoding="utf-8") as handle:
        json.dump(certificate, handle, indent=2)
