# From the paper to the code

## Equations

| Equation | Meaning | Function |
|---|---|---|
| 1 | Ingestion record | `data/ingest.py: ingest` |
| 2 | Geographic Gini Index | `validation/fairness.py: geographic_gini` |
| 3 | Zonal Parity Ratio | `validation/fairness.py: zonal_parity_ratio` |
| 4 | Conditional GAN objective | `generation/cgan.py: ResponsibleCGAN` |
| 5, 6 | Per-sample clipping and noise | `generation/privacy.py: DiscriminatorUpdater` |
| 7 | Rényi DP accounting | `generation/privacy.py: PrivacyLedger` |
| 8, 9 | Discriminator loss with sEOD | `generation/cgan.py: fairness_penalty`, `validation/fairness.py: spatial_equal_opportunity` |
| 10 | Cohen's kappa | `validation/classification.py: cohen_kappa` |
| 11 | MIA-AUC | `validation/membership.py: attack_auc` |
| 12, 13 | Feedback update and convergence | `validation/feedback.py: update_parameters`, `largest_change` |
| 14 | GWFA | `explanation/attribution.py: geographically_weighted_attribution` |
| 15 | Counterfactual Spatial Distance | `explanation/counterfactual.py: counterfactual_distance` |
| 16 | Attribution Divergence | `explanation/attribution.py: attribution_divergence` |

## Tasks

| Task | Function |
|---|---|
| 1.1 Data fusion | `data/stack.py: harmonise`, `preparation/fusion.py: Fusion` |
| 1.2 Fairness | `preparation/sampling.py: allocate`, `draw` |
| 1.3 Privacy | `preparation/sampling.py: anonymise` |
| 2.1, 2.2 Model and training | `generation/cgan.py` |
| 2.3 Privacy | `generation/privacy.py` |
| 2.4 Fairness | `generation/cgan.py: fairness_penalty` |
| 2.5 Provenance | `generation/provenance.py`, `generation/monitoring.py` |
| 3.1 Utility | `validation/classification.py`, `validation/spatial.py` |
| 3.2 Membership inference | `validation/membership.py` |
| 3.3 Explainability monitoring | `generation/monitoring.py: TrainingMonitor` |
| 3.4 Ablation, A0 to A5 | `conditions` in `config/config.yaml`, `pipeline.py` |
| 3.5 Feedback loop | `pipeline.py: Pipeline._train_cgan`, `validation/feedback.py` |
| 4.1 Explanations | `explanation/attribution.py`, `counterfactual.py`, `adversarial.py` |
| 4.2 Accountability documents | `explanation/documents.py` |

## Source corrections (Table 7)

| Source | Correction | Function |
|---|---|---|
| Sentinel-2 | Temporal median compositing | `data/sentinel2.py: Sentinel2` |
| LiDAR DEM | Terrain-conditioned interpolation | `data/terrain.py: condition_terrain` |
| Land cover | Majority resampling | `data/stack.py: harmonise` |
| Flood V3, V4 | Morphological filtering | `data/vectors.py: flood_presence` |
| Flood V5 | Input only, not used for labels | `data/stack.py: harmonise` |
| Rivers, roads | Proximity and density surfaces | `data/vectors.py: LineNetwork` |

## Section 5.2 and 5.12

| Item | Function |
|---|---|
| Random split, stratified by ward and class | `preparation/splits.py: random_partition` |
| Five-fold spatially blocked validation with buffer | `preparation/splits.py: blocked_partitions` |
| Majority rule on V3 and V4 | `reporting/tables.py: majority_rule_accuracy` |
| CTGAN, TabDDPM, DP-CTGAN | `generation/baselines.py` |
