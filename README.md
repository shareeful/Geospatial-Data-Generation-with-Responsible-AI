# Multi-Modal Geospatial Data Fusion and Generation with Responsible AI Practice

Implementation of the four-phase methodology in the paper by Muhammad Hassan, Bilal Sardar, Shareeful Islam,
Maryam Imani and Akram Hakiri, prepared for *Transactions in GIS*.

The code fuses satellite, terrain and vector layers into one feature matrix, trains a conditional GAN under a
stated differential privacy budget and a spatial fairness penalty, validates the synthetic data, feeds the
result back to data preparation, and explains and documents the final classifier.

**No data is included.** The Chelmsford dataset was compiled from restricted sources. You need your own copies
of the inputs, and nothing runs until their paths are set in `config/config.yaml`. The repository has no
placeholder data, and no result from the paper is stored in the code.

## Quick start

Python 3.10 is required, because the paper uses PyTorch 2.0 and Opacus 1.4.

```bash
pip install -r requirements.txt
```

Fill in section 1 (`paths`) of `config/config.yaml`. [docs/DATA.md](docs/DATA.md) describes each input. Then
check the inputs:

```bash
python -m geofusion check
```

Run one experiment, or all of them:

```bash
python -m geofusion run bias
```

```bash
python -m geofusion run all
```

Results are written to `paths.output_dir`:

| Folder | Content |
|---|---|
| `tables/` | Tables 8 to 18 as CSV, with mean ± standard deviation over the seeds |
| `figures/` | Figures 3 to 11 as PNG |
| `runs/` | One folder per run: metrics, predictions, generator, tagged synthetic dataset, documents |
| `cache/` | Harmonised layers of each site |

Finished runs are reused, so an interrupted experiment continues where it stopped. A run is repeated when a
setting or an input path changes. To spread the work, run `python -m geofusion prepare` once, start several
processes with different `--seeds`, then run once more without `--seeds` to build the tables.

## Experiments

| Name | Section | Output |
|---|---|---|
| `bias` | 5.4 | Table 8, Figures 3 and 4 |
| `privacy` | 5.5 | Table 9, Figures 5 and 6, attack statistics |
| `utility` | 5.6 | Table 10, Figure 7 |
| `explanation` | 5.7 | Figures 8 to 11 |
| `generalisation` | 5.8 | Table 11 (Leeds) |
| `ablation` | 5.9 | Table 12 |
| `post_hoc` | 5.10 | Table 13 |
| `feedback` | 5.11 | Table 14 |
| `blocked` | 5.12 | Table 15 |
| `flood_layers` | 5.12 | Table 16 |
| `generators` | 5.12 | Table 17 |
| `all` | 5.4 to 5.13 | Everything above and Table 18 |

## Method and code

| Phase | Code |
|---|---|
| 1. Data preparation: harmonisation, PCA, geo-stratified sampling, k-anonymity | `geofusion/data`, `geofusion/preparation` |
| 2. Generative training: cGAN, DP-SGD, sEOD penalty, provenance tags | `geofusion/generation` |
| 3. Validation: utility, spatial fidelity, membership inference, feedback loop | `geofusion/validation`, `geofusion/pipeline.py` |
| 4. Explanation and accountability: GWFA, CSD, AD, datasheet, model card, certificate | `geofusion/explanation` |

[docs/PAPER_MAP.md](docs/PAPER_MAP.md) links every equation, task and table to its function.

## Settings the paper leaves open

The paper does not give every detail, for example the full list of the 35 layers, the ZPR tolerance and the
widths of the network layers. These values are marked `[open]` in the configuration file and explained in
[docs/OPEN_CHOICES.md](docs/OPEN_CHOICES.md). They were chosen for this implementation, so results can differ
from the published values.

## Hardware

The paper reports an NVIDIA Tesla T4. PyTorch uses the GPU when one is present. Random Forests run on
scikit-learn, or on RAPIDS cuML when it is installed:

```bash
pip install --extra-index-url https://pypi.nvidia.com "cuml-cu11==24.4.*"
```

cuML forests have no class weights, so unbalanced training sets always use scikit-learn.
