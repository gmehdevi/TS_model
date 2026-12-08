# Tree Species Classification

PyTorch experiments for identifying tree species and estimating their proportions from satellite imagery and forestry records. The project compares ways of grouping and labelling training data, then uses visualisations and raster outputs to inspect how those choices affect predictions.

Two workflows are included:

- **Class labels:** classify image patches into species or species groups.
- **Soft labels:** train against species distributions associated with each patch folder.

![Tree species workflow: satellite imagery and forestry records produce class or distribution labels, models are trained, then patch predictions and class-index GeoTIFFs are produced.](docs/images/overview.svg)

*Illustrative data flow, not an evaluation result.*

## Setup

Run commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Training selects CUDA when available and otherwise uses the CPU. Input imagery, forestry data and trained checkpoints are supplied separately. The configuration files contain example settings and local paths that must be replaced.

## Soft-label workflow

The training dataset consists of patch folders and a CSV containing `folder` and `labels` columns. `labels` contains a comma-separated distribution in the order defined by `SPECIES_ORDER` in [`TS_soft_labels/train.py`](TS_soft_labels/train.py). The current schema contains 19 species codes; training normalises each distribution.

[`TS_soft_labels/soft_labels.py`](TS_soft_labels/soft_labels.py) can derive that CSV from folder names containing density and species tokens. Its parser defines the naming convention. It also removes empty directories, so review the input folder before running it.

Edit [`TS_soft_labels/config.ini`](TS_soft_labels/config.ini): set the patch directory, CSV and checkpoint output path, then choose the model and training options.

```bash
python TS_soft_labels/train.py --config TS_soft_labels/config.ini
```

The configuration controls soft-label or hard-label training, MixUp, augmentation policy, learning rates and early stopping. Model construction is shared through [`models.py`](models.py).

## Class-label workflow

The class-based trainer uses image folders organised by class, with training and validation splits. Its configuration is independent of the soft-label workflow:

```bash
python TS_nClassifier/train.py --config TS_nClassifier/config.ini
```

To resume a class-label training run:

```bash
python TS_nClassifier/train.py \
  --config TS_nClassifier/config.ini \
  --load path/to/checkpoint.pth
```

This workflow saves training curves, classification reports, confusion matrices and sample transformations beside its checkpoint.

## Raster prediction

For a checkpoint produced by the soft-label trainer:

```bash
mkdir -p outputs
python TS_soft_labels/classify_raster.py \
  --checkpoint path/to/checkpoint.pth \
  --raster path/to/imagery.tif \
  --out_tif outputs/species.tif
```

Patch size, stride, batch size and device can be supplied as command-line options. The result is a georeferenced class-index raster. This export contains the predicted class, rather than a full raster of species proportions.

The two trainers save different checkpoint layouts. Both raster-classification scripts expect `model_args` and `state_dict`; class-label checkpoints need their metadata adapted before use with those scripts.

## Project structure

| Path | Purpose |
|---|---|
| `TS_nClassifier/` | Class-labelled patch preparation and training |
| `TS_soft_labels/` | Distribution labels, training and raster prediction |
| `models.py`, `cas_vit.py` | Model construction and CAS-ViT implementation |
| `eval_interactive.py` | Inspect predictions from class-label checkpoints |
| `resources/` | Saved confusion matrices |

## Recorded experiments

Saved classification reports and figures are available in [experiment results](docs/experiment-results.md). The experiments use different class groupings and uneven class support; their scores are not directly comparable.
