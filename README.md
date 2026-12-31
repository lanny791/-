# PACE: Protocol-Aware Cross-Dataset Encoding for Rehabilitation Exercise Quality Assessment

[中文说明](README.zh-CN.md) · [Reproduction guide](REPRODUCIBILITY.md)

PACE shares motion encoders across eight rehabilitation datasets. Each dataset retains its skeletal connections, and exercises share a prediction head when they belong to the same dataset and assessment type. The system combines six neural networks with task-specific ExtraTrees models.

The experiments address three questions:

- How does sharing encoders change the number of stored parameters and predictive performance when each assessment uses six networks?
- How does grouping prediction heads by protocol compare with separate heads and random groups of matched capacity?
- When the target dataset is held out, how does the choice of positive class in the source tasks affect classification and score ranking?

## Installation

Run from the repository root with Python 3.12. Use Linux and a compatible CUDA build of PyTorch 2.7.1 for the supplementary training jobs. The unit tests use synthetic inputs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
```

## Data

Obtain the [Rehab-Pile data and published splits](https://github.com/MSD-IRIMAS/DeepRehabPile) under the applicable dataset terms. Place the classification and regression directories under `data/raw/`. Skip preprocessing if the 60 task files and their matching JSON metadata are already in `data/rehabpile/`.

```bash
python -m rehab.preprocess --raw data/raw --out data/rehabpile
python -m rehab check
python -m rehab list
```

The input check covers 60 tasks and 341 task–fold combinations. Set `REHAB_DATA` and `REHAB_OUTPUT` to use alternative paths for the prepared data and run outputs. Data, trained weights and prediction files are excluded from this repository.

## Code

| Path | Purpose |
| --- | --- |
| [configs](configs) | Task fingerprints, preprocessing and job specifications |
| [rehab/train.py](rehab/train.py) | Neural encoders, conditioning and training |
| [rehab/et.py](rehab/et.py) | Tree models |
| [rehab/lodo.py](rehab/lodo.py) | Leave-one-dataset-out evaluation |
| [rehab/supplement](rehab/supplement) | Matched training comparisons, exclusion rules, label polarity and head ablations |
| [rehab/paired.py](rehab/paired.py) | Paired comparisons and Holm correction |
| [analysis/diagnostics.py](analysis/diagnostics.py) | Exercise-level error analysis from saved predictions |
| [tests](tests) | Unit tests |

See the [reproduction guide](REPRODUCIBILITY.md) for the run order, table references and interpretation of the diagnostic fields.
