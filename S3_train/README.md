# S3: Baseline Gloss Classification

S3 stage trains Small / Base / Large backbone models for gloss classification using S2b normalized data.

## Directory Structure

- `configs/` - YAML configuration files
- `src/` - Source code (dataset, models, train, evaluate, visualize, utils, split)
- `splits/` - Train/val/test CSVs and split summary
- `checkpoints/` - Best model checkpoints
- `logs/` - Training logs (CSV per model)
- `results/` - Evaluation metrics (JSON) and confusion matrices
- `figures/` - Loss curves, confusion matrices, embeddings
- `reports/` - S3 report

## Usage

### 1. Data Split

```bash
python -m S3_train.src.split
```

Or directly:

```bash
python S3_train/src/split.py
```

### 2. Train a Model

```bash
python S3_train/src/train.py --model S3_small
python S3_train/src/train.py --model S3_base
python S3_train/src/train.py --model S3_large
```

Optional arguments: `--batch_size`, `--lr`, `--device`, `--max_epochs`, etc.

### 3. Evaluate

```bash
python S3_train/src/evaluate.py --model S3_small --checkpoint S3_train/checkpoints/S3_small_best.pth
```

### 4. Visualize

```bash
python S3_train/src/visualize.py --model S3_small --checkpoint S3_train/checkpoints/S3_small_best.pth
```

## Data

- S2b normalized data: `data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/`
- Input shape: [64, 124, 3] → model input [64, 372]
- Low quality samples filtered, signer-based split (17/2/2)
