# S4_CNN_GRL: GRL Signer Adversarial Branch

S4 experiment: S3_base backbone + GRL signer adversarial branch at CNN output.

## Objective

Add a Gradient Reversal Layer (GRL) + linear signer classifier at the CNN output to adversarially suppress signer-specific information, and evaluate signer-independent gloss classification performance.

## Structure

```
S4_cnn_grl/
  README.md
  configs/
    S4_cnn_grl.yaml
  src/
    grl.py
    dataset.py
    models.py
    train.py
    evaluate.py
    visualize.py
    utils.py
  checkpoints/
  logs/
  results/
  figures/
  reports/
```

## Usage

### Train

```bash
python -m S4_cnn_grl.src.train
```

Optional arguments: `--batch_size`, `--lr`, `--device`, `--max_epochs`, `--lambda_grl`, `--lambda_signer_loss`, `--skip_preflight`

### Evaluate

```bash
python S4_cnn_grl/src/evaluate.py --checkpoint S4_cnn_grl/checkpoints/S4_cnn_grl_best.pth
```

### Visualize

```bash
python S4_cnn_grl/src/visualize.py --checkpoint S4_cnn_grl/checkpoints/S4_cnn_grl_best.pth
```

## Model

- Backbone: S3_base (CNN [128, 256, 256] + Transformer 2-layer)
- GRL position: CNN output masked temporal mean pooling → GRL → Linear signer classifier
- Signer classifier: Linear(256, num_train_signers)
- lambda_grl = 1.0, lambda_signer_loss = 0.1
- total_loss = gloss_loss + 0.1 * signer_loss
- Signer loss only computed on train split
- Best checkpoint selected by val_gloss_accuracy

## Data

- S2b normalized data
- S3 train/val/test splits (signer-independent: 17/2/2)
