# S4a Post-hoc Signer Linear Probe

Post-hoc diagnosis: freeze S4_CNN_GRL best checkpoint, extract embeddings, train linear signer probes, and compare against S3b baseline.

## Objective

Quantitatively verify whether S4's CNN-output GRL reduced signer readability in:
- `cnn_output_pooled`
- `final_embedding`

## Structure

```
S4a_posthoc_probe/
  README.md
  src/
    extract_s4_embeddings.py
    train_linear_probe.py
    plot_probe_results.py
    utils.py
  embeddings/   # 6 npz files (extracted)
  checkpoints/  # 2 probe .pth files (trained)
  logs/         # 2 CSV log files
  results/      # metrics JSON + comparison CSV
  figures/      # confusion matrices + comparison chart
  reports/
```

## Usage

### 1. Extract embeddings

```bash
python -m S4a_posthoc_probe.src.extract_s4_embeddings
```

Loads frozen S4 model, extracts embeddings for all S3 samples, organizes by S3b probe split.

### 2. Train linear probes

```bash
python S4a_posthoc_probe/src/train_linear_probe.py
```

Trains 2 linear signer probes (cnn_output_pooled, final_embedding) with S3b-consistent settings.

### 3. Plot results

```bash
python S4a_posthoc_probe/src/plot_probe_results.py
```

Generates confusion matrices and S4a vs S3b comparison chart.

## Probe settings

- Signer label space: 21 signers (from S3b probe split), NOT 17 from S4 checkpoint
- Probe type: Linear only
- Hyperparameters: same as S3b (LR=1e-3, WD=1e-4, batch=256, patience=15)
- S4 model: fully frozen, eval mode
