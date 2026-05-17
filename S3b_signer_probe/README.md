# S3b Signer Probe Diagnosis

Train lightweight signer classifier probes on frozen S3_base embeddings to quantify signer information readability.

## Quick Summary

Linear and MLP probes are trained on pre-extracted S3a embeddings across 3 layers (CNN, Transformer, Final).
Probe split: per-signer 8:1:1 (seed=42), all 21 signers get their own probe_train/val/test.
Higher probe accuracy → more signer information in that layer.

## Structure

- `src/` — Split construction, probe training, evaluation, plotting
- `splits/` — Probe split CSVs and summary
- `checkpoints/` — 6 probe model checkpoints
- `logs/` — Training log CSVs
- `results/` — Metrics JSON + comparison CSV
- `figures/` — Confusion matrices + accuracy comparison
- `reports/` — Full analysis report

## How to Run

```bash
conda activate SL_interuption
python S3b_signer_probe/src/build_probe_split.py
python S3b_signer_probe/src/train_probe.py
python S3b_signer_probe/src/plot_probe_results.py
```
