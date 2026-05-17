# S3a PCA Visualization Diagnosis

PCA-based visualization of S3_base embeddings to assess whether the feature space is dominated by gloss structure or signer structure.

## Quick Summary

**Core finding**: S3_base's feature space is predominantly structured by **gloss**, not signer. In the Transformer layer's PCA projection, gloss clustering quality reaches 0.80 (train), while signer clustering is near zero (0.008).

## Structure

- `src/` — Extraction, PCA, and plotting scripts
- `embeddings/` — Extracted embeddings (.npz) for train/val/test
- `results/` — PCA summary and coordinate CSV
- `figures/` — 18 single PCA plots + 3 grid plots
- `reports/` — Full analysis report

## How to Reproduce

```bash
conda activate 3D_Reconstruction
python S3a_pca/src/extract_embeddings.py
python S3a_pca/src/run_pca.py
python S3a_pca/src/plot_pca.py
```

See `S3a_pca/reports/S3a_pca_report.md` for full analysis.
