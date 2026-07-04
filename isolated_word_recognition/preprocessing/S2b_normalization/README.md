# S2b Normalization Preprocessing

This is the S2b robust shoulder-anchor normalization code used before S5 training.

Copied from:

```text
data/S2b_normalization
```

The processed data itself remains in `data/` to avoid duplicating tens of thousands of `.npz` files:

```text
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder
```

Current processed dataset count:

```text
31725 files under selected_signs_T64_norm_shoulder
```

Main files:

- `configs/S2b_normalization.yaml`
- `src/run_pipeline.py`
- `src/normalize.py`
- `src/metrics.py`
- `src/visualize.py`
- `src/visualize_masks.py`
- `reports/S2b_normalization_report.md`

Original input dependency:

```text
data/S2a_duration/processed/selected_signs_T64
```
