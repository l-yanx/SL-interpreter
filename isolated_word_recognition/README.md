# Isolated Word Recognition

This folder keeps the S5 `ChannelAttn_GRL` isolated-word recognition model and the minimal training/evaluation code needed to run it.

## Contents

- `src/models.py` - S5 CNN + Transformer gloss classifier with channel-attention GRL signer branch.
- `src/train.py` - training entrypoint.
- `src/evaluate.py` - evaluation entrypoint for a saved checkpoint.
- `src/dataset.py`, `src/utils.py`, `src/grl.py` - required support code.
- `configs/s5_channel_attn_grl.yaml` - default training configuration.
- `preprocessing/S2b_normalization/` - copied S2b robust shoulder-anchor normalization code, config, and report.
- `splits/` - fixed signer-independent train/val/test split.
- `checkpoints/S5_channel_attn_grl_best.pth` - copied S5 best checkpoint.

## Run

```bash
source /home/lyx/miniconda3/etc/profile.d/conda.sh
conda activate SL_interuption

python isolated_word_recognition/src/train.py
python isolated_word_recognition/src/evaluate.py
```

The normalized sequence data is still read from:

```text
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences
```

The S2b preprocessing version used to create that data is preserved in:

```text
isolated_word_recognition/preprocessing/S2b_normalization
```
