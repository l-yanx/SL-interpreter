# S9 Softmax Ablation Experiments

S5_ChannelAttn_GRL 结构上的 softmax 系列受控 ablation。

## 实验

| 实验 | lambda | dropout | label_smoothing | classifier | weight_decay |
|------|--------|---------|-----------------|------------|-------------|
| S9_control_s5_retrain | 0.1 | 0.2 | 0.0 | ordinary | 1e-4 |
| S9a_lambda_0.05 | 0.05 | 0.2 | 0.0 | ordinary | 1e-4 |
| S9b_lambda_0.2 | 0.2 | 0.2 | 0.0 | ordinary | 1e-4 |
| S9c_dropout_0.3 | 0.1 | 0.3 | 0.0 | ordinary | 1e-4 |
| S9d_dropout_0.4 | 0.1 | 0.4 | 0.0 | ordinary | 1e-4 |
| S9e_label_smoothing_0.05 | 0.1 | 0.2 | 0.05 | ordinary | 1e-4 |
| S9f_label_smoothing_0.1 | 0.1 | 0.2 | 0.10 | ordinary | 1e-4 |
| S9g_norm_softmax | 0.1 | 0.2 | 0.0 | normalized | 1e-4 |
| S9h_norm_softmax_label_smoothing_0.05 | 0.1 | 0.2 | 0.05 | normalized | 1e-4 |
| S9i_dropout_0.3_label_smoothing_0.05 | 0.1 | 0.3 | 0.05 | ordinary | 1e-4 |
| S9j_weight_decay_5e-4 | 0.1 | 0.2 | 0.0 | ordinary | 5e-4 |

## Quick Start

```bash
# Run preflight check
python -m S9_softmax_ablation.src.run_ablation --skip_preflight

# Run all experiments (with preflight)
python -m S9_softmax_ablation.src.run_ablation

# Run specific experiments only
python -m S9_softmax_ablation.src.run_ablation --only S9_control_s5_retrain,S9i_dropout_0.3_label_smoothing_0.05

# Run single experiment
python S9_softmax_ablation/src/train_one_experiment.py --config S9_softmax_ablation/configs/S9_control_s5_retrain.yaml
```

## Directory Structure

- `configs/` - YAML config files
- `src/` - Source code
- `checkpoints/` - Model checkpoints
- `logs/` - Training logs
- `predictions/` - Per-sample Top-K predictions
- `results/` - Metrics, analysis, comparisons
- `figures/` - Visualization outputs
- `reports/` - Final ablation report
