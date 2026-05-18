# S6 Top-k Analysis

Top-k overfitting and candidate ranking diagnostics on S5 best checkpoint.

## Objective

Analyze whether S5 errors come from representation failures (correct gloss not in Top-5) or ranking failures (correct gloss in Top-5 but not Top-1).

## Directory

```
S6_topk_analysis/
  README.md
  configs/
    S6_topk_analysis.yaml
  src/
    evaluate_topk.py
    analyze_per_gloss.py
    analyze_confusions.py
    visualize_topk.py
    utils.py
  predictions/
    train_predictions_topk.csv
    val_predictions_topk.csv
    test_predictions_topk.csv
  results/
    topk_summary_metrics.json
    topk_summary_metrics.csv
    per_gloss_topk_metrics.csv
    per_gloss_lowest_top1.csv
    per_gloss_highest_top5_minus_top1.csv
    per_gloss_top1_low_top5_high.csv
    test_top1_confusion_pairs.csv
    test_top_confusion_pairs_top20.csv
    test_top1_wrong_top5_correct_samples.csv
    test_top5_wrong_samples.csv
  figures/
    topk_accuracy_by_split.png
    topk_gap_comparison.png
    top5_minus_top1_by_split.png
    per_gloss_test_top1_acc_bar.png
    per_gloss_test_top5_minus_top1_bar.png
    test_confusion_pairs_top20.png
    test_true_rank_distribution.png
    top1_wrong_top5_correct_ratio_by_gloss.png
  reports/
    S6_topk_analysis_report.md
```

## Usage

```bash
# Full pipeline
python -m S6_topk_analysis.src.evaluate_topk
python -m S6_topk_analysis.src.analyze_per_gloss
python -m S6_topk_analysis.src.analyze_confusions
python -m S6_topk_analysis.src.visualize_topk
```

## Model

- S5_channel_attn_grl best checkpoint (epoch 16)
- Model frozen, eval mode only
- No training, no parameter updates
