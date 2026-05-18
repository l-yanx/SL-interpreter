# S7 Hard Pair Analysis

Hard pair and ranking analysis based on S6 Top-k results and S5 embeddings.

## Objective

Diagnose why S5 Top-1 ranking fails even when correct gloss is in Top-5 (77.4% of test errors). Analyze hard pairs, embedding distances, error margins, and bidirectionality to determine whether margin/ranking optimization or data quality fixes are most appropriate.

## Directory

```
S7_hard_pair_analysis/
  README.md
  configs/
    S7_hard_pair_analysis.yaml
  src/
    extract_embeddings.py
    analyze_rank_distribution.py
    analyze_hard_pairs.py
    analyze_embedding_distance.py
    visualize_hard_pairs.py
    utils.py
  embeddings/
    train_final_embedding.npz
    val_final_embedding.npz
    test_final_embedding.npz
  results/
    rank_bucket_summary.csv
    top1_wrong_top5_correct_rank_distribution.csv
    hard_pair_list.csv
    hard_pair_bidirectional_analysis.csv
    train_class_centers.npz
    class_center_distance_matrix.csv
    class_center_nearest_neighbors.csv
    hard_pair_center_distance.csv
    test_error_sample_center_distance.csv
    top10_hard_pair_samples.csv
    hard_pair_split_comparison.csv
    error_concentration_by_gloss.csv
  figures/
    rank_bucket_distribution_by_split.png
    top1_wrong_top5_correct_rank_distribution.png
    hard_pair_confusion_count_top20.png
    hard_pair_bidirectional_heatmap.png
    class_center_distance_heatmap_top_hard_glosses.png
    hard_pair_center_distance_vs_confusion_count.png
    error_sample_margin_distribution.png
    hard_pair_embedding_pca_top_pairs.png
  reports/
    S7_hard_pair_analysis_report.md
```

## Usage

```bash
python -m S7_hard_pair_analysis.src.extract_embeddings
python -m S7_hard_pair_analysis.src.analyze_rank_distribution
python -m S7_hard_pair_analysis.src.analyze_hard_pairs
python -m S7_hard_pair_analysis.src.analyze_embedding_distance
python -m S7_hard_pair_analysis.src.visualize_hard_pairs
```

## Model

- S5_channel_attn_grl best checkpoint (epoch 16)
- Model frozen, eval mode only
- No training, no parameter updates
