"""
S6 per-gloss Top-k analysis: compute Top-k metrics for each gloss.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import json
import argparse
import numpy as np
import pandas as pd


def compute_per_gloss_metrics(df, idx_to_label, split_name):
    """Compute per-gloss Top-k metrics from predictions DataFrame."""
    glosses = sorted(df["gloss_name"].unique())
    rows = []
    for gloss in glosses:
        gloss_df = df[df["gloss_name"] == gloss]
        n = len(gloss_df)
        if n == 0:
            continue
        gloss_label = int(gloss_df["gloss_label"].iloc[0])
        top1_acc = float(gloss_df["top1_correct"].mean())
        top3_acc = float(gloss_df["top3_correct"].mean())
        top5_acc = float(gloss_df["top5_correct"].mean())
        top5_minus_top1 = top5_acc - top1_acc
        top1_error_count = int((1 - gloss_df["top1_correct"]).sum())
        top1_wrong_top5_correct_count = int(gloss_df["is_top1_wrong_top5_correct"].sum())
        top1_wrong_top5_ratio = top1_wrong_top5_correct_count / top1_error_count if top1_error_count > 0 else 0.0
        mean_rank = float(gloss_df["rank_of_true_gloss"].mean())
        median_rank = float(gloss_df["rank_of_true_gloss"].median())

        rows.append({
            "gloss_name": gloss,
            "gloss_label": gloss_label,
            "split": split_name,
            "num_samples": n,
            "top1_acc": round(top1_acc, 6),
            "top3_acc": round(top3_acc, 6),
            "top5_acc": round(top5_acc, 6),
            "top5_minus_top1": round(top5_minus_top1, 6),
            "top1_error_count": top1_error_count,
            "top1_wrong_top5_correct_count": top1_wrong_top5_correct_count,
            "top1_wrong_top5_correct_ratio_among_errors": round(top1_wrong_top5_ratio, 6),
            "mean_true_rank": round(mean_rank, 2),
            "median_true_rank": round(median_rank, 2),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_dir", type=str, default="S6_topk_analysis/predictions")
    parser.add_argument("--results_dir", type=str, default="S6_topk_analysis/results")
    args = parser.parse_args()

    # Load predictions
    train_df = pd.read_csv(os.path.join(args.predictions_dir, "train_predictions_topk.csv"))
    val_df = pd.read_csv(os.path.join(args.predictions_dir, "val_predictions_topk.csv"))
    test_df = pd.read_csv(os.path.join(args.predictions_dir, "test_predictions_topk.csv"))

    # Compute per-gloss metrics for test split
    test_per_gloss = compute_per_gloss_metrics(test_df, None, "test")

    # Also compute for train/val for completeness
    train_per_gloss = compute_per_gloss_metrics(train_df, None, "train")
    val_per_gloss = compute_per_gloss_metrics(val_df, None, "val")

    # Combine all splits
    all_per_gloss = pd.concat([train_per_gloss, val_per_gloss, test_per_gloss], ignore_index=True)
    csv_path = os.path.join(args.results_dir, "per_gloss_topk_metrics.csv")
    all_per_gloss.to_csv(csv_path, index=False)
    print(f"[S6] Saved per-gloss metrics: {csv_path} ({len(all_per_gloss)} rows)")

    # Test-only analysis
    test_only = test_per_gloss.copy()

    # per_gloss_lowest_top1: sorted by test top1_acc ascending
    lowest_top1 = test_only.sort_values("top1_acc", ascending=True)
    lowest_top1.to_csv(os.path.join(args.results_dir, "per_gloss_lowest_top1.csv"), index=False)
    print(f"[S6] Saved per_gloss_lowest_top1.csv ({len(lowest_top1)} glosses)")

    # per_gloss_highest_top5_minus_top1: sorted by test top5_minus_top1 descending
    highest_top5_minus_top1 = test_only.sort_values("top5_minus_top1", ascending=False)
    highest_top5_minus_top1.to_csv(os.path.join(args.results_dir, "per_gloss_highest_top5_minus_top1.csv"), index=False)
    print(f"[S6] Saved per_gloss_highest_top5_minus_top1.csv ({len(highest_top5_minus_top1)} glosses)")

    # per_gloss_top1_low_top5_high: test top1 < global test_top1 and test top5 > global test_top5
    global_test_top1 = float(test_df["top1_correct"].mean())
    global_test_top5 = float(test_df["top5_correct"].mean())
    top1_low_top5_high = test_only[(test_only["top1_acc"] < global_test_top1) & (test_only["top5_acc"] > global_test_top5)]
    top1_low_top5_high = top1_low_top5_high.sort_values("top5_minus_top1", ascending=False)
    top1_low_top5_high.to_csv(os.path.join(args.results_dir, "per_gloss_top1_low_top5_high.csv"), index=False)
    print(f"[S6] Saved per_gloss_top1_low_top5_high.csv ({len(top1_low_top5_high)} glosses), "
          f"global test_top1={global_test_top1:.4f}, global test_top5={global_test_top5:.4f}")


if __name__ == "__main__":
    main()
