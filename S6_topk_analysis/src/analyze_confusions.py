"""
S6 confusion pair analysis and error sample export.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import json
import argparse
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_dir", type=str, default="S6_topk_analysis/predictions")
    parser.add_argument("--results_dir", type=str, default="S6_topk_analysis/results")
    args = parser.parse_args()

    test_df = pd.read_csv(os.path.join(args.predictions_dir, "test_predictions_topk.csv"))

    # --- Confusion pairs: true_gloss -> top1_pred_gloss (only top1 errors) ---
    errors_df = test_df[test_df["top1_correct"] == 0].copy()
    pair_counts = errors_df.groupby(["gloss_name", "top1_pred_gloss"]).size().reset_index(name="count")
    pair_counts = pair_counts.sort_values("count", ascending=False)

    # Per true_gloss total samples
    gloss_totals = test_df.groupby("gloss_name").size().to_dict()

    rows = []
    for _, row in pair_counts.iterrows():
        true_gloss = row["gloss_name"]
        pred_gloss = row["top1_pred_gloss"]
        count = int(row["count"])
        true_gloss_total = gloss_totals.get(true_gloss, 0)

        # For these specific samples, compute top5_contains_true_ratio
        pair_samples = errors_df[(errors_df["gloss_name"] == true_gloss) & (errors_df["top1_pred_gloss"] == pred_gloss)]
        top5_contains_true_count = int(pair_samples["top5_correct"].sum())
        top5_contains_true_ratio = top5_contains_true_count / len(pair_samples) if len(pair_samples) > 0 else 0.0
        mean_true_rank = float(pair_samples["rank_of_true_gloss"].mean())
        median_true_rank = float(pair_samples["rank_of_true_gloss"].median())
        pred_rate = count / true_gloss_total if true_gloss_total > 0 else 0.0

        rows.append({
            "true_gloss": true_gloss,
            "pred_gloss": pred_gloss,
            "count": count,
            "true_gloss_total": true_gloss_total,
            "pred_rate_within_true": round(pred_rate, 6),
            "top5_contains_true_count": top5_contains_true_count,
            "top5_contains_true_ratio": round(top5_contains_true_ratio, 6),
            "mean_true_rank": round(mean_true_rank, 2),
            "median_true_rank": round(median_true_rank, 2),
        })

    confusion_df = pd.DataFrame(rows)
    confusion_csv = os.path.join(args.results_dir, "test_top1_confusion_pairs.csv")
    confusion_df.to_csv(confusion_csv, index=False)
    print(f"[S6] Saved confusion pairs: {confusion_csv} ({len(confusion_df)} pairs)")

    # Top 20
    top20 = confusion_df.head(20)
    top20_csv = os.path.join(args.results_dir, "test_top_confusion_pairs_top20.csv")
    top20.to_csv(top20_csv, index=False)
    print(f"[S6] Saved top 20 confusion pairs: {top20_csv}")

    # --- Top-1 wrong but Top-5 correct samples ---
    top1_wrong_top5_correct = test_df[test_df["is_top1_wrong_top5_correct"] == 1].copy()
    subset_cols = ["sample_id", "participant_id", "gloss_name", "top1_pred_gloss", "top1_prob",
                   "top5_pred_glosses", "top5_probs", "rank_of_true_gloss", "npz_path"]
    available_cols = [c for c in subset_cols if c in top1_wrong_top5_correct.columns]
    top1_wrong_top5_correct[available_cols].to_csv(
        os.path.join(args.results_dir, "test_top1_wrong_top5_correct_samples.csv"), index=False)
    print(f"[S6] Saved top1_wrong_top5_correct samples: {len(top1_wrong_top5_correct)}")

    # --- Top-5 still wrong samples ---
    top5_wrong = test_df[test_df["top5_correct"] == 0].copy()
    top5_wrong[available_cols].to_csv(
        os.path.join(args.results_dir, "test_top5_wrong_samples.csv"), index=False)
    print(f"[S6] Saved top5_wrong samples: {len(top5_wrong)}")


if __name__ == "__main__":
    main()
