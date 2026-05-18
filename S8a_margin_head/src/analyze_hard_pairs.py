"""
S8a: Compare hard pair confusion counts across S5_original / Linear / CosFace / ArcFace.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import argparse
import numpy as np
import pandas as pd


def count_pair_errors(pred_df, true_gloss, pred_gloss):
    subset = pred_df[(pred_df["top1_correct"] == 0) &
                     (pred_df["gloss_name"] == true_gloss) &
                     (pred_df["top1_pred_gloss"] == pred_gloss)]
    cnt = len(subset)
    top5_contains = int(subset["top5_correct"].sum()) if cnt > 0 else 0
    ratio = top5_contains / cnt if cnt > 0 else 0.0
    return cnt, ratio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_dir", type=str, default="S8a_margin_head/predictions")
    parser.add_argument("--results_dir", type=str, default="S8a_margin_head/results")
    parser.add_argument("--s7_hard_pairs", type=str, default="S7_hard_pair_analysis/results/hard_pair_list.csv")
    parser.add_argument("--s6_predictions_dir", type=str, default="S6_topk_analysis/predictions")
    args = parser.parse_args()

    hp_list = pd.read_csv(args.s7_hard_pairs)

    # Load S5 original test predictions (from S6)
    s5_test = pd.read_csv(os.path.join(args.s6_predictions_dir, "test_predictions_topk.csv"))

    head_types = ["linear", "cosface", "arcface"]
    head_preds = {}
    for ht in head_types:
        head_preds[ht] = pd.read_csv(os.path.join(args.predictions_dir, f"{ht}_test_predictions_topk.csv"))

    rows = []
    for _, hp in hp_list.iterrows():
        true_g = hp["true_gloss"]
        pred_g = hp["pred_gloss"]

        s5_cnt, s5_ratio = count_pair_errors(s5_test, true_g, pred_g)
        row = {
            "true_gloss": true_g,
            "pred_gloss": pred_g,
            "S5_original_count": s5_cnt,
            "S5_original_top5_contains_true_ratio": s5_ratio,
        }
        for ht in head_types:
            cnt, ratio = count_pair_errors(head_preds[ht], true_g, pred_g)
            row[f"{ht}_head_count"] = cnt
            row[f"{ht}_top5_contains_true_ratio"] = ratio
            row[f"{ht}_delta_vs_s5"] = cnt - s5_cnt

        rows.append(row)

    comp_df = pd.DataFrame(rows)
    comp_df = comp_df.sort_values("S5_original_count", ascending=False)
    comp_csv = os.path.join(args.results_dir, "hard_pair_comparison.csv")
    comp_df.to_csv(comp_csv, index=False)
    print(f"[S8a] Saved hard_pair_comparison.csv: {len(comp_df)} pairs")

    # Print top hard pairs with deltas
    print("\n[S8a] Hard pair deltas (vs S5_original):")
    for _, row in comp_df.head(20).iterrows():
        deltas = " | ".join(f"{ht}:{row[f'{ht}_delta_vs_s5']:+d}" for ht in head_types)
        print(f"  {row['true_gloss']:12s} -> {row['pred_gloss']:12s}  S5={row['S5_original_count']:2d}  {deltas}")


if __name__ == "__main__":
    main()
