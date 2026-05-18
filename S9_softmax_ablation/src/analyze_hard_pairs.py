"""
Analyze hard pairs across all S9 experiments.
Compares confusion counts against S5/S7 hard pair baselines.
"""
import os
import sys
import csv
import argparse
import numpy as np
import pandas as pd


def load_hard_pairs(s7_hard_pair_path):
    """Load S7 hard pair list."""
    if not os.path.exists(s7_hard_pair_path):
        print(f"[WARN] S7 hard pair list not found: {s7_hard_pair_path}")
        return None
    return pd.read_csv(s7_hard_pair_path)


def count_confusions(predictions_path, hard_pairs):
    """Count how many times each hard pair appears as a confusion in predictions."""
    if not os.path.exists(predictions_path):
        return {}
    pred_df = pd.read_csv(predictions_path)
    counts = {}
    for _, row in hard_pairs.iterrows():
        true_gloss = row.get("true_gloss", row.get("gloss_a", ""))
        pred_gloss = row.get("pred_gloss", row.get("gloss_b", ""))
        pair_key = f"{true_gloss}|{pred_gloss}"
        confused = pred_df[(pred_df["true_gloss"] == true_gloss) & (pred_df["pred_1_gloss"] == pred_gloss)]
        counts[pair_key] = len(confused)
    return counts


def compute_top5_contains_true(predictions_path, hard_pairs):
    """For each hard pair true gloss, compute ratio where true is in top-5."""
    if not os.path.exists(predictions_path):
        return {}
    pred_df = pd.read_csv(predictions_path)
    true_glosses = set(hard_pairs["true_gloss"].unique()) if "true_gloss" in hard_pairs.columns else set(hard_pairs["gloss_a"].unique())
    ratios = {}
    for gloss in true_glosses:
        subset = pred_df[pred_df["true_gloss"] == gloss]
        if len(subset) == 0:
            ratios[gloss] = 0.0
            continue
        in_top5 = (
            (subset["pred_1_gloss"] == gloss) |
            (subset["pred_2_gloss"] == gloss) |
            (subset["pred_3_gloss"] == gloss) |
            (subset["pred_4_gloss"] == gloss) |
            (subset["pred_5_gloss"] == gloss)
        ).mean()
        ratios[gloss] = in_top5
    return ratios


def compute_mean_true_rank(predictions_path, hard_pairs):
    """Compute mean rank of true class for hard pair glosses."""
    if not os.path.exists(predictions_path):
        return {}
    # We need full logits for rank, not just top-5 predictions
    # Fall back to using predictions CSV with top-5, approximate
    pred_df = pd.read_csv(predictions_path)
    true_glosses = set(hard_pairs["true_gloss"].unique()) if "true_gloss" in hard_pairs.columns else set(hard_pairs["gloss_a"].unique())
    ranks = {}
    for gloss in true_glosses:
        subset = pred_df[pred_df["true_gloss"] == gloss]
        if len(subset) == 0:
            ranks[gloss] = 6.0
            continue
        # Approximate: count how many are top-1, can't get exact rank from top-5 predictions
        top1 = (subset["pred_1_gloss"] == gloss).mean()
        ranks[gloss] = 1.0 + (1.0 - top1) * 3.0  # Rough approximation
    return ranks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_dir", type=str, default="S9_softmax_ablation/predictions")
    parser.add_argument("--output_dir", type=str, default="S9_softmax_ablation/results")
    parser.add_argument("--s7_hard_pairs", type=str, default="S7_hard_pair_analysis/results/hard_pair_list.csv")
    parser.add_argument("--s5_predictions", type=str, default=None)
    args = parser.parse_args()

    hard_pairs = load_hard_pairs(args.s7_hard_pairs)
    if hard_pairs is None:
        # Create empty comparison file
        empty_path = os.path.join(args.output_dir, "hard_pair_comparison.csv")
        pd.DataFrame().to_csv(empty_path, index=False)
        print(f"[analyze_hard_pairs] Empty file saved (no S7 hard pairs found)")
        return

    # Experiment names
    exp_names = [
        "S9_control_s5_retrain", "S9a_lambda_0.05", "S9b_lambda_0.2",
        "S9c_dropout_0.3", "S9d_dropout_0.4", "S9e_label_smoothing_0.05",
        "S9f_label_smoothing_0.1", "S9g_norm_softmax",
        "S9h_norm_softmax_label_smoothing_0.05", "S9i_dropout_0.3_label_smoothing_0.05",
        "S9j_weight_decay_5e-4",
    ]

    # Build comparison rows
    rows = []
    for _, hp_row in hard_pairs.iterrows():
        true_gloss = hp_row.get("true_gloss", hp_row.get("gloss_a", ""))
        pred_gloss = hp_row.get("pred_gloss", hp_row.get("gloss_b", ""))
        pair_key = f"{true_gloss}|{pred_gloss}"

        row = {
            "true_gloss": true_gloss,
            "pred_gloss": pred_gloss,
        }

        # S5 baseline counts (from S6 confusion data if available)
        s6_confusion_path = "S6_topk_analysis/results/test_top1_confusion_pairs.csv"
        s5_count = 0
        if os.path.exists(s6_confusion_path):
            s6_df = pd.read_csv(s6_confusion_path)
            if "true_gloss" in s6_df.columns and "pred_gloss" in s6_df.columns:
                match = s6_df[(s6_df["true_gloss"] == true_gloss) & (s6_df["pred_gloss"] == pred_gloss)]
                if len(match) > 0:
                    s5_count = match["count"].values[0] if "count" in match.columns else 0
        row["S5_count"] = s5_count

        # Each experiment
        for exp_name in exp_names:
            pred_path = os.path.join(args.predictions_dir, f"{exp_name}_test_predictions_topk.csv")
            if os.path.exists(pred_path):
                pred_df = pd.read_csv(pred_path)
                confused = pred_df[(pred_df["true_gloss"] == true_gloss) & (pred_df["pred_1_gloss"] == pred_gloss)]
                count = len(confused)
                row[f"{exp_name}_count"] = count
                row[f"{exp_name}_delta_vs_S5"] = count - s5_count
            else:
                row[f"{exp_name}_count"] = None
                row[f"{exp_name}_delta_vs_S5"] = None

        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.output_dir, "hard_pair_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"[analyze_hard_pairs] Hard pair comparison saved to {csv_path}")


if __name__ == "__main__":
    main()
