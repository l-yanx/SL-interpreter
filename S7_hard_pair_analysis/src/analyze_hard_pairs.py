"""
S7: Hard pair definition, bidirectional analysis, split comparison, error concentration.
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
    parser.add_argument("--results_dir", type=str, default="S7_hard_pair_analysis/results")
    parser.add_argument("--s6_results_dir", type=str, default="S6_topk_analysis/results")
    parser.add_argument("--embeddings_dir", type=str, default="S7_hard_pair_analysis/embeddings")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    # Load S6 data
    confusion_df = pd.read_csv(os.path.join(args.s6_results_dir, "test_top1_confusion_pairs.csv"))
    top20_cp = pd.read_csv(os.path.join(args.s6_results_dir, "test_top_confusion_pairs_top20.csv"))
    test_pred = pd.read_csv(os.path.join(args.predictions_dir, "test_predictions_topk.csv"))
    train_pred = pd.read_csv(os.path.join(args.predictions_dir, "train_predictions_topk.csv"))
    val_pred = pd.read_csv(os.path.join(args.predictions_dir, "val_predictions_topk.csv"))

    # --- Hard pair sources ---
    pairs_from_confusion = set()
    pair_info = {}

    # Source 1: top 20 from S6 confusion pairs
    for _, row in confusion_df.head(20).iterrows():
        pair = (row["true_gloss"], row["pred_gloss"])
        pairs_from_confusion.add(pair)
        pair_info[pair] = {
            "count": int(row["count"]),
            "top5_contains_true_ratio": float(row["top5_contains_true_ratio"]),
            "mean_true_rank": float(row["mean_true_rank"]),
            "median_true_rank": float(row["median_true_rank"]),
            "source": set(["top20"]),
        }

    # Source 2: count >= 5 from confusion pairs
    for _, row in confusion_df.iterrows():
        if int(row["count"]) >= 5:
            pair = (row["true_gloss"], row["pred_gloss"])
            pairs_from_confusion.add(pair)
            if pair not in pair_info:
                pair_info[pair] = {
                    "count": int(row["count"]),
                    "top5_contains_true_ratio": float(row["top5_contains_true_ratio"]),
                    "mean_true_rank": float(row["mean_true_rank"]),
                    "median_true_rank": float(row["median_true_rank"]),
                    "source": set(["count_ge_5"]),
                }
            else:
                pair_info[pair]["source"].add("count_ge_5")

    # Source 3 & 4: Top-1 wrong Top-5 correct samples
    tw_tc = test_pred[(test_pred["top1_correct"] == 0) & (test_pred["top5_correct"] == 1)]
    tw_tc_pairs = tw_tc.groupby(["gloss_name", "top1_pred_gloss"]).size().reset_index(name="count")
    tw_tc_pairs = tw_tc_pairs.sort_values("count", ascending=False)

    for _, row in tw_tc_pairs.head(20).iterrows():
        pair = (row["gloss_name"], row["top1_pred_gloss"])
        pairs_from_confusion.add(pair)
        if pair not in pair_info:
            pair_info[pair] = {
                "count": int(row["count"]),
                "top5_contains_true_ratio": 1.0,
                "mean_true_rank": 0.0,
                "median_true_rank": 0.0,
                "source": set(["top1_wrong_top5_correct_top20"]),
            }
        else:
            pair_info[pair]["source"].add("top1_wrong_top5_correct_top20")

    for _, row in tw_tc_pairs.iterrows():
        if int(row["count"]) >= 3:
            pair = (row["gloss_name"], row["top1_pred_gloss"])
            pairs_from_confusion.add(pair)
            if pair not in pair_info:
                pair_info[pair] = {
                    "count": int(row["count"]),
                    "top5_contains_true_ratio": 1.0,
                    "mean_true_rank": 0.0,
                    "median_true_rank": 0.0,
                    "source": set(["top1_wrong_top5_correct_count_ge_3"]),
                }
            else:
                pair_info[pair]["source"].add("top1_wrong_top5_correct_count_ge_3")

    # Fill missing mean/median rank for pairs only from top1_wrong_top5_correct stats
    for pair, info in pair_info.items():
        if info["mean_true_rank"] == 0.0 and info["median_true_rank"] == 0.0:
            subset = tw_tc[(tw_tc["gloss_name"] == pair[0]) & (tw_tc["top1_pred_gloss"] == pair[1])]
            if len(subset) > 0:
                info["mean_true_rank"] = round(float(subset["rank_of_true_gloss"].mean()), 2)
                info["median_true_rank"] = round(float(subset["rank_of_true_gloss"].median()), 2)
            # Also use confusion_df data if available
            conf_sub = confusion_df[(confusion_df["true_gloss"] == pair[0]) & (confusion_df["pred_gloss"] == pair[1])]
            if len(conf_sub) > 0:
                info["mean_true_rank"] = float(conf_sub["mean_true_rank"].iloc[0])
                info["median_true_rank"] = float(conf_sub["median_true_rank"].iloc[0])
                info["top5_contains_true_ratio"] = float(conf_sub["top5_contains_true_ratio"].iloc[0])

    # Write hard_pair_list.csv
    hard_pair_rows = []
    for (true_g, pred_g), info in sorted(pair_info.items(), key=lambda x: -x[1]["count"]):
        is_top20 = "top20" in info["source"]
        is_count_ge_5 = "count_ge_5" in info["source"]
        source_str = ";".join(sorted(info["source"]))
        hard_pair_rows.append({
            "true_gloss": true_g,
            "pred_gloss": pred_g,
            "count": info["count"],
            "source": source_str,
            "is_top20": int(is_top20),
            "is_count_ge_5": int(is_count_ge_5),
            "top5_contains_true_ratio": round(info["top5_contains_true_ratio"], 6),
            "mean_true_rank": info["mean_true_rank"],
            "median_true_rank": info["median_true_rank"],
        })

    hard_pair_df = pd.DataFrame(hard_pair_rows)
    hp_csv = os.path.join(args.results_dir, "hard_pair_list.csv")
    hard_pair_df.to_csv(hp_csv, index=False)
    print(f"[S7] Saved: {hp_csv} ({len(hard_pair_df)} pairs)")

    # --- Bidirectional analysis ---
    bidirectional_rows = []
    seen_unordered = set()
    for _, row in hard_pair_df.iterrows():
        a, b = row["true_gloss"], row["pred_gloss"]
        key = tuple(sorted([a, b]))
        if key in seen_unordered:
            continue
        seen_unordered.add(key)

        a_to_b = int(row["count"]) if a == row["true_gloss"] else 0
        # Look for reverse
        rev = hard_pair_df[(hard_pair_df["true_gloss"] == b) & (hard_pair_df["pred_gloss"] == a)]
        b_to_a = int(rev["count"].iloc[0]) if len(rev) > 0 else 0

        total = a_to_b + b_to_a
        if total == 0:
            continue
        dir_ratio = round(max(a_to_b, b_to_a) / total, 4) if total > 0 else 1.0
        is_bidir = a_to_b > 0 and b_to_a > 0

        bidirectional_rows.append({
            "gloss_a": key[0],
            "gloss_b": key[1],
            "a_to_b_count": a_to_b if a == key[0] else b_to_a,
            "b_to_a_count": b_to_a if a == key[0] else a_to_b,
            "total_pair_confusion": total,
            "directionality_ratio": dir_ratio,
            "is_bidirectional": int(is_bidir),
        })

    bidir_df = pd.DataFrame(bidirectional_rows)
    bidir_df = bidir_df.sort_values("total_pair_confusion", ascending=False)
    bidir_csv = os.path.join(args.results_dir, "hard_pair_bidirectional_analysis.csv")
    bidir_df.to_csv(bidir_csv, index=False)
    print(f"[S7] Saved: {bidir_csv} ({len(bidir_df)} unordered pairs, "
          f"{int(bidir_df['is_bidirectional'].sum())} bidirectional)")

    # --- Split comparison ---
    split_comparison_rows = []
    for split_name, pred_df in [("train", train_pred), ("val", val_pred), ("test", test_pred)]:
        for _, hp_row in hard_pair_df.iterrows():
            true_g = hp_row["true_gloss"]
            pred_g = hp_row["pred_gloss"]
            pair_errors = pred_df[(pred_df["gloss_name"] == true_g) & (pred_df["top1_correct"] == 0)]
            subset = pair_errors[pair_errors["top1_pred_gloss"] == pred_g]
            cnt = len(subset)
            if cnt == 0:
                continue
            true_g_total = int((pred_df["gloss_name"] == true_g).sum())
            pred_rate = cnt / true_g_total if true_g_total > 0 else 0.0
            top5_contains = int(subset["top5_correct"].sum())
            top5_ratio = top5_contains / cnt if cnt > 0 else 0.0
            mean_rank = float(subset["rank_of_true_gloss"].mean())
            median_rank = float(subset["rank_of_true_gloss"].median())

            split_comparison_rows.append({
                "split": split_name,
                "true_gloss": true_g,
                "pred_gloss": pred_g,
                "count": cnt,
                "true_gloss_total": true_g_total,
                "pred_rate_within_true": round(pred_rate, 6),
                "top5_contains_true_count": top5_contains,
                "top5_contains_true_ratio": round(top5_ratio, 6),
                "mean_true_rank": round(mean_rank, 2),
                "median_true_rank": round(median_rank, 2),
            })

    split_comp_df = pd.DataFrame(split_comparison_rows)
    split_comp_csv = os.path.join(args.results_dir, "hard_pair_split_comparison.csv")
    split_comp_df.to_csv(split_comp_csv, index=False)
    print(f"[S7] Saved: {split_comp_csv} ({len(split_comp_df)} rows)")

    # --- Error concentration by gloss (test split) ---
    test_errors = test_pred[test_pred["top1_correct"] == 0]
    total_test_errors = len(test_errors)

    concentration_rows = []
    cum_share = 0.0
    error_counts = test_pred.groupby("gloss_name").apply(
        lambda g: pd.Series({
            "num_test_samples": len(g),
            "top1_error_count": int((g["top1_correct"] == 0).sum()),
            "top5_wrong_count": int((g["top5_correct"] == 0).sum()),
            "top1_wrong_top5_correct_count": int(g["is_top1_wrong_top5_correct"].sum()),
        })
    ).reset_index()
    error_counts = error_counts.sort_values("top1_error_count", ascending=False)

    for _, row in error_counts.iterrows():
        error_ratio = row["top1_error_count"] / row["num_test_samples"] if row["num_test_samples"] > 0 else 0.0
        tw_ratio = row["top5_wrong_count"] / row["num_test_samples"] if row["num_test_samples"] > 0 else 0.0
        error_share = row["top1_error_count"] / total_test_errors if total_test_errors > 0 else 0.0
        cum_share += error_share
        concentration_rows.append({
            "gloss_name": row["gloss_name"],
            "num_test_samples": int(row["num_test_samples"]),
            "top1_error_count": int(row["top1_error_count"]),
            "top1_error_ratio_within_gloss": round(error_ratio, 6),
            "top5_wrong_count": int(row["top5_wrong_count"]),
            "top5_wrong_ratio_within_gloss": round(tw_ratio, 6),
            "top1_wrong_top5_correct_count": int(row["top1_wrong_top5_correct_count"]),
            "top1_error_share_among_all_errors": round(error_share, 6),
            "cumulative_top1_error_share": round(cum_share, 6),
        })

    conc_df = pd.DataFrame(concentration_rows)
    conc_csv = os.path.join(args.results_dir, "error_concentration_by_gloss.csv")
    conc_df.to_csv(conc_csv, index=False)
    print(f"[S7] Saved: {conc_csv} ({len(conc_df)} glosses)")
    print(f"[S7] Error concentration: top 5 glosses account for "
          f"{conc_df['top1_error_share_among_all_errors'].head(5).sum():.2%} of all Top-1 errors")
    print(f"[S7] Error concentration: top 10 glosses account for "
          f"{conc_df['top1_error_share_among_all_errors'].head(10).sum():.2%} of all Top-1 errors")


if __name__ == "__main__":
    main()
