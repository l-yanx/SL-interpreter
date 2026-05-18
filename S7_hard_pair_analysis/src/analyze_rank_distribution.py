"""
S7: Rank distribution analysis — bucket ranks into 1/2/3/4/5/>5.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import argparse
import numpy as np
import pandas as pd


def compute_rank_buckets(df, split_name):
    ranks = df["rank_of_true_gloss"].values
    total = len(ranks)
    buckets = {}
    for r in [1, 2, 3, 4, 5]:
        buckets[r] = int((ranks == r).sum())
    buckets[">5"] = int((ranks > 5).sum())

    rows = []
    for bucket_label in [1, 2, 3, 4, 5, ">5"]:
        count = buckets[bucket_label]
        rows.append({
            "split": split_name,
            "rank_bucket": str(bucket_label),
            "count": count,
            "ratio": round(count / total, 6) if total > 0 else 0.0,
        })
    return rows


def compute_top1_wrong_top5_correct_rank_dist(df, split_name):
    subset = df[(df["top1_correct"] == 0) & (df["top5_correct"] == 1)]
    ranks = subset["rank_of_true_gloss"].values
    total = len(subset)
    rows = []
    for r in [2, 3, 4, 5]:
        count = int((ranks == r).sum())
        rows.append({
            "split": split_name,
            "rank": r,
            "count": count,
            "ratio": round(count / total, 6) if total > 0 else 0.0,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_dir", type=str, default="S6_topk_analysis/predictions")
    parser.add_argument("--results_dir", type=str, default="S7_hard_pair_analysis/results")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    all_buckets = []
    all_rank_dist = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(os.path.join(args.predictions_dir, f"{split}_predictions_topk.csv"))
        all_buckets.extend(compute_rank_buckets(df, split))
        all_rank_dist.extend(compute_top1_wrong_top5_correct_rank_dist(df, split))

    # Save rank bucket summary
    bucket_df = pd.DataFrame(all_buckets)
    bucket_path = os.path.join(args.results_dir, "rank_bucket_summary.csv")
    bucket_df.to_csv(bucket_path, index=False)
    print(f"[S7] Saved: {bucket_path}")

    # Save top1 wrong top5 correct rank distribution
    rank_dist_df = pd.DataFrame(all_rank_dist)
    rank_dist_path = os.path.join(args.results_dir, "top1_wrong_top5_correct_rank_distribution.csv")
    rank_dist_df.to_csv(rank_dist_path, index=False)
    print(f"[S7] Saved: {rank_dist_path}")

    # Print summary
    print("[S7] Rank bucket summary:")
    for split in ["train", "val", "test"]:
        sdf = bucket_df[bucket_df["split"] == split]
        line = f"  {split}: " + ", ".join(f"r={r['rank_bucket']}:{r['count']}({r['ratio']:.4f})"
                                          for _, r in sdf.iterrows())
        print(line)

    print("[S7] Top-1 wrong but Top-5 correct rank distribution:")
    for split in ["train", "val", "test"]:
        sdf = rank_dist_df[rank_dist_df["split"] == split]
        if len(sdf) > 0:
            line = f"  {split}: " + ", ".join(f"r={int(r['rank'])}:{r['count']}({r['ratio']:.4f})"
                                              for _, r in sdf.iterrows())
            print(line)


if __name__ == "__main__":
    main()
