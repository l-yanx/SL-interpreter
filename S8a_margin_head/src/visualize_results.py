"""
S8a: Visualizations — 8 figures comparing heads against S5 original.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def set_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    })


def fig1_topk_accuracy_comparison(comp_csv, output_path):
    df = pd.read_csv(comp_csv)
    splits = ["train", "val", "test"]
    heads = ["S5_original", "linear", "cosface", "arcface"]
    colors_t1 = {"S5_original": "#888888", "linear": "#3274A1", "cosface": "#E1812C", "arcface": "#C44E52"}
    colors_t2 = {"S5_original": "#AAAAAA", "linear": "#55A868", "cosface": "#8B5DAF", "arcface": "#E1812C"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for si, split in enumerate(splits):
        ax = axes[si]
        x = np.arange(len(heads))
        vals_top1 = [float(df[(df["head_type"] == h) & (df["split"] == split)]["top1_acc"].iloc[0]) for h in heads]
        vals_top5 = [float(df[(df["head_type"] == h) & (df["split"] == split)]["top5_acc"].iloc[0]) for h in heads]
        width = 0.35
        bars1 = ax.bar(x - width/2, vals_top1, width, label="Top-1", color=[colors_t1[h] for h in heads])
        bars5 = ax.bar(x + width/2, vals_top5, width, label="Top-5", color=[colors_t2[h] for h in heads], alpha=0.7)
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005, f"{bar.get_height():.3f}", ha="center", fontsize=6)
        ax.set_xticks(x)
        ax.set_xticklabels(["S5_orig", "Linear", "CosFace", "ArcFace"], fontsize=7, rotation=15)
        ax.set_title(split)
        ax.set_ylim(0.65, 1.02)
        if si == 0:
            ax.legend(fontsize=7)
    fig.suptitle("Top-1 / Top-5 Accuracy Comparison", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S8a] Saved: {output_path}")


def fig2_top1_gap_comparison(comp_csv, output_path):
    df = pd.read_csv(comp_csv)
    heads = ["S5_original", "linear", "cosface", "arcface"]

    train_val_gaps = []
    val_test_gaps = []
    for h in heads:
        t1 = float(df[(df["head_type"] == h) & (df["split"] == "train")]["top1_acc"].iloc[0])
        v1 = float(df[(df["head_type"] == h) & (df["split"] == "val")]["top1_acc"].iloc[0])
        ts1 = float(df[(df["head_type"] == h) & (df["split"] == "test")]["top1_acc"].iloc[0])
        train_val_gaps.append(t1 - v1)
        val_test_gaps.append(v1 - ts1)

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(heads))
    width = 0.3
    ax.bar(x - width/2, train_val_gaps, width, label="Train-Val Gap", color="#C44E52")
    ax.bar(x + width/2, val_test_gaps, width, label="Val-Test Gap", color="#3274A1")
    for i, (tv, vt) in enumerate(zip(train_val_gaps, val_test_gaps)):
        ax.text(i - width/2, tv + 0.002, f"{tv:.4f}", ha="center", fontsize=8)
        ax.text(i + width/2, vt + 0.002, f"{vt:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["S5_orig", "Linear", "CosFace", "ArcFace"], fontsize=8)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_ylabel("Top-1 Gap")
    ax.set_title("Top-1 Train-Val Gap vs Val-Test Gap")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S8a] Saved: {output_path}")


def fig3_test_rank_distribution_comparison(rank_csv, output_path):
    df = pd.read_csv(rank_csv)
    test_df = df[df["split"] == "test"]
    heads = ["S5_original", "linear", "cosface", "arcface"]
    available = [h for h in heads if h in test_df["head_type"].values]
    if "S5_original" not in available:
        available = [h for h in heads if h in test_df["head_type"].values]

    fig, axes = plt.subplots(1, len(available), figsize=(4*len(available), 4))
    if len(available) == 1:
        axes = [axes]
    buckets = ["1", "2", "3", "4", "5", ">5"]
    colors = ["#3274A1", "#55A868", "#C44E52", "#8B5DAF", "#E1812C", "#888888"]

    for ai, head in enumerate(available):
        ax = axes[ai]
        sub = test_df[test_df["head_type"] == head]
        ratios = [float(sub[sub["rank_bucket"] == b]["ratio"].iloc[0]) if len(sub[sub["rank_bucket"] == b]) > 0 else 0 for b in buckets]
        ax.bar(buckets, ratios, color=colors)
        ax.set_title(head)
        ax.set_ylabel("Ratio")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))

    fig.suptitle("Test Rank Distribution Comparison")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S8a] Saved: {output_path}")


def fig4_hard_pair_delta_comparison(hard_pair_csv, output_path):
    df = pd.read_csv(hard_pair_csv)
    top = df.head(20).sort_values("S5_original_count", ascending=True)
    heads = ["linear", "cosface", "arcface"]
    colors = ["#3274A1", "#E1812C", "#C44E52"]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(top)) * 4
    width = 1.0
    for hi, (head, color) in enumerate(zip(heads, colors)):
        deltas = [int(top[f"{head}_delta_vs_s5"].iloc[i]) for i in range(len(top))]
        ax.barh(y_pos + hi * width, deltas, width, label=head, color=color, alpha=0.8)

    labels = [f"{r.true_gloss}→{r.pred_gloss}" for _, r in top.iterrows()]
    ax.set_yticks(y_pos + width)
    ax.set_yticklabels(labels, fontsize=7)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("Delta vs S5 Original Count")
    ax.set_title("Hard Pair Confusion Count Delta (Top 20)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S8a] Saved: {output_path}")


def fig5_fig6_per_gloss_delta(per_gloss_csv, output_path, head_type):
    df = pd.read_csv(per_gloss_csv)
    df = df.sort_values(f"{head_type}_delta", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 14))
    colors = ["#3A923A" if v > 0 else "#C44E52" for v in df[f"{head_type}_delta"]]
    ax.barh(range(len(df)), df[f"{head_type}_delta"], color=colors, height=0.7)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["gloss_name"], fontsize=6)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("Top-1 Delta vs S5 Original")
    ax.set_title(f"{head_type.capitalize()}: Per-Gloss Top-1 Delta vs S5 Original")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S8a] Saved: {output_path}")


def fig7_logit_margin_distribution(predictions_dir, output_path):
    """Violin/box plot of logit margins for test Top-1 errors."""
    heads = ["linear", "cosface", "arcface"]
    all_margins = {}

    for ht in heads:
        df = pd.read_csv(os.path.join(predictions_dir, f"{ht}_test_predictions_topk.csv"))
        errors = df[df["top1_correct"] == 0]
        if len(errors) == 0:
            all_margins[ht] = []
            continue
        # Compute logit margin: we need the logits, but predictions only have probs and labels
        # We don't have logits directly in predictions; use prob margin as proxy
        # Actually compute from the logit margin summary
        pass

    # Instead compute from the predictions directly: we don't have logits stored
    # Use the logit margin summary CSV
    margin_csv = os.path.join(os.path.dirname(predictions_dir), "results", "logit_margin_summary.csv")
    if os.path.exists(margin_csv):
        margin_df = pd.read_csv(margin_csv)
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(margin_df))
        means = margin_df["logit_margin_pred_minus_true_mean"].values
        medians = margin_df["logit_margin_pred_minus_true_median"].values
        p25s = margin_df["p25"].values
        p75s = margin_df["p75"].values

        for i in range(len(margin_df)):
            ax.bar(i, means[i], 0.4, color=["#3274A1", "#E1812C", "#C44E52"][i % 3])
            ax.plot([i-0.2, i+0.2], [medians[i], medians[i]], 'k-', linewidth=2)
            ax.plot([i, i], [p25s[i], p75s[i]], 'k-', linewidth=1.5)

        ax.set_xticks(x)
        labels = [f"{r.head_type}\n(err={int(r.test_error_count)})" for _, r in margin_df.iterrows()]
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Logit Margin (pred - true)")
        ax.set_title("Test Error Logit Margin Distribution (bar=mean, line=median, whisker=p25-p75)")
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)
        print(f"[S8a] Saved: {output_path}")


def fig8_twtc_rank_distribution_comparison(rank_csv, output_path):
    df = pd.read_csv(rank_csv)
    twtc_df = df[df["split"] == "test_twtc"]
    heads_available = twtc_df["head_type"].unique()

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(4)  # rank 2,3,4,5
    width = 0.2

    for hi, head in enumerate(heads_available):
        sub = twtc_df[twtc_df["head_type"] == head]
        ratios = [float(sub[sub["rank_bucket"] == str(r)]["ratio"].iloc[0]) if len(sub[sub["rank_bucket"] == str(r)]) > 0 else 0 for r in [2, 3, 4, 5]]
        ax.bar(x + (hi - 1.5) * width, ratios, width, label=head)

    ax.set_xticks(x)
    ax.set_xticklabels(["rank=2", "rank=3", "rank=4", "rank=5"])
    ax.set_ylabel("Ratio")
    ax.set_title("Top-1 Wrong but Top-5 Correct: Rank Distribution")
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S8a] Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="S8a_margin_head/results")
    parser.add_argument("--predictions_dir", type=str, default="S8a_margin_head/predictions")
    parser.add_argument("--figures_dir", type=str, default="S8a_margin_head/figures")
    args = parser.parse_args()

    set_style()
    os.makedirs(args.figures_dir, exist_ok=True)

    comp_csv = os.path.join(args.results_dir, "topk_summary_comparison.csv")
    rank_csv = os.path.join(args.results_dir, "rank_distribution_comparison.csv")
    hp_csv = os.path.join(args.results_dir, "hard_pair_comparison.csv")
    pg_csv = os.path.join(args.results_dir, "per_gloss_comparison.csv")

    fig1_topk_accuracy_comparison(comp_csv, os.path.join(args.figures_dir, "topk_accuracy_comparison.png"))
    fig2_top1_gap_comparison(comp_csv, os.path.join(args.figures_dir, "top1_gap_comparison.png"))

    if os.path.exists(rank_csv):
        fig3_test_rank_distribution_comparison(rank_csv, os.path.join(args.figures_dir, "test_rank_distribution_comparison.png"))
        fig8_twtc_rank_distribution_comparison(rank_csv, os.path.join(args.figures_dir, "top1_wrong_top5_correct_rank_distribution_comparison.png"))
    else:
        print("[S8a] rank_distribution_comparison.csv not found, skipping rank figs")

    if os.path.exists(hp_csv):
        fig4_hard_pair_delta_comparison(hp_csv, os.path.join(args.figures_dir, "hard_pair_delta_comparison_top20.png"))
    else:
        print("[S8a] hard_pair_comparison.csv not found, skipping hard pair fig")

    if os.path.exists(pg_csv):
        fig5_fig6_per_gloss_delta(pg_csv, os.path.join(args.figures_dir, "per_gloss_top1_delta_cosface.png"), "cosface")
        fig5_fig6_per_gloss_delta(pg_csv, os.path.join(args.figures_dir, "per_gloss_top1_delta_arcface.png"), "arcface")
    else:
        print("[S8a] per_gloss_comparison.csv not found, skipping per-gloss figs")

    fig7_logit_margin_distribution(args.predictions_dir, os.path.join(args.figures_dir, "logit_margin_distribution_comparison.png"))
    print("[S8a] All figures generated.")


if __name__ == "__main__":
    main()
