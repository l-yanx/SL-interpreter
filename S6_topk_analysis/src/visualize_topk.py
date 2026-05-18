"""
S6 Top-k visualizations: generate 8 required figures.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import json
import argparse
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


def fig1_topk_accuracy_by_split(summary_csv, output_path):
    """Bar chart: Top-1/Top-3/Top-5 accuracy for train/val/test."""
    df = pd.read_csv(summary_csv)
    splits = df["split"].tolist()
    x = np.arange(len(splits))
    width = 0.22

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width, df["top1_acc"], width, label="Top-1", color="#3274A1")
    bars3 = ax.bar(x, df["top3_acc"], width, label="Top-3", color="#E1812C")
    bars5 = ax.bar(x + width, df["top5_acc"], width, label="Top-5", color="#3A923A")

    for bars in [bars1, bars3, bars5]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., h + 0.005, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("Accuracy")
    ax.set_title("Top-1 / Top-3 / Top-5 Accuracy by Split")
    ax.legend(loc="lower right")
    ax.set_ylim(0.5, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S6] Saved: {output_path}")


def fig2_topk_gap_comparison(summary_json_path, output_path):
    """Bar chart: Top-1/Top-3/Top-5 train-val gap and val-test gap."""
    with open(summary_json_path) as f:
        data = json.load(f)
    gaps = data["gaps"]

    metrics = ["top1_acc", "top3_acc", "top5_acc"]
    labels = ["Top-1", "Top-3", "Top-5"]
    x = np.arange(len(labels))
    width = 0.3

    train_val_gaps = [gaps[m]["train_val_gap"] for m in metrics]
    val_test_gaps = [gaps[m]["val_test_gap"] for m in metrics]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars1 = ax.bar(x - width / 2, train_val_gaps, width, label="Train-Val Gap", color="#C44E52")
    bars2 = ax.bar(x + width / 2, val_test_gaps, width, label="Val-Test Gap", color="#55A868")

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.003 if h >= 0 else -0.003
            ax.text(bar.get_x() + bar.get_width() / 2., h + offset, f"{h:.3f}",
                    ha="center", va=va, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Gap")
    ax.set_title("Top-k Train-Val Gap vs Val-Test Gap")
    ax.legend()
    ax.axhline(y=0, color="black", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S6] Saved: {output_path}")


def fig3_top5_minus_top1_by_split(summary_csv, output_path):
    """Bar chart: Top5-Top1 difference for train/val/test."""
    df = pd.read_csv(summary_csv)
    splits = df["split"].tolist()
    diffs = df["top5_minus_top1"].tolist()

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#3274A1", "#E1812C", "#3A923A"]
    bars = ax.bar(splits, diffs, color=colors)
    for bar, d in zip(bars, diffs):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.002, f"{d:.4f}",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Top5 - Top1 Accuracy")
    ax.set_title("Top-5 Minus Top-1 Accuracy by Split")
    ax.set_ylim(0, max(diffs) * 1.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S6] Saved: {output_path}")


def fig4_per_gloss_test_top1_bar(per_gloss_csv, output_path):
    """Horizontal bar: test per-gloss Top-1 accuracy sorted ascending."""
    df = pd.read_csv(per_gloss_csv)
    test_df = df[df["split"] == "test"].sort_values("top1_acc", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 14))
    colors = ["#C44E52" if v < 0.5 else "#55A868" if v >= 0.8 else "#E1812C" for v in test_df["top1_acc"]]
    ax.barh(range(len(test_df)), test_df["top1_acc"], color=colors, height=0.7)
    ax.set_yticks(range(len(test_df)))
    ax.set_yticklabels(test_df["gloss_name"], fontsize=6)
    ax.set_xlabel("Top-1 Accuracy")
    ax.set_title("Per-Gloss Test Top-1 Accuracy (sorted)")
    ax.axvline(x=test_df["top1_acc"].mean(), color="gray", linestyle="--", linewidth=0.8)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S6] Saved: {output_path}")


def fig5_per_gloss_top5_minus_top1_bar(per_gloss_csv, output_path):
    """Horizontal bar: test per-gloss Top5-Top1 difference sorted descending."""
    df = pd.read_csv(per_gloss_csv)
    test_df = df[df["split"] == "test"].sort_values("top5_minus_top1", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 14))
    ax.barh(range(len(test_df)), test_df["top5_minus_top1"], color="#3274A1", height=0.7)
    ax.set_yticks(range(len(test_df)))
    ax.set_yticklabels(test_df["gloss_name"], fontsize=6)
    ax.set_xlabel("Top5 - Top1 Accuracy")
    ax.set_title("Per-Gloss Test Top5-Top1 Difference (sorted)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S6] Saved: {output_path}")


def fig6_confusion_pairs_top20(top20_csv, output_path):
    """Horizontal bar: test top 20 confusion pair counts."""
    df = pd.read_csv(top20_csv)
    df = df.sort_values("count", ascending=True)
    labels = [f"{r.true_gloss} → {r.pred_gloss}" for _, r in df.iterrows()]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(len(df)), df["count"], color="#C44E52", height=0.6)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Count")
    ax.set_title("Test Top 20 Confusion Pairs (Top-1 errors)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S6] Saved: {output_path}")


def fig7_true_rank_distribution(predictions_csv, output_path):
    """Histogram: distribution of true gloss rank on test split."""
    df = pd.read_csv(predictions_csv)
    ranks = df["rank_of_true_gloss"].values

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(1, 82)  # 1..81 edges to capture all 80 classes
    ax.hist(ranks, bins=bins, color="#3274A1", edgecolor="white", alpha=0.85)
    ax.axvline(x=1, color="#C44E52", linestyle="--", linewidth=1, label="Rank=1 (correct)")
    ax.axvline(x=5.5, color="#E1812C", linestyle="--", linewidth=1, label="Rank≤5 boundary")
    ax.set_xlabel("Rank of True Gloss (1-based)")
    ax.set_ylabel("Count")
    ax.set_title("Test Split: True Gloss Rank Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S6] Saved: {output_path}")


def fig8_top1_wrong_top5_correct_ratio(per_gloss_csv, output_path):
    """Horizontal bar: per-gloss Top-1 wrong but Top-5 correct ratio among errors on test."""
    df = pd.read_csv(per_gloss_csv)
    test_df = df[df["split"] == "test"].copy()
    test_df = test_df[test_df["top1_error_count"] > 0].sort_values("top1_wrong_top5_correct_ratio_among_errors", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 14))
    colors = ["#3A923A" if v > 0.5 else "#E1812C" if v > 0.2 else "#C44E52" for v in test_df["top1_wrong_top5_correct_ratio_among_errors"]]
    ax.barh(range(len(test_df)), test_df["top1_wrong_top5_correct_ratio_among_errors"], color=colors, height=0.7)
    ax.set_yticks(range(len(test_df)))
    ax.set_yticklabels(test_df["gloss_name"], fontsize=6)
    ax.set_xlabel("Ratio (Top-1 wrong but Top-5 correct / Top-1 errors)")
    ax.set_title("Test Per-Gloss: Top-1 Wrong but Top-5 Correct Ratio")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S6] Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="S6_topk_analysis/results")
    parser.add_argument("--predictions_dir", type=str, default="S6_topk_analysis/predictions")
    parser.add_argument("--figures_dir", type=str, default="S6_topk_analysis/figures")
    args = parser.parse_args()

    set_style()
    os.makedirs(args.figures_dir, exist_ok=True)

    summary_csv = os.path.join(args.results_dir, "topk_summary_metrics.csv")
    summary_json = os.path.join(args.results_dir, "topk_summary_metrics.json")
    per_gloss_csv = os.path.join(args.results_dir, "per_gloss_topk_metrics.csv")
    top20_csv = os.path.join(args.results_dir, "test_top_confusion_pairs_top20.csv")
    test_pred_csv = os.path.join(args.predictions_dir, "test_predictions_topk.csv")

    # 1. Top-k accuracy by split
    fig1_topk_accuracy_by_split(summary_csv, os.path.join(args.figures_dir, "topk_accuracy_by_split.png"))

    # 2. Top-k gap comparison
    fig2_topk_gap_comparison(summary_json, os.path.join(args.figures_dir, "topk_gap_comparison.png"))

    # 3. Top5-Top1 by split
    fig3_top5_minus_top1_by_split(summary_csv, os.path.join(args.figures_dir, "top5_minus_top1_by_split.png"))

    # 4. Per-gloss test Top-1 accuracy
    fig4_per_gloss_test_top1_bar(per_gloss_csv, os.path.join(args.figures_dir, "per_gloss_test_top1_acc_bar.png"))

    # 5. Per-gloss test Top5-Top1 difference
    fig5_per_gloss_top5_minus_top1_bar(per_gloss_csv, os.path.join(args.figures_dir, "per_gloss_test_top5_minus_top1_bar.png"))

    # 6. Confusion pairs top 20
    fig6_confusion_pairs_top20(top20_csv, os.path.join(args.figures_dir, "test_confusion_pairs_top20.png"))

    # 7. True rank distribution
    fig7_true_rank_distribution(test_pred_csv, os.path.join(args.figures_dir, "test_true_rank_distribution.png"))

    # 8. Top-1 wrong but Top-5 correct ratio by gloss
    fig8_top1_wrong_top5_correct_ratio(per_gloss_csv, os.path.join(args.figures_dir, "top1_wrong_top5_correct_ratio_by_gloss.png"))

    print("[S6] All 8 figures generated.")


if __name__ == "__main__":
    main()
