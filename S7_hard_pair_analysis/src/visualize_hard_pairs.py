"""
S7: Hard pair visualizations — 8 figures.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D


def set_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    })


def fig1_rank_bucket_distribution(rank_csv, output_path):
    """Grouped bar: train/val/test rank=1/2/3/4/5/>5 distribution."""
    df = pd.read_csv(rank_csv)
    splits = ["train", "val", "test"]
    buckets = ["1", "2", "3", "4", "5", ">5"]
    colors = ["#3274A1", "#55A868", "#C44E52", "#8B5DAF", "#E1812C", "#888888"]

    x = np.arange(len(splits))
    width = 0.13
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (bucket, color) in enumerate(zip(buckets, colors)):
        vals = []
        for split in splits:
            sub = df[(df["split"] == split) & (df["rank_bucket"] == bucket)]
            vals.append(sub["ratio"].iloc[0] if len(sub) > 0 else 0)
        ax.bar(x + (i - 2.5) * width, vals, width, label=f"rank={bucket}", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("Ratio")
    ax.set_title("Rank Distribution by Split")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S7] Saved: {output_path}")


def fig2_top1_wrong_top5_correct_rank_dist(rank_dist_csv, output_path):
    """Bar: test Top-1 wrong but Top-5 correct samples - rank=2/3/4/5 distribution."""
    df = pd.read_csv(rank_dist_csv)
    test_df = df[df["split"] == "test"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ranks = [2, 3, 4, 5]
    counts = [int(test_df[test_df["rank"] == r]["count"].iloc[0]) if len(test_df[test_df["rank"] == r]) > 0 else 0 for r in ranks]
    total = sum(counts)
    colors = ["#3274A1", "#55A868", "#E1812C", "#C44E52"]
    bars = ax.bar([str(r) for r in ranks], counts, color=colors)
    for bar, c in zip(bars, counts):
        pct = c / total * 100 if total > 0 else 0
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 2, f"{c}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("True Gloss Rank")
    ax.set_ylabel("Count")
    ax.set_title("Test: Rank Distribution of Top-1 Wrong but Top-5 Correct Samples")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S7] Saved: {output_path}")


def fig3_hard_pair_confusion_count_top20(hard_pair_csv, output_path):
    """Horizontal bar: top 20 hard pair counts."""
    df = pd.read_csv(hard_pair_csv)
    top20 = df.head(20).sort_values("count", ascending=True)
    labels = [f"{r.true_gloss} → {r.pred_gloss}" for _, r in top20.iterrows()]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(len(top20)), top20["count"], color="#C44E52", height=0.6)
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Count")
    ax.set_title("Top 20 Hard Pairs by Confusion Count (test)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S7] Saved: {output_path}")


def fig4_hard_pair_bidirectional_heatmap(bidir_csv, output_path):
    """Heatmap of top hard gloss pairwise confusion (bidirectional)."""
    df = pd.read_csv(bidir_csv)
    top = df.head(25)

    glosses = sorted(set(list(top["gloss_a"]) + list(top["gloss_b"])))
    if len(glosses) > 30:
        top_glosses = list(top["gloss_a"].head(15)) + list(top["gloss_b"].head(15))
        glosses = sorted(set(top_glosses))[:25]

    n = len(glosses)
    g_to_idx = {g: i for i, g in enumerate(glosses)}
    matrix = np.zeros((n, n))

    for _, row in top.iterrows():
        a, b = row["gloss_a"], row["gloss_b"]
        if a in g_to_idx and b in g_to_idx:
            total = int(row["total_pair_confusion"])
            matrix[g_to_idx[a], g_to_idx[b]] = total
            matrix[g_to_idx[b], g_to_idx[a]] = total

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(glosses, rotation=90, fontsize=6)
    ax.set_yticklabels(glosses, fontsize=6)
    ax.set_title("Top Hard Gloss Pairwise Confusion")
    plt.colorbar(im, ax=ax, label="Total Confusion Count")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S7] Saved: {output_path}")


def fig5_class_center_distance_heatmap(hard_pair_list_csv, distance_matrix_csv, output_path):
    """Heatmap: center cosine distance for top hard glosses."""
    hp_df = pd.read_csv(hard_pair_list_csv)

    # Collect all glosses involved in hard pairs
    glosses = set()
    for _, row in hp_df.head(30).iterrows():
        glosses.add(row["true_gloss"])
        glosses.add(row["pred_gloss"])
    glosses = sorted(glosses)[:30]

    # Build distance matrix
    dist_df = pd.read_csv(distance_matrix_csv)
    n = len(glosses)
    g_to_idx = {g: i for i, g in enumerate(glosses)}
    matrix = np.zeros((n, n))

    for _, row in dist_df.iterrows():
        a, b = row["gloss_a"], row["gloss_b"]
        if a in g_to_idx and b in g_to_idx:
            d = float(row["cosine_distance"])
            matrix[g_to_idx[a], g_to_idx[b]] = d
            matrix[g_to_idx[b], g_to_idx[a]] = d

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(matrix, cmap="RdYlBu_r", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(glosses, rotation=90, fontsize=6)
    ax.set_yticklabels(glosses, fontsize=6)
    ax.set_title("Class Center Cosine Distance (Top Hard Glosses)")
    plt.colorbar(im, ax=ax, label="Cosine Distance")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S7] Saved: {output_path}")


def fig6_hard_pair_center_distance_vs_confusion(hard_pair_center_csv, output_path):
    """Scatter: x=center cosine distance, y=confusion count."""
    df = pd.read_csv(hard_pair_center_csv)

    fig, ax = plt.subplots(figsize=(8, 5))
    sizes = np.clip(df["confusion_count"].values * 8, 10, 300)
    scatter = ax.scatter(df["cosine_distance"], df["confusion_count"],
                         s=sizes, c=df["cosine_distance"], cmap="RdYlBu_r", alpha=0.7, edgecolors="black", linewidth=0.3)

    # Label top pairs
    for _, row in df.head(15).iterrows():
        ax.annotate(f"{row['true_gloss']}→{row['pred_gloss']}",
                    (row["cosine_distance"], row["confusion_count"]),
                    fontsize=5, alpha=0.8,
                    xytext=(5, 5), textcoords="offset points")

    ax.set_xlabel("Center Cosine Distance")
    ax.set_ylabel("Confusion Count")
    ax.set_title("Hard Pair: Center Distance vs Confusion Count")
    plt.colorbar(scatter, ax=ax, label="Cosine Distance")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S7] Saved: {output_path}")


def fig7_error_sample_margin_distribution(error_dist_csv, output_path):
    """Histogram: cosine_margin_true_minus_pred for Top-1 error samples."""
    df = pd.read_csv(error_dist_csv)
    margins = df["cosine_margin_true_minus_pred"].values

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(margins, bins=50, color="#3274A1", edgecolor="white", alpha=0.85)
    ax.axvline(x=0, color="#C44E52", linestyle="--", linewidth=1.5, label="margin=0")
    ax.axvline(x=margins.mean(), color="#E1812C", linestyle="--", linewidth=1, label=f"mean={margins.mean():.4f}")

    pos_ratio = (margins > 0).sum() / len(margins)
    ax.set_xlabel("Cosine Margin (dist_to_true - dist_to_pred)")
    ax.set_ylabel("Count")
    ax.set_title(f"Test Top-1 Error Samples: Cosine Margin Distribution\n"
                 f"(margin>0: {pos_ratio:.1%} samples closer to pred center)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S7] Saved: {output_path}")


def fig8_hard_pair_embedding_pca(hard_pair_list_csv, embeddings_dir, output_path):
    """PCA visualization of top 5 hard pairs: true vs pred class embeddings on test."""
    from sklearn.decomposition import PCA

    hp_df = pd.read_csv(hard_pair_list_csv)
    test_npz = np.load(os.path.join(embeddings_dir, "test_final_embedding.npz"), allow_pickle=True)
    test_emb = test_npz["embedding"]
    test_glosses = [str(g) for g in test_npz["gloss_name"]]

    top5 = hp_df.head(5)
    involved_glosses = set()
    for _, row in top5.iterrows():
        involved_glosses.add(row["true_gloss"])
        involved_glosses.add(row["pred_gloss"])

    masks = {}
    for g in involved_glosses:
        masks[g] = np.array([tg == g for tg in test_glosses])

    all_indices = np.unique(np.concatenate([np.where(m)[0] for m in masks.values()]))
    subset_emb = test_emb[all_indices]

    pca = PCA(n_components=2, random_state=42)
    emb_2d = pca.fit_transform(subset_emb)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    colors_pool = plt.cm.tab10(np.linspace(0, 1, 10))

    for pair_idx, (_, hp_row) in enumerate(top5.iterrows()):
        if pair_idx >= 5:
            break
        ax = axes[pair_idx]
        true_g = hp_row["true_gloss"]
        pred_g = hp_row["pred_gloss"]
        for lbl_idx, g in enumerate([true_g, pred_g]):
            idxs = np.where(masks[g][all_indices])[0]
            ax.scatter(emb_2d[idxs, 0], emb_2d[idxs, 1],
                      c=[colors_pool[lbl_idx]], label=g, s=8, alpha=0.6)
        ax.set_title(f"Pair {pair_idx+1}: {true_g} vs {pred_g}", fontsize=8)
        ax.legend(fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])

    # Legend for all glosses
    handles = []
    all_glosses_sorted = sorted(involved_glosses)
    for i, g in enumerate(all_glosses_sorted):
        handles.append(Line2D([0], [0], marker='o', color='w', markerfacecolor=colors_pool[i % 10],
                              markersize=6, label=g))
    axes[5].legend(handles=handles, fontsize=7, loc="center")
    axes[5].axis("off")
    axes[5].set_title("All Glosses", fontsize=8)

    fig.suptitle("PCA of Top 5 Hard Pairs (test split)", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[S7] Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="S7_hard_pair_analysis/results")
    parser.add_argument("--embeddings_dir", type=str, default="S7_hard_pair_analysis/embeddings")
    parser.add_argument("--figures_dir", type=str, default="S7_hard_pair_analysis/figures")
    args = parser.parse_args()

    set_style()
    os.makedirs(args.figures_dir, exist_ok=True)

    rank_csv = os.path.join(args.results_dir, "rank_bucket_summary.csv")
    rank_dist_csv = os.path.join(args.results_dir, "top1_wrong_top5_correct_rank_distribution.csv")
    hard_pair_csv = os.path.join(args.results_dir, "hard_pair_list.csv")
    bidir_csv = os.path.join(args.results_dir, "hard_pair_bidirectional_analysis.csv")
    dist_matrix_csv = os.path.join(args.results_dir, "class_center_distance_matrix.csv")
    hp_center_csv = os.path.join(args.results_dir, "hard_pair_center_distance.csv")
    error_dist_csv = os.path.join(args.results_dir, "test_error_sample_center_distance.csv")

    fig1_rank_bucket_distribution(rank_csv, os.path.join(args.figures_dir, "rank_bucket_distribution_by_split.png"))
    fig2_top1_wrong_top5_correct_rank_dist(rank_dist_csv, os.path.join(args.figures_dir, "top1_wrong_top5_correct_rank_distribution.png"))
    fig3_hard_pair_confusion_count_top20(hard_pair_csv, os.path.join(args.figures_dir, "hard_pair_confusion_count_top20.png"))
    fig4_hard_pair_bidirectional_heatmap(bidir_csv, os.path.join(args.figures_dir, "hard_pair_bidirectional_heatmap.png"))
    fig5_class_center_distance_heatmap(hard_pair_csv, dist_matrix_csv, os.path.join(args.figures_dir, "class_center_distance_heatmap_top_hard_glosses.png"))
    fig6_hard_pair_center_distance_vs_confusion(hp_center_csv, os.path.join(args.figures_dir, "hard_pair_center_distance_vs_confusion_count.png"))
    fig7_error_sample_margin_distribution(error_dist_csv, os.path.join(args.figures_dir, "error_sample_margin_distribution.png"))
    fig8_hard_pair_embedding_pca(hard_pair_csv, args.embeddings_dir, os.path.join(args.figures_dir, "hard_pair_embedding_pca_top_pairs.png"))

    print("[S7] All 8 figures generated.")


if __name__ == "__main__":
    main()
