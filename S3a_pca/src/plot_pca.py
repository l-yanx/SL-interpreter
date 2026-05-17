"""
Generate PCA 2D scatter plots with gloss and signer coloring.
Outputs: 18 single plots + 3 grid plots.
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.cm as cm
from collections import OrderedDict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from utils import build_path

EMB_DIR = build_path("S3a_pca/embeddings")
RESULTS_DIR = build_path("S3a_pca/results")
FIG_DIR = build_path("S3a_pca/figures")
EMBEDDING_NAMES = ["cnn_output_pooled", "transformer_output_pooled", "final_embedding"]
SPLITS = ["train", "val", "test"]

os.makedirs(FIG_DIR, exist_ok=True)

TITLE_MAP = {
    "cnn_output_pooled": "CNN Output (pooled)",
    "transformer_output_pooled": "Transformer Output (pooled)",
    "final_embedding": "Final Embedding",
}


def load_coordinates():
    """Load PCA coordinates from CSV."""
    import csv
    csv_path = os.path.join(RESULTS_DIR, "pca_coordinates.csv")
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["pc1"] = float(row["pc1"])
            row["pc2"] = float(row["pc2"])
            row["gloss_label"] = int(row["gloss_label"])
            row["signer_id"] = int(row["signer_id"])
            rows.append(row)
    return rows


def build_gloss_color_map(rows):
    """Build a consistent gloss -> color mapping across all data."""
    gloss_labels = sorted(set(r["gloss_label"] for r in rows))
    colors = cm.tab20(np.linspace(0, 1, max(len(gloss_labels), 1)))
    if len(gloss_labels) > 20:
        colors = cm.gist_ncar(np.linspace(0, 1, len(gloss_labels)))
    return {g: colors[i] for i, g in enumerate(gloss_labels)}


def build_signer_color_map(rows):
    """Build a consistent signer -> color mapping across all data."""
    signer_ids = sorted(set(r["signer_id"] for r in rows))
    colors = cm.tab20(np.linspace(0, 1, max(len(signer_ids), 1)))
    if len(signer_ids) > 20:
        colors = cm.gist_ncar(np.linspace(0, 1, len(signer_ids)))
    return {s: colors[i] for i, s in enumerate(signer_ids)}


def plot_single(rows, embedding_type, split, color_by, color_map, label_map=None):
    """
    Plot a single PCA scatter.
    color_by: "gloss" or "signer"
    """
    subset = [r for r in rows if r["embedding_type"] == embedding_type and r["split"] == split]
    if not subset:
        print(f"  No data for {embedding_type}/{split}")
        return

    pc1 = [r["pc1"] for r in subset]
    pc2 = [r["pc2"] for r in subset]

    if color_by == "gloss":
        key = "gloss_label"
        legend_title = "Gloss"
    else:
        key = "signer_id"
        legend_title = "Signer"

    vals = [r[key] for r in subset]
    colors = [color_map[v] for v in vals]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(pc1, pc2, c=colors, s=3, alpha=0.6, linewidths=0)

    n_unique = len(set(vals))
    if n_unique <= 21:
        unique_vals = sorted(set(vals))
        handles = [Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=color_map[v], markersize=6, label=label_map[v] if label_map else v)
                   for v in unique_vals]
        ax.legend(handles=handles, title=legend_title, bbox_to_anchor=(1.02, 1),
                  loc="upper left", fontsize=6, title_fontsize=7)

    title = f"{TITLE_MAP.get(embedding_type, embedding_type)} — {split.capitalize()} — {legend_title} Coloring"
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_aspect("equal")
    plt.tight_layout()

    fname = f"{embedding_type}_{split}_pca_{color_by}.png"
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=150)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_grid(rows, embedding_type, gloss_cmap, signer_cmap, label_map):
    """Plot a 2x3 grid: rows = gloss/signer, cols = train/val/test."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    for col, split in enumerate(SPLITS):
        for row_idx, (color_by, cmap, legend_title) in enumerate([
            ("gloss", gloss_cmap, "Gloss"),
            ("signer", signer_cmap, "Signer"),
        ]):
            ax = axes[row_idx, col]
            key = "gloss_label" if color_by == "gloss" else "signer_id"
            subset = [r for r in rows if r["embedding_type"] == embedding_type and r["split"] == split]
            if not subset:
                ax.set_title(f"{split.capitalize()} — no data")
                continue

            pc1 = [r["pc1"] for r in subset]
            pc2 = [r["pc2"] for r in subset]
            vals = [r[key] for r in subset]
            colors = [cmap[v] for v in vals]

            ax.scatter(pc1, pc2, c=colors, s=2, alpha=0.5, linewidths=0)
            ax.set_title(f"{split.capitalize()} — {legend_title}", fontsize=9)
            ax.set_xlabel("PC1" if row_idx == 1 else "")
            ax.set_ylabel("PC2" if col == 0 else "")
            ax.set_aspect("equal")

    fig.suptitle(TITLE_MAP.get(embedding_type, embedding_type), fontsize=12, fontweight="bold")
    plt.tight_layout()
    fname = f"{embedding_type}_pca_grid.png"
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=150)
    plt.close(fig)
    print(f"  Saved {fname}")


def main():
    rows = load_coordinates()
    print(f"Loaded {len(rows)} PCA coordinate rows")

    # Build consistent color maps
    gloss_cmap = build_gloss_color_map(rows)
    signer_cmap = build_signer_color_map(rows)

    # Build label maps for legend
    gloss_names = {}
    signer_names = {}
    for r in rows:
        gloss_names[r["gloss_label"]] = r["gloss_name"]
        signer_names[r["signer_id"]] = str(r["signer_id"])

    print(f"Gloss colors: {len(gloss_cmap)}, Signer colors: {len(signer_cmap)}")

    # Generate single plots
    for name in EMBEDDING_NAMES:
        for split in SPLITS:
            plot_single(rows, name, split, "gloss", gloss_cmap, gloss_names)
            plot_single(rows, name, split, "signer", signer_cmap, signer_names)

    # Generate grid plots
    for name in EMBEDDING_NAMES:
        plot_grid(rows, name, gloss_cmap, signer_cmap, gloss_names)

    print(f"\nAll plots saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
