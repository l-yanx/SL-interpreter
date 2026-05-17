"""Visualization and reporting for S2b normalization task.

Generates N0 vs N1 comparison: PCA/t-SNE plots, metrics, cross-signer
trajectories, and top overlap pairs.
"""

import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import argparse
import logging
import time
import warnings
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import LEFT_SHOULDER_IDX, RIGHT_SHOULDER_IDX, LEFT_WRIST_IDX, RIGHT_WRIST_IDX
from metrics import (
    compute_all_metrics,
    find_top_overlap_pairs,
)

DATA_ROOT = Path(__file__).resolve().parent.parent.parent
S2B_ROOT = Path(__file__).resolve().parent.parent
S2A_ROOT = DATA_ROOT / "S2a_duration"


def load_config(config_path=None):
    if config_path is None:
        config_path = S2B_ROOT / "configs" / "S2b_normalization.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_sequences(data_dir, train_csv_path, max_samples=None, random_seed=42,
                   normalize_features=True):
    """Load processed .npz files into flat feature matrix.

    Args:
        data_dir: path to processed directory (contains sequences/ subdir)
        train_csv_path: path to train.csv
        max_samples: optional subsample limit
        random_seed: for subsampling
        normalize_features: whether to standardize features for PCA/t-SNE

    Returns:
        features: [N, target_len * 124 * 3] float32
        metadata: dict of arrays
        train_df: the loaded DataFrame
    """
    train_df = pd.read_csv(train_csv_path)
    target_len = 64  # Fixed by S2a

    if max_samples and len(train_df) > max_samples:
        rng = np.random.RandomState(random_seed)
        indices = rng.choice(len(train_df), max_samples, replace=False)
        subset = train_df.iloc[indices].reset_index(drop=True)
    else:
        subset = train_df.reset_index(drop=True)

    n = len(subset)
    features = np.zeros((n, target_len * 124 * 3), dtype=np.float32)
    glosses = []
    signers = []
    seq_ids = []
    ref_widths = []
    shoulder_outlier_ratios = []
    anchor_valids = []

    loaded = 0
    processed_dir = Path(data_dir)
    for i, (_, row) in enumerate(tqdm(subset.iterrows(), total=n, desc="Loading sequences")):
        # Determine processed_path: handle both relative and absolute
        if "processed_path" in row and pd.notna(row["processed_path"]):
            npz_path = _resolve_path(row["processed_path"])
        else:
            participant = str(int(row.get("participant_id", row.get("signer", 0))))
            seq_id = str(int(row["sequence_id"]))
            npz_path = processed_dir / "sequences" / participant / f"{seq_id}.npz"

        if not npz_path.exists():
            continue

        try:
            data = np.load(npz_path)
            seq = data["sequence"]
            features[loaded] = seq.reshape(-1).astype(np.float32)
            glosses.append(row.get("sign", ""))
            signers.append(row.get("participant_id", 0))
            seq_ids.append(row["sequence_id"])

            # Collect ref_width and shoulder_outlier_ratio if available
            ref_widths.append(float(row.get("ref_width", np.nan)))
            shoulder_outlier_ratios.append(float(row.get("shoulder_outlier_ratio", np.nan)))
            anchor_valids.append(bool(row.get("anchor_valid", True)))
            loaded += 1
        except Exception:
            continue

    features = features[:loaded]
    metadata = {
        "gloss": np.array(glosses),
        "signer": np.array(signers),
        "sequence_id": np.array(seq_ids),
        "ref_width": np.array(ref_widths),
        "shoulder_outlier_ratio": np.array(shoulder_outlier_ratios),
        "anchor_valid": np.array(anchor_valids),
    }

    # Also return the full DataFrame for reference
    subset_loaded = subset.iloc[:loaded].reset_index(drop=True)

    return features, metadata, subset_loaded


def _resolve_path(p):
    """Resolve a path that may be relative to data/ root."""
    p = Path(str(p))
    if p.exists():
        return p
    # Try relative to data/ root
    alt = DATA_ROOT.parent / p
    if alt.exists():
        return alt
    # Try relative to current working dir
    alt2 = Path.cwd() / p
    if alt2.exists():
        return alt2
    return p


def attach_anchor_stats(metadata, stats_df, prefix):
    """Attach N0/N1 anchor stats to loaded metadata by sequence_id."""
    if stats_df is None or len(stats_df) == 0:
        return metadata

    stats = stats_df.set_index("sequence_id")
    ref_width_col = f"{prefix}_ref_width"
    outlier_col = f"{prefix}_shoulder_outlier_ratio"
    anchor_col = f"{prefix}_anchor_valid"

    ref_width = []
    outlier = []
    anchor_valid = []
    for seq_id in metadata["sequence_id"]:
        if seq_id in stats.index:
            row = stats.loc[seq_id]
            ref_width.append(float(row.get(ref_width_col, np.nan)))
            outlier.append(float(row.get(outlier_col, np.nan)))
            anchor_valid.append(bool(row.get(anchor_col, False)))
        else:
            ref_width.append(np.nan)
            outlier.append(np.nan)
            anchor_valid.append(False)

    metadata["ref_width"] = np.array(ref_width, dtype=np.float32)
    metadata["shoulder_outlier_ratio"] = np.array(outlier, dtype=np.float32)
    metadata["anchor_valid"] = np.array(anchor_valid, dtype=bool)
    return metadata


def align_by_sequence_id(features_n0, metadata_n0, features_n1, metadata_n1):
    """Align N0 and N1 arrays to the same sequence_id order."""
    n0_index = {sid: i for i, sid in enumerate(metadata_n0["sequence_id"])}
    n1_index = {sid: i for i, sid in enumerate(metadata_n1["sequence_id"])}
    common_ids = sorted(set(n0_index) & set(n1_index))

    n0_order = np.array([n0_index[sid] for sid in common_ids], dtype=int)
    n1_order = np.array([n1_index[sid] for sid in common_ids], dtype=int)

    features_n0 = features_n0[n0_order]
    features_n1 = features_n1[n1_order]
    for k in metadata_n0:
        metadata_n0[k] = metadata_n0[k][n0_order]
    for k in metadata_n1:
        metadata_n1[k] = metadata_n1[k][n1_order]

    return features_n0, metadata_n0, features_n1, metadata_n1, common_ids


# ---------------------------------------------------------------------------
# PCA / t-SNE
# ---------------------------------------------------------------------------

def run_pca(features, n_components=50, random_seed=42):
    """Run PCA on standardized features."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(features)

    n_comp = min(n_components, features.shape[0] - 1, features.shape[1])
    pca = PCA(n_components=n_comp, random_state=random_seed)
    pca_result = pca.fit_transform(feat_scaled)

    return pca_result, pca


def run_tsne(pca_result, perplexity=30, n_iter=1000, random_seed=42):
    """Run t-SNE on PCA-reduced features."""
    from sklearn.manifold import TSNE
    import inspect

    n = pca_result.shape[0]
    perp = min(perplexity, (n - 1) // 3, max(5, (n - 1) // 3))

    tsne_kwargs = {
        "n_components": 2,
        "perplexity": perp,
        "random_state": random_seed,
        "n_jobs": -1,
    }
    if "max_iter" in inspect.signature(TSNE).parameters:
        tsne_kwargs["max_iter"] = n_iter
    else:
        tsne_kwargs["n_iter"] = n_iter

    tsne = TSNE(**tsne_kwargs)
    tsne_result = tsne.fit_transform(
        pca_result[:, :50] if pca_result.shape[1] > 50 else pca_result
    )
    return tsne_result


# ---------------------------------------------------------------------------
# Scatter plot helpers
# ---------------------------------------------------------------------------

def _plot_scatter_categorical(ax, x, y, values, title, xlabel, ylabel):
    """Scatter plot colored by categorical variable."""
    unique_vals = np.unique(values)
    cmap = plt.cm.tab20 if len(unique_vals) <= 20 else plt.cm.gist_ncar
    for i, val in enumerate(unique_vals):
        mask = values == val
        ax.scatter(x[mask], y[mask], s=2, alpha=0.6,
                  color=cmap(i / max(len(unique_vals), 1)), label=str(val))
    if len(unique_vals) <= 25:
        ax.legend(markerscale=5, fontsize=6, loc="upper right",
                 bbox_to_anchor=(1.15, 1.0))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _plot_scatter_continuous(ax, x, y, values, title, xlabel, ylabel, cmap="viridis"):
    """Scatter plot colored by continuous variable."""
    sc = ax.scatter(x, y, s=2, c=values, cmap=cmap, alpha=0.6)
    plt.colorbar(sc, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


# ---------------------------------------------------------------------------
# Main visualization
# ---------------------------------------------------------------------------

def generate_comparison_plots(features_n0, metadata_n0, features_n1, metadata_n1,
                               pca_n0, pca_n1, tsne_n0, tsne_n1,
                               figures_dir, cfg):
    """Generate N0 vs N1 comparison PCA and t-SNE plots."""
    logger = logging.getLogger(__name__)
    vis_cfg = cfg["visualization"]
    random_seed = vis_cfg["random_seed"]

    pc1_n0, pc2_n0 = pca_n0[:, 0], pca_n0[:, 1]
    pc1_n1, pc2_n1 = pca_n1[:, 0], pca_n1[:, 1]

    tsne1_n0 = tsne_n0[:, 0] if tsne_n0 is not None else None
    tsne2_n0 = tsne_n0[:, 1] if tsne_n0 is not None else None
    tsne1_n1 = tsne_n1[:, 0] if tsne_n1 is not None else None
    tsne2_n1 = tsne_n1[:, 1] if tsne_n1 is not None else None

    # Color schemes for PCA
    color_schemes = [
        ("gloss", "gloss", "categorical"),
        ("signer", "signer", "categorical"),
        ("shoulder_outlier_ratio", "shoulder_outlier_ratio", "continuous"),
        ("ref_width", "ref_width", "continuous"),
    ]

    # --- PCA side-by-side N0 vs N1 ---
    for var_name, meta_key, ctype in color_schemes:
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))

        # N0 (left)
        values_n0 = metadata_n0[meta_key]
        if ctype == "categorical":
            unique_vals = np.unique(values_n0)
            cmap = plt.cm.tab20 if len(unique_vals) <= 20 else plt.cm.gist_ncar
            for i, val in enumerate(unique_vals):
                mask = values_n0 == val
                axes[0].scatter(pc1_n0[mask], pc2_n0[mask], s=2, alpha=0.6,
                              color=cmap(i / max(len(unique_vals), 1)), label=str(val))
            if len(unique_vals) <= 25:
                axes[0].legend(markerscale=5, fontsize=6, loc="upper right",
                             bbox_to_anchor=(1.15, 1.0))
        else:
            sc0 = axes[0].scatter(pc1_n0, pc2_n0, s=2, c=values_n0, cmap="viridis", alpha=0.6)
            plt.colorbar(sc0, ax=axes[0])

        axes[0].set_title(f"N0 (S2a only): PCA colored by {var_name}")
        axes[0].set_xlabel("PC1")
        axes[0].set_ylabel("PC2")

        # N1 (right)
        values_n1 = metadata_n1[meta_key]
        if ctype == "categorical":
            unique_vals = np.unique(values_n1)
            cmap = plt.cm.tab20 if len(unique_vals) <= 20 else plt.cm.gist_ncar
            for i, val in enumerate(unique_vals):
                mask = values_n1 == val
                axes[1].scatter(pc1_n1[mask], pc2_n1[mask], s=2, alpha=0.6,
                              color=cmap(i / max(len(unique_vals), 1)), label=str(val))
            if len(unique_vals) <= 25:
                axes[1].legend(markerscale=5, fontsize=6, loc="upper right",
                             bbox_to_anchor=(1.15, 1.0))
        else:
            sc1 = axes[1].scatter(pc1_n1, pc2_n1, s=2, c=values_n1, cmap="viridis", alpha=0.6)
            plt.colorbar(sc1, ax=axes[1])

        axes[1].set_title(f"N1 (S2b normalized): PCA colored by {var_name}")
        axes[1].set_xlabel("PC1")
        axes[1].set_ylabel("PC2")

        fig.tight_layout()
        safe_name = var_name.replace("/", "_")
        fig.savefig(figures_dir / f"pca_{safe_name}.png", dpi=150)
        plt.close(fig)
        logger.info(f"Saved pca_{safe_name}.png")

    # --- t-SNE side-by-side N0 vs N1 ---
    if tsne_n0 is not None and tsne_n1 is not None:
        for var_name, meta_key, ctype in color_schemes:
            fig, axes = plt.subplots(1, 2, figsize=(20, 8))

            values_n0 = metadata_n0[meta_key]
            if ctype == "categorical":
                unique_vals = np.unique(values_n0)
                cmap = plt.cm.tab20 if len(unique_vals) <= 20 else plt.cm.gist_ncar
                for i, val in enumerate(unique_vals):
                    mask = values_n0 == val
                    axes[0].scatter(tsne1_n0[mask], tsne2_n0[mask], s=2, alpha=0.6,
                                  color=cmap(i / max(len(unique_vals), 1)), label=str(val))
                if len(unique_vals) <= 25:
                    axes[0].legend(markerscale=5, fontsize=6, loc="upper right",
                                 bbox_to_anchor=(1.15, 1.0))
            else:
                sc0 = axes[0].scatter(tsne1_n0, tsne2_n0, s=2, c=values_n0, cmap="viridis", alpha=0.6)
                plt.colorbar(sc0, ax=axes[0])
            axes[0].set_title(f"N0 (S2a only): t-SNE colored by {var_name}")
            axes[0].set_xlabel("t-SNE 1")
            axes[0].set_ylabel("t-SNE 2")

            values_n1 = metadata_n1[meta_key]
            if ctype == "categorical":
                unique_vals = np.unique(values_n1)
                cmap = plt.cm.tab20 if len(unique_vals) <= 20 else plt.cm.gist_ncar
                for i, val in enumerate(unique_vals):
                    mask = values_n1 == val
                    axes[1].scatter(tsne1_n1[mask], tsne2_n1[mask], s=2, alpha=0.6,
                                  color=cmap(i / max(len(unique_vals), 1)), label=str(val))
                if len(unique_vals) <= 25:
                    axes[1].legend(markerscale=5, fontsize=6, loc="upper right",
                                 bbox_to_anchor=(1.15, 1.0))
            else:
                sc1 = axes[1].scatter(tsne1_n1, tsne2_n1, s=2, c=values_n1, cmap="viridis", alpha=0.6)
                plt.colorbar(sc1, ax=axes[1])
            axes[1].set_title(f"N1 (S2b normalized): t-SNE colored by {var_name}")
            axes[1].set_xlabel("t-SNE 1")
            axes[1].set_ylabel("t-SNE 2")

            fig.tight_layout()
            safe_name = var_name.replace("/", "_")
            fig.savefig(figures_dir / f"tsne_{safe_name}.png", dpi=150)
            plt.close(fig)
            logger.info(f"Saved tsne_{safe_name}.png")

    # Also generate PCA-only plots for gloss and signer individually (from task spec)
    for label_name, meta_key in [("gloss", "gloss"), ("signer", "signer")]:
        # N1 only PCA
        fig, ax = plt.subplots(figsize=(12, 8))
        values = metadata_n1[meta_key]
        unique_vals = np.unique(values)
        cmap = plt.cm.tab20 if len(unique_vals) <= 20 else plt.cm.gist_ncar
        for i, val in enumerate(unique_vals):
            mask = values == val
            ax.scatter(pc1_n1[mask], pc2_n1[mask], s=2, alpha=0.6,
                      color=cmap(i / max(len(unique_vals), 1)), label=str(val))
        if len(unique_vals) <= 25:
            ax.legend(markerscale=5, fontsize=6, loc="upper right",
                     bbox_to_anchor=(1.15, 1.0))
        ax.set_title(f"N1: PCA colored by {label_name}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        fig.tight_layout()
        fig.savefig(figures_dir / f"pca_by_{label_name}.png", dpi=150)
        plt.close(fig)
        logger.info(f"Saved pca_by_{label_name}.png")

        # N1 only t-SNE
        if tsne_n1 is not None:
            fig, ax = plt.subplots(figsize=(12, 8))
            for i, val in enumerate(unique_vals):
                mask = values == val
                ax.scatter(tsne1_n1[mask], tsne2_n1[mask], s=2, alpha=0.6,
                          color=cmap(i / max(len(unique_vals), 1)), label=str(val))
            if len(unique_vals) <= 25:
                ax.legend(markerscale=5, fontsize=6, loc="upper right",
                         bbox_to_anchor=(1.15, 1.0))
            ax.set_title(f"N1: t-SNE colored by {label_name}")
            ax.set_xlabel("t-SNE 1")
            ax.set_ylabel("t-SNE 2")
            fig.tight_layout()
            fig.savefig(figures_dir / f"tsne_by_{label_name}.png", dpi=150)
            plt.close(fig)
            logger.info(f"Saved tsne_by_{label_name}.png")

    # Save embedding results
    np.savez(
        figures_dir / "embedding_results_n1.npz",
        pca_result=pca_n1.astype(np.float32),
        tsne_result=tsne_n1.astype(np.float32) if tsne_n1 is not None else np.zeros((1, 2)),
    )
    logger.info("Saved embedding_results_n1.npz")


# ---------------------------------------------------------------------------
# Cross-signer trajectory plots
# ---------------------------------------------------------------------------

def plot_cross_signer_trajectories(data_dir, train_df, glosses_to_plot,
                                    figures_dir, cfg):
    """Plot same-gloss cross-signer wrist/hand trajectories."""
    logger = logging.getLogger(__name__)
    processed_dir = Path(data_dir)

    for gloss in glosses_to_plot:
        gloss_dir = figures_dir / "same_gloss_cross_signer_after_norm" / gloss
        gloss_dir.mkdir(parents=True, exist_ok=True)

        gloss_samples = train_df[train_df["sign"] == gloss]
        if len(gloss_samples) < 2:
            logger.info(f"  Gloss '{gloss}': fewer than 2 samples, skipping trajectory plots")
            continue

        # Get unique signers
        signers = gloss_samples["participant_id"].unique()
        if len(signers) < 2:
            logger.info(f"  Gloss '{gloss}': only one signer, skipping trajectory plots")
            continue

        # Plot up to 4 signers
        selected_signers = signers[:4]

        # Wrist x/y trajectories
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        axes_flat = axes.flatten()

        for idx, signer in enumerate(selected_signers):
            if idx >= 4:
                break
            signer_sample = gloss_samples[gloss_samples["participant_id"] == signer].iloc[0]
            participant = str(int(signer_sample["participant_id"]))
            seq_id = str(int(signer_sample["sequence_id"]))

            npz_path = processed_dir / "sequences" / participant / f"{seq_id}.npz"
            if not npz_path.exists():
                continue

            data = np.load(npz_path)
            seq = data["sequence"]  # [T, 124, 3]
            vmask = data["valid_mask"]  # [T, 124]

            T = seq.shape[0]
            t = np.arange(T)

            # Left wrist x/y
            lw_x, lw_y = seq[:, LEFT_WRIST_IDX, 0], seq[:, LEFT_WRIST_IDX, 1]
            lw_valid = vmask[:, LEFT_WRIST_IDX].astype(bool)
            # Right wrist x/y
            rw_x, rw_y = seq[:, RIGHT_WRIST_IDX, 0], seq[:, RIGHT_WRIST_IDX, 1]
            rw_valid = vmask[:, RIGHT_WRIST_IDX].astype(bool)

            # Left hand center x/y
            lh_center_x = seq[:, 0:21, 0].mean(axis=1)
            lh_center_y = seq[:, 0:21, 1].mean(axis=1)
            lh_valid = vmask[:, 0:21].any(axis=1)
            # Right hand center x/y
            rh_center_x = seq[:, 21:42, 0].mean(axis=1)
            rh_center_y = seq[:, 21:42, 1].mean(axis=1)
            rh_valid = vmask[:, 21:42].any(axis=1)

            ax = axes_flat[idx]
            # Plot only valid segments, breaking at invalid points
            _plot_valid_segments(ax, t, lw_x, lw_valid, color="blue", label="Left wrist x")
            _plot_valid_segments(ax, t, lw_y, lw_valid, color="cyan", label="Left wrist y")
            _plot_valid_segments(ax, t, rw_x, rw_valid, color="red", label="Right wrist x")
            _plot_valid_segments(ax, t, rw_y, rw_valid, color="orange", label="Right wrist y")

            ax.set_title(f"Signer {signer}")
            ax.set_xlabel("Frame")
            ax.set_ylabel("Normalized coordinate")
            ax.legend(fontsize=7)

        fig.suptitle(f"Cross-signer trajectory: '{gloss}' (N1 normalized)", fontsize=14)
        fig.tight_layout()
        fig.savefig(gloss_dir / f"{gloss}_wrist_trajectories.png", dpi=150)
        plt.close(fig)
        logger.info(f"Saved trajectory plot for gloss '{gloss}'")

    logger.info("Cross-signer trajectory plots complete.")


def _plot_valid_segments(ax, t, values, valid_mask, **kwargs):
    """Plot line segments, breaking at invalid points (no connecting lines)."""
    t = np.asarray(t)
    values = np.asarray(values)
    valid = np.asarray(valid_mask).astype(bool)

    # Find contiguous valid segments
    segments = []
    start = None
    for i in range(len(valid)):
        if valid[i]:
            if start is None:
                start = i
        else:
            if start is not None:
                segments.append((start, i))
                start = None
    if start is not None:
        segments.append((start, len(valid)))

    for seg_start, seg_end in segments:
        ax.plot(t[seg_start:seg_end], values[seg_start:seg_end], **kwargs)


# ---------------------------------------------------------------------------
# Metrics comparison plot
# ---------------------------------------------------------------------------

def plot_metrics_comparison(metrics_n0, metrics_n1, figures_dir):
    """Bar chart comparing N0 and N1 metrics."""
    logger = logging.getLogger(__name__)

    # Select metrics to compare
    metric_names = [
        "gloss_silhouette",
        "signer_silhouette",
        "nn_same_gloss_ratio",
        "nn_same_signer_ratio",
        "intra_gloss_distance",
        "inter_gloss_distance",
        "intra_signer_distance",
        "inter_signer_distance",
    ]

    n0_vals = [metrics_n0.get(m, np.nan) for m in metric_names]
    n1_vals = [metrics_n1.get(m, np.nan) for m in metric_names]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    bars_n0 = ax.bar(x - width/2, n0_vals, width, label="N0 (S2a only)", color="steelblue")
    bars_n1 = ax.bar(x + width/2, n1_vals, width, label="N1 (S2b normalized)", color="coral")

    ax.set_ylabel("Value")
    ax.set_title("N0 vs N1: Quantitative Comparison Metrics")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in metric_names], fontsize=8)
    ax.legend()
    ax.axhline(y=0, color="black", linewidth=0.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "normalization_comparison_metrics.png", dpi=150)
    plt.close(fig)
    logger.info("Saved normalization_comparison_metrics.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="S2b visualization and metrics")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--skip-tsne", action="store_true", help="Skip t-SNE (slow)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples for PCA/t-SNE (overrides config)")
    parser.add_argument("--skip-trajectories", action="store_true",
                        help="Skip cross-signer trajectory plots")
    args = parser.parse_args()

    cfg = load_config(args.config)
    vis_cfg = cfg["visualization"]
    random_seed = vis_cfg["random_seed"]

    tables_dir = Path(cfg["output"]["tables_dir"])
    figures_dir = Path(cfg["output"]["figures_dir"])
    s2b_processed_dir = cfg["output"]["processed_dir"]
    s2a_processed_dir = cfg["input"]["s2a_processed_dir"]
    s2a_train_csv = cfg["input"]["s2a_train_csv"]
    s2b_train_csv = Path(s2b_processed_dir) / "train.csv"

    figures_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)

    max_samples = args.max_samples or vis_cfg["max_samples_for_tsne"]
    logger.info(f"Max samples for PCA/t-SNE: {max_samples}")

    # Load N0 (S2a) data
    logger.info("Loading N0 (S2a) sequences...")
    features_n0, metadata_n0, train_n0 = load_sequences(
        s2a_processed_dir, s2a_train_csv,
        max_samples=max_samples, random_seed=random_seed
    )
    logger.info(f"N0: {features_n0.shape[0]} sequences, feature dim={features_n0.shape[1]}")

    # Load N1 (S2b) data
    logger.info("Loading N1 (S2b) sequences...")
    if Path(s2b_train_csv).exists():
        features_n1, metadata_n1, train_n1 = load_sequences(
            s2b_processed_dir, s2b_train_csv,
            max_samples=max_samples, random_seed=random_seed
        )
    else:
        # Fallback: load directly from processed dir
        features_n1, metadata_n1, train_n1 = load_sequences(
            s2b_processed_dir, s2b_train_csv,
            max_samples=max_samples, random_seed=random_seed
        )
    logger.info(f"N1: {features_n1.shape[0]} sequences, feature dim={features_n1.shape[1]}")

    # Attach anchor stats for both N0 and N1. N0 train.csv does not contain
    # these fields, but shoulder_anchor_stats.csv records them for diagnostics.
    stats_path = tables_dir / "shoulder_anchor_stats.csv"
    if stats_path.exists():
        shoulder_stats = pd.read_csv(stats_path)
        metadata_n0 = attach_anchor_stats(metadata_n0, shoulder_stats, "n0")
        metadata_n1 = attach_anchor_stats(metadata_n1, shoulder_stats, "n1")
    else:
        logger.warning("shoulder_anchor_stats.csv not found; PC anchor correlations may be NaN")

    # Ensure same sample set
    n0_ids = set(metadata_n0["sequence_id"])
    n1_ids = set(metadata_n1["sequence_id"])
    common_ids = n0_ids & n1_ids
    logger.info(f"Common samples between N0 and N1: {len(common_ids)}")

    features_n0, metadata_n0, features_n1, metadata_n1, common_ids = align_by_sequence_id(
        features_n0, metadata_n0, features_n1, metadata_n1
    )
    logger.info(f"After alignment: N0={features_n0.shape[0]}, N1={features_n1.shape[0]}")

    # PCA
    logger.info("Running PCA on N0...")
    pca_n0, pca_model = run_pca(
        features_n0, n_components=vis_cfg["pca_n_components"], random_seed=random_seed
    )
    logger.info("Running PCA on N1...")
    pca_n1, _ = run_pca(
        features_n1, n_components=vis_cfg["pca_n_components"], random_seed=random_seed
    )

    # t-SNE
    tsne_n0 = None
    tsne_n1 = None
    if not args.skip_tsne:
        logger.info("Running t-SNE on N0...")
        tsne_n0 = run_tsne(
            pca_n0,
            perplexity=vis_cfg["tsne_perplexity"],
            n_iter=vis_cfg["tsne_n_iter"],
            random_seed=random_seed,
        )
        logger.info("Running t-SNE on N1...")
        tsne_n1 = run_tsne(
            pca_n1,
            perplexity=vis_cfg["tsne_perplexity"],
            n_iter=vis_cfg["tsne_n_iter"],
            random_seed=random_seed,
        )

    # Generate comparison plots
    logger.info("Generating N0 vs N1 comparison plots...")
    generate_comparison_plots(
        features_n0, metadata_n0, features_n1, metadata_n1,
        pca_n0, pca_n1, tsne_n0, tsne_n1,
        figures_dir, cfg,
    )

    # Compute metrics
    logger.info("Computing N0 metrics...")
    n0_metrics_dict = {
        "ref_width": metadata_n0["ref_width"],
        "shoulder_outlier_ratio": metadata_n0["shoulder_outlier_ratio"],
    }
    n0_labels = {
        "gloss": metadata_n0["gloss"],
        "signer": metadata_n0["signer"],
    }
    metrics_n0 = compute_all_metrics(
        pca_n0, n0_labels, n0_metrics_dict, random_seed=random_seed
    )

    logger.info("Computing N1 metrics...")
    n1_metrics_dict = {
        "ref_width": metadata_n1["ref_width"],
        "shoulder_outlier_ratio": metadata_n1["shoulder_outlier_ratio"],
    }
    n1_labels = {
        "gloss": metadata_n1["gloss"],
        "signer": metadata_n1["signer"],
    }
    metrics_n1 = compute_all_metrics(
        pca_n1, n1_labels, n1_metrics_dict, random_seed=random_seed
    )

    # Build comparison_metrics.csv
    comparison_rows = []
    for metric_name in sorted(set(list(metrics_n0.keys()) + list(metrics_n1.keys()))):
        comparison_rows.append({
            "metric": metric_name,
            "N0_S2a_only": metrics_n0.get(metric_name, np.nan),
            "N1_S2b_normalized": metrics_n1.get(metric_name, np.nan),
        })
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(tables_dir / "comparison_metrics.csv", index=False)
    logger.info("Saved comparison_metrics.csv")

    # Metrics bar chart
    plot_metrics_comparison(metrics_n0, metrics_n1, figures_dir)

    # Log key metrics
    logger.info("=== Key Metrics: N0 vs N1 ===")
    for name in ["gloss_silhouette", "signer_silhouette", "nn_same_gloss_ratio", "nn_same_signer_ratio"]:
        v0 = metrics_n0.get(name, np.nan)
        v1 = metrics_n1.get(name, np.nan)
        logger.info(f"  {name}: N0={v0:.4f}, N1={v1:.4f}")

    # Top overlap pairs (on N1 data)
    logger.info("Computing top overlap pairs on N1...")
    same_gloss_pairs, diff_gloss_pairs = find_top_overlap_pairs(
        pca_n1,
        metadata_n1["signer"],
        metadata_n1["gloss"],
        metadata_n1["sequence_id"],
        metadata_n1["signer"],
        n_pairs=50,
    )
    same_gloss_pairs.to_csv(tables_dir / "same_gloss_diff_signer_pairs_n1.csv", index=False)
    diff_gloss_pairs.to_csv(tables_dir / "diff_gloss_nearest_pairs_n1.csv", index=False)
    logger.info(f"Saved top overlap pairs: {len(same_gloss_pairs)} same-gloss, {len(diff_gloss_pairs)} diff-gloss")

    # Cross-signer trajectories
    if not args.skip_trajectories:
        logger.info("Generating cross-signer trajectory plots...")
        trajectory_glosses = cfg.get("trajectory_glosses", [])
        train_all = pd.read_csv(s2b_train_csv) if Path(s2b_train_csv).exists() else train_n1
        plot_cross_signer_trajectories(
            s2b_processed_dir, train_all, trajectory_glosses, figures_dir, cfg
        )

    logger.info("Visualization complete.")


if __name__ == "__main__":
    main()
