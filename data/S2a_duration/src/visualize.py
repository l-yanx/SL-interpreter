"""Visualization and reporting for S2a duration task.

Generates distribution plots, PCA/t-SNE visualizations, and correlation analysis.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import inspect

sys.path.insert(0, str(Path(__file__).resolve().parent))
from temporal_preprocess import (
    compute_valid_ratios, _is_empty_frame,
    V_LEFT_HAND, V_RIGHT_HAND, V_POSE, V_FACE,
)

DATA_ROOT = Path(__file__).resolve().parent.parent.parent
S2A_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path=None):
    if config_path is None:
        config_path = S2A_ROOT / "configs" / "S2a_duration.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_quality_report(tables_dir):
    return pd.read_csv(tables_dir / "quality_report.csv")


def load_processed_sequences(processed_dir, quality_report, max_samples=None, random_seed=42):
    """Load processed .npz files into a flat feature matrix for PCA/t-SNE.

    Returns:
        features: [N, target_len * V * C] float32
        metadata: dict of arrays (gloss, signer, etc.)
    """
    target_len = quality_report["target_len"].iloc[0]

    if max_samples and len(quality_report) > max_samples:
        rng = np.random.RandomState(random_seed)
        indices = rng.choice(len(quality_report), max_samples, replace=False)
        subset = quality_report.iloc[indices].reset_index(drop=True)
    else:
        subset = quality_report.reset_index(drop=True)

    n = len(subset)
    features = np.zeros((n, target_len * 124 * 3), dtype=np.float32)
    glosses = []
    signers = []
    seq_ids = []
    num_frames_raw = []
    num_frames_motion = []
    hand_valid = []
    empty_ratio = []
    low_quality = []
    motion_energy = []

    loaded = 0
    for i, (_, row) in enumerate(tqdm(subset.iterrows(), total=n, desc="Loading sequences")):
        npz_path = processed_dir / "sequences" / str(int(row["signer"])) / f"{int(row['sequence_id'])}.npz"

        if not npz_path.exists():
            continue

        try:
            data = np.load(npz_path)
            seq = data["sequence"]  # [T, V, C]
            # Note: masks are valid_mask, observed_support_mask, gap_interpolated_mask
            features[loaded] = seq.reshape(-1).astype(np.float32)
            glosses.append(row["gloss"])
            signers.append(row["signer"])
            seq_ids.append(row["sequence_id"])
            num_frames_raw.append(row["num_frames_raw"])
            num_frames_motion.append(row["num_frames_after_motion_trim"])
            hand_valid.append(row["either_hand_valid_ratio"])
            empty_ratio.append(row["empty_frame_ratio_raw"])
            low_quality.append(row["low_quality"])
            motion_energy.append(row["motion_energy_mean"])
            loaded += 1
        except Exception:
            continue

    features = features[:loaded]
    metadata = {
        "gloss": np.array(glosses),
        "signer": np.array(signers),
        "sequence_id": np.array(seq_ids),
        "num_frames_raw": np.array(num_frames_raw),
        "num_frames_after_motion_trim": np.array(num_frames_motion),
        "hand_valid_ratio": np.array(hand_valid),
        "empty_frame_ratio": np.array(empty_ratio),
        "low_quality": np.array(low_quality),
        "motion_energy_mean": np.array(motion_energy),
    }

    return features, metadata


# ---------------------------------------------------------------------------
# Distribution plots
# ---------------------------------------------------------------------------

def plot_distributions(quality_report, figures_dir):
    """Generate all distribution plots."""
    logger = logging.getLogger(__name__)

    # 1. Raw num_frames distribution
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    _plot_hist(axes[0, 0], quality_report["num_frames_raw"], "Raw num_frames distribution",
               "Number of frames", bins=80)
    _plot_hist(axes[0, 1], quality_report["num_frames_after_motion_trim"],
               "num_frames after motion trim", "Number of frames", bins=80)
    _plot_hist(axes[1, 0], quality_report["empty_frame_ratio_raw"],
               "Empty frame ratio (raw)", "Empty frame ratio", bins=50)
    _plot_hist(axes[1, 1], quality_report["either_hand_valid_ratio"],
               "Hand valid ratio (either hand)", "Hand valid ratio", bins=50)
    fig.tight_layout()
    fig.savefig(figures_dir / "distribution_overview.png", dpi=150)
    plt.close(fig)
    logger.info("Saved distribution_overview.png")

    # 2. max_empty_run distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    _plot_hist(axes[0], quality_report["max_empty_run_raw"], "Max empty run (raw)",
               "Max consecutive empty frames", bins=50)
    _plot_hist(axes[1], quality_report["max_empty_run_after_resample"],
               "Max empty run (after resample)", "Max consecutive empty frames", bins=50)
    fig.tight_layout()
    fig.savefig(figures_dir / "max_empty_run_distribution.png", dpi=150)
    plt.close(fig)
    logger.info("Saved max_empty_run_distribution.png")

    # 3. empty_frame_ratio_after_resample
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_hist(ax, quality_report["empty_frame_ratio_after_resample"],
               "Empty frame ratio after resample", "Empty frame ratio", bins=50)
    fig.tight_layout()
    fig.savefig(figures_dir / "empty_frame_ratio_after_resample.png", dpi=150)
    plt.close(fig)
    logger.info("Saved empty_frame_ratio_after_resample.png")

    # 4. Per-hand valid ratios
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    _plot_hist(axes[0, 0], quality_report["left_hand_valid_ratio"],
               "Left hand valid ratio", "Ratio", bins=50)
    _plot_hist(axes[0, 1], quality_report["right_hand_valid_ratio"],
               "Right hand valid ratio", "Ratio", bins=50)
    _plot_hist(axes[1, 0], quality_report["pose_valid_ratio"],
               "Pose valid ratio", "Ratio", bins=50)
    _plot_hist(axes[1, 1], quality_report["face_valid_ratio"],
               "Face valid ratio", "Ratio", bins=50)
    fig.tight_layout()
    fig.savefig(figures_dir / "per_group_valid_ratios.png", dpi=150)
    plt.close(fig)
    logger.info("Saved per_group_valid_ratios.png")

    # 5. Motion energy distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    _plot_hist(axes[0], quality_report["motion_energy_mean"],
               "Mean motion energy", "Energy", bins=50)
    _plot_hist(axes[1], quality_report["motion_energy_max"],
               "Max motion energy", "Energy", bins=50)
    fig.tight_layout()
    fig.savefig(figures_dir / "motion_energy_distribution.png", dpi=150)
    plt.close(fig)
    logger.info("Saved motion_energy_distribution.png")

    # 6. Low quality count
    fig, ax = plt.subplots(figsize=(8, 5))
    lq_counts = quality_report["low_quality"].value_counts()
    ax.bar(["Normal", "Low Quality"], [lq_counts.get(False, 0), lq_counts.get(True, 0)],
           color=["steelblue", "coral"])
    ax.set_title("Low quality sample count")
    ax.set_ylabel("Number of samples")
    for i, v in enumerate([lq_counts.get(False, 0), lq_counts.get(True, 0)]):
        ax.text(i, v + 50, str(v), ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "low_quality_count.png", dpi=150)
    plt.close(fig)
    logger.info("Saved low_quality_count.png")


def _plot_hist(ax, data, title, xlabel, bins=50):
    """Helper for histogram plot."""
    valid = data.dropna() if hasattr(data, "dropna") else data[np.isfinite(data)]
    ax.hist(valid, bins=bins, color="steelblue", edgecolor="white", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.axvline(valid.median(), color="red", linestyle="--", linewidth=1.5, label=f"median={valid.median():.2f}")
    ax.axvline(valid.mean(), color="orange", linestyle="--", linewidth=1.5, label=f"mean={valid.mean():.2f}")
    ax.legend(fontsize=8)


# ---------------------------------------------------------------------------
# PCA / t-SNE
# ---------------------------------------------------------------------------

def run_pca_tsne(features, metadata, figures_dir, cfg):
    """Run PCA and t-SNE and generate colored plots."""
    logger = logging.getLogger(__name__)
    vis_cfg = cfg["visualization"]
    random_seed = vis_cfg["random_seed"]

    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    n = features.shape[0]
    logger.info(f"Running PCA on {n} samples, feature dim={features.shape[1]}")

    # Standardize
    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(features)

    # PCA
    n_components = min(vis_cfg["pca_n_components"], n - 1, features.shape[1])
    pca = PCA(n_components=n_components, random_state=random_seed)
    pca_result = pca.fit_transform(feat_scaled)
    logger.info(f"PCA explained variance (top 5): {pca.explained_variance_ratio_[:5]}")

    pc1 = pca_result[:, 0]
    pc2 = pca_result[:, 1]

    # PCA plots colored by various variables
    color_schemes = [
        ("gloss", metadata["gloss"], "categorical"),
        ("signer", metadata["signer"], "categorical"),
        ("num_frames_raw", metadata["num_frames_raw"], "continuous"),
        ("num_frames_after_motion_trim", metadata["num_frames_after_motion_trim"], "continuous"),
        ("hand_valid_ratio", metadata["hand_valid_ratio"], "continuous"),
        ("empty_frame_ratio", metadata["empty_frame_ratio"], "continuous"),
        ("low_quality", metadata["low_quality"], "binary"),
    ]

    for var_name, values, ctype in color_schemes:
        fig, ax = plt.subplots(figsize=(12, 8))
        if ctype == "categorical":
            unique_vals = np.unique(values)
            cmap = plt.cm.tab20 if len(unique_vals) <= 20 else plt.cm.gist_ncar
            for i, val in enumerate(unique_vals):
                mask = values == val
                ax.scatter(pc1[mask], pc2[mask], s=2, alpha=0.6,
                          color=cmap(i / max(len(unique_vals), 1)), label=str(val))
            if len(unique_vals) <= 25:
                ax.legend(markerscale=5, fontsize=6, loc="upper right",
                         bbox_to_anchor=(1.15, 1.0))
        elif ctype == "binary":
            for val, color, label in [(False, "steelblue", "Normal"), (True, "coral", "Low Quality")]:
                mask = values == val
                ax.scatter(pc1[mask], pc2[mask], s=2, alpha=0.6, color=color, label=label)
            ax.legend(markerscale=5)
        else:
            sc = ax.scatter(pc1, pc2, s=2, c=values, cmap="viridis", alpha=0.6)
            plt.colorbar(sc, ax=ax, label=var_name)

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.3f})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.3f})")
        ax.set_title(f"PCA: PC1 vs PC2 colored by {var_name}")
        fig.tight_layout()
        safe_name = var_name.replace("/", "_")
        fig.savefig(figures_dir / f"pca_{safe_name}.png", dpi=150)
        plt.close(fig)
        logger.info(f"Saved pca_{safe_name}.png")

    # PC1/PC2 correlation analysis
    corr_vars = {
        "num_frames_raw": metadata["num_frames_raw"],
        "hand_valid_ratio": metadata["hand_valid_ratio"],
        "empty_frame_ratio": metadata["empty_frame_ratio"],
        "motion_energy_mean": metadata["motion_energy_mean"],
    }

    correlations = {}
    for name, values in corr_vars.items():
        valid = np.isfinite(values)
        correlations[f"corr(PC1, {name})"] = np.corrcoef(pc1[valid], values[valid])[0, 1]
        correlations[f"corr(PC2, {name})"] = np.corrcoef(pc2[valid], values[valid])[0, 1]

    logger.info("PC correlation analysis:")
    for k, v in correlations.items():
        logger.info(f"  {k}: {v:.4f}")

    # Save correlations to CSV
    corr_df = pd.DataFrame([correlations])
    corr_df.to_csv(figures_dir.parent / "tables" / "pca_correlations.csv", index=False)
    logger.info("Saved pca_correlations.csv")

    # t-SNE
    tsne_perplexity = min(vis_cfg["tsne_perplexity"], (n - 1) // 3)
    logger.info(f"Running t-SNE with perplexity={tsne_perplexity}...")
    tsne_kwargs = {
        "n_components": 2,
        "perplexity": tsne_perplexity,
        "random_state": random_seed,
        "n_jobs": -1,
    }
    # scikit-learn renamed n_iter to max_iter in newer releases.
    if "max_iter" in inspect.signature(TSNE).parameters:
        tsne_kwargs["max_iter"] = vis_cfg["tsne_n_iter"]
    else:
        tsne_kwargs["n_iter"] = vis_cfg["tsne_n_iter"]
    tsne = TSNE(**tsne_kwargs)
    tsne_result = tsne.fit_transform(pca_result[:, :50] if pca_result.shape[1] > 50 else pca_result)

    # t-SNE plots
    for var_name, values, ctype in color_schemes:
        fig, ax = plt.subplots(figsize=(12, 8))
        if ctype == "categorical":
            unique_vals = np.unique(values)
            cmap = plt.cm.tab20 if len(unique_vals) <= 20 else plt.cm.gist_ncar
            for i, val in enumerate(unique_vals):
                mask = values == val
                ax.scatter(tsne_result[mask, 0], tsne_result[mask, 1], s=2,
                          alpha=0.6, color=cmap(i / max(len(unique_vals), 1)), label=str(val))
            if len(unique_vals) <= 25:
                ax.legend(markerscale=5, fontsize=6, loc="upper right",
                         bbox_to_anchor=(1.15, 1.0))
        elif ctype == "binary":
            for val, color, label in [(False, "steelblue", "Normal"), (True, "coral", "Low Quality")]:
                mask = values == val
                ax.scatter(tsne_result[mask, 0], tsne_result[mask, 1], s=2,
                          alpha=0.6, color=color, label=label)
            ax.legend(markerscale=5)
        else:
            sc = ax.scatter(tsne_result[:, 0], tsne_result[:, 1], s=2,
                          c=values, cmap="viridis", alpha=0.6)
            plt.colorbar(sc, ax=ax, label=var_name)

        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_title(f"t-SNE colored by {var_name}")
        fig.tight_layout()
        safe_name = var_name.replace("/", "_")
        fig.savefig(figures_dir / f"tsne_{safe_name}.png", dpi=150)
        plt.close(fig)
        logger.info(f"Saved tsne_{safe_name}.png")

    # Save PCA and t-SNE results for later use
    np.savez(
        figures_dir / "embedding_results.npz",
        pca_result=pca_result.astype(np.float32),
        tsne_result=tsne_result.astype(np.float32),
        pca_explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
    )
    logger.info("Saved embedding_results.npz")

    return pca_result, tsne_result, correlations


# ---------------------------------------------------------------------------
# Comparison plots: before vs after
# ---------------------------------------------------------------------------

def plot_before_after_comparison(quality_report, figures_dir):
    """Plot before/after comparison of duration distribution."""
    logger = logging.getLogger(__name__)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Raw duration
    _plot_hist(axes[0], quality_report["num_frames_raw"],
               "Raw num_frames", "Frames", bins=80)

    # After motion trim
    _plot_hist(axes[1], quality_report["num_frames_after_motion_trim"],
               "After motion trim", "Frames", bins=80)

    # After resample (all same length)
    target_len = quality_report["target_len"].iloc[0]
    axes[2].bar([target_len], [len(quality_report)], color="steelblue", width=2)
    axes[2].set_title(f"After resample (all T={target_len})")
    axes[2].set_xlabel("Frames")
    axes[2].set_ylabel("Count")

    fig.suptitle("Duration: Before vs After Processing", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "duration_before_after.png", dpi=150)
    plt.close(fig)
    logger.info("Saved duration_before_after.png")


def main():
    parser = argparse.ArgumentParser(description="S2a visualization and reporting")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--skip-tsne", action="store_true", help="Skip t-SNE (slow)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples for PCA/t-SNE (overrides config)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tables_dir = Path(cfg["output"]["tables_dir"])
    figures_dir = Path(cfg["output"]["figures_dir"])
    processed_dir = Path(cfg["output"]["processed_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)

    # Load quality report
    quality_report = load_quality_report(tables_dir)
    logger.info(f"Loaded quality_report: {len(quality_report)} samples")
    logger.info(f"Low quality: {quality_report['low_quality'].sum()} / {len(quality_report)}")

    # Distribution plots
    logger.info("Generating distribution plots...")
    plot_distributions(quality_report, figures_dir)

    # Before/after comparison
    logger.info("Generating before/after comparison...")
    plot_before_after_comparison(quality_report, figures_dir)

    # PCA / t-SNE
    max_samples = args.max_samples or cfg["visualization"]["max_samples_for_tsne"]
    logger.info(f"Loading processed sequences for PCA/t-SNE (max {max_samples} samples)...")
    features, metadata = load_processed_sequences(
        processed_dir, quality_report, max_samples=max_samples,
        random_seed=cfg["visualization"]["random_seed"]
    )
    logger.info(f"Loaded {features.shape[0]} sequences, feature dim={features.shape[1]}")

    logger.info("Running PCA and t-SNE...")
    run_pca_tsne(features, metadata, figures_dir, cfg)

    logger.info("Visualization complete.")


if __name__ == "__main__":
    main()
