"""PCA/t-SNE visualizations for S2b mask arrays.

Creates embeddings for valid_mask, observed_support_mask, and
gap_interpolated_mask using flattened [64, 124] binary mask features.
"""

import argparse
import inspect
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

S2B_ROOT = Path(__file__).resolve().parent.parent


MASK_KEYS = [
    "valid_mask",
    "observed_support_mask",
    "gap_interpolated_mask",
]


def load_config(config_path=None):
    if config_path is None:
        config_path = S2B_ROOT / "configs" / "S2b_normalization.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def resolve_path(path):
    path = Path(str(path))
    if path.exists():
        return path
    alt = Path.cwd() / path
    if alt.exists():
        return alt
    return path


def load_mask_features(train_csv, mask_key, max_samples=None, random_seed=42):
    train_df = pd.read_csv(train_csv)
    if max_samples and len(train_df) > max_samples:
        rng = np.random.RandomState(random_seed)
        indices = rng.choice(len(train_df), max_samples, replace=False)
        subset = train_df.iloc[indices].reset_index(drop=True)
    else:
        subset = train_df.reset_index(drop=True)

    features = np.zeros((len(subset), 64 * 124), dtype=np.float32)
    glosses = []
    signers = []
    seq_ids = []
    loaded = 0

    for _, row in tqdm(subset.iterrows(), total=len(subset), desc=f"Loading {mask_key}"):
        npz_path = resolve_path(row["processed_path"])
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        if mask_key not in data:
            raise KeyError(f"{npz_path} missing {mask_key}")
        mask = data[mask_key]
        if mask.shape != (64, 124):
            raise ValueError(f"{npz_path} {mask_key} shape {mask.shape} != (64, 124)")
        features[loaded] = mask.astype(np.float32).reshape(-1)
        glosses.append(row["sign"])
        signers.append(row["participant_id"])
        seq_ids.append(row["sequence_id"])
        loaded += 1

    metadata = {
        "gloss": np.array(glosses),
        "signer": np.array(signers),
        "sequence_id": np.array(seq_ids),
    }
    return features[:loaded], metadata


def run_pca(features, n_components=50, random_seed=42):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    n_comp = min(n_components, features.shape[0] - 1, features.shape[1])
    pca = PCA(n_components=n_comp, random_state=random_seed)
    result = pca.fit_transform(scaled)
    return result, pca


def run_tsne(pca_result, perplexity=30, n_iter=1000, random_seed=42):
    from sklearn.manifold import TSNE

    n = pca_result.shape[0]
    perplexity = min(perplexity, max(5, (n - 1) // 3))
    kwargs = {
        "n_components": 2,
        "perplexity": perplexity,
        "random_state": random_seed,
        "n_jobs": -1,
    }
    if "max_iter" in inspect.signature(TSNE).parameters:
        kwargs["max_iter"] = n_iter
    else:
        kwargs["n_iter"] = n_iter
    return TSNE(**kwargs).fit_transform(
        pca_result[:, :50] if pca_result.shape[1] > 50 else pca_result
    )


def plot_embedding(points, values, title, out_path):
    fig, ax = plt.subplots(figsize=(12, 8))
    unique_vals = np.unique(values)
    cmap = plt.cm.tab20 if len(unique_vals) <= 20 else plt.cm.gist_ncar
    for i, val in enumerate(unique_vals):
        mask = values == val
        ax.scatter(
            points[mask, 0],
            points[mask, 1],
            s=2,
            alpha=0.65,
            color=cmap(i / max(len(unique_vals), 1)),
            label=str(val),
        )
    if len(unique_vals) <= 25:
        ax.legend(markerscale=5, fontsize=6, loc="upper right", bbox_to_anchor=(1.15, 1.0))
    ax.set_title(title)
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="PCA/t-SNE for S2b mask arrays")
    parser.add_argument("--config", type=str, default=None, help="Path to S2b YAML config")
    parser.add_argument("--max-samples", type=int, default=None, help="Override visualization sample count")
    parser.add_argument("--skip-tsne", action="store_true", help="Skip t-SNE")
    args = parser.parse_args()

    cfg = load_config(args.config)
    vis_cfg = cfg["visualization"]
    random_seed = vis_cfg["random_seed"]
    max_samples = args.max_samples or vis_cfg["max_samples_for_tsne"]

    processed_dir = Path(cfg["output"]["processed_dir"])
    train_csv = processed_dir / "train.csv"
    figures_dir = Path(cfg["output"]["figures_dir"]) / "mask_embeddings"
    tables_dir = Path(cfg["output"]["tables_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger(__name__)

    summary_rows = []
    for mask_key in MASK_KEYS:
        logger.info("Processing %s", mask_key)
        features, metadata = load_mask_features(
            train_csv, mask_key, max_samples=max_samples, random_seed=random_seed
        )
        logger.info("%s feature matrix: %s", mask_key, features.shape)

        pca_result, pca = run_pca(
            features, n_components=vis_cfg["pca_n_components"], random_seed=random_seed
        )
        tsne_result = None if args.skip_tsne else run_tsne(
            pca_result,
            perplexity=vis_cfg["tsne_perplexity"],
            n_iter=vis_cfg["tsne_n_iter"],
            random_seed=random_seed,
        )

        mask_dir = figures_dir / mask_key
        mask_dir.mkdir(parents=True, exist_ok=True)

        plot_embedding(
            pca_result[:, :2],
            metadata["gloss"],
            f"{mask_key}: PCA by gloss",
            mask_dir / f"{mask_key}_pca_by_gloss.png",
        )
        plot_embedding(
            pca_result[:, :2],
            metadata["signer"],
            f"{mask_key}: PCA by signer",
            mask_dir / f"{mask_key}_pca_by_signer.png",
        )
        if tsne_result is not None:
            plot_embedding(
                tsne_result,
                metadata["gloss"],
                f"{mask_key}: t-SNE by gloss",
                mask_dir / f"{mask_key}_tsne_by_gloss.png",
            )
            plot_embedding(
                tsne_result,
                metadata["signer"],
                f"{mask_key}: t-SNE by signer",
                mask_dir / f"{mask_key}_tsne_by_signer.png",
            )

        np.savez_compressed(
            mask_dir / f"{mask_key}_embedding_results.npz",
            pca_result=pca_result.astype(np.float32),
            tsne_result=(
                tsne_result.astype(np.float32)
                if tsne_result is not None
                else np.zeros((0, 2), dtype=np.float32)
            ),
            sequence_id=metadata["sequence_id"],
            signer=metadata["signer"],
            gloss=metadata["gloss"],
        )

        summary_rows.append({
            "mask_key": mask_key,
            "num_samples": int(features.shape[0]),
            "feature_dim": int(features.shape[1]),
            "mask_mean": float(features.mean()),
            "mask_std": float(features.std()),
            "pca_explained_var_pc1": float(pca.explained_variance_ratio_[0]),
            "pca_explained_var_pc2": float(pca.explained_variance_ratio_[1]),
            "pca_explained_var_top10": float(pca.explained_variance_ratio_[:10].sum()),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(tables_dir / "mask_embedding_summary.csv", index=False)
    logger.info("Saved %s", tables_dir / "mask_embedding_summary.csv")


if __name__ == "__main__":
    main()
