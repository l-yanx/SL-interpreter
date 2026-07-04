#!/usr/bin/env python3
"""Plot PCA and t-SNE for Kaggle ASL raw and fully preprocessed landmarks."""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
S2A_SRC = ROOT / "data" / "S2a_duration" / "src"
sys.path.insert(0, str(S2A_SRC))

from temporal_preprocess import assemble_sequence_from_parquet  # noqa: E402


def balanced_sample(meta: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    """Return a roughly class-balanced subset by sign."""
    rng = np.random.RandomState(seed)
    per_sign = max(1, int(np.ceil(max_samples / meta["sign"].nunique())))
    pieces = []
    for _, group in meta.groupby("sign", sort=True):
        n = min(len(group), per_sign)
        pieces.append(group.sample(n=n, random_state=int(rng.randint(0, 2**31 - 1))))
    sampled = pd.concat(pieces, ignore_index=True)
    if len(sampled) > max_samples:
        sampled = sampled.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def raw_stat_features(seq: np.ndarray, observed_mask: np.ndarray) -> np.ndarray:
    """Build fixed-size raw features without temporal preprocessing."""
    finite = np.isfinite(seq)
    safe = np.where(finite, seq, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(safe, axis=0)
        std = np.nanstd(safe, axis=0)
    first = first_last_finite(safe, first=True)
    last = first_last_finite(safe, first=False)
    valid_ratio = observed_mask.mean(axis=0)[:, None]
    feat = np.concatenate(
        [
            np.nan_to_num(mean, nan=0.0),
            np.nan_to_num(std, nan=0.0),
            np.nan_to_num(first, nan=0.0),
            np.nan_to_num(last, nan=0.0),
            valid_ratio.astype(np.float32),
        ],
        axis=1,
    )
    return feat.reshape(-1).astype(np.float32)


def first_last_finite(seq: np.ndarray, first: bool) -> np.ndarray:
    out = np.full(seq.shape[1:], np.nan, dtype=np.float32)
    indices = range(seq.shape[0]) if first else range(seq.shape[0] - 1, -1, -1)
    missing = np.ones(seq.shape[1], dtype=bool)
    for i in indices:
        frame = seq[i]
        valid = np.isfinite(frame).all(axis=1) & missing
        if valid.any():
            out[valid] = frame[valid]
            missing[valid] = False
        if not missing.any():
            break
    return out


def load_raw_features(meta: pd.DataFrame, kaggle_root: Path) -> np.ndarray:
    features = []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Raw parquet"):
        df = pd.read_parquet(kaggle_root / row["path"])
        seq, observed_mask, _ = assemble_sequence_from_parquet(df)
        features.append(raw_stat_features(seq, observed_mask))
    return np.vstack(features)


def load_preprocessed_features(meta: pd.DataFrame, processed_root: Path) -> np.ndarray:
    features = []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="S2b npz"):
        npz_path = (
            processed_root
            / "sequences"
            / str(int(row["participant_id"]))
            / f"{int(row['sequence_id'])}.npz"
        )
        data = np.load(npz_path)
        features.append(data["sequence"].reshape(-1).astype(np.float32))
    return np.vstack(features)


def run_embedding(features: np.ndarray, seed: int, perplexity: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = StandardScaler().fit_transform(features)
    n_components = min(50, x.shape[0] - 1, x.shape[1])
    pca_full = PCA(n_components=n_components, random_state=seed).fit_transform(x)
    pca2 = pca_full[:, :2]

    tsne_kwargs = {
        "n_components": 2,
        "perplexity": min(perplexity, max(5, (x.shape[0] - 1) / 3)),
        "init": "pca",
        "learning_rate": "auto",
        "random_state": seed,
    }
    if "max_iter" in inspect.signature(TSNE).parameters:
        tsne_kwargs["max_iter"] = 1000
    else:
        tsne_kwargs["n_iter"] = 1000
    tsne2 = TSNE(**tsne_kwargs).fit_transform(pca_full)
    return pca2.astype(np.float32), tsne2.astype(np.float32), pca_full.astype(np.float32)


def plot(coords: np.ndarray, values: np.ndarray, title: str, out_path: Path, label: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=8, cmap="tab20", alpha=0.72, linewidths=0)
    fig.colorbar(sc, ax=ax, label=label)
    ax.set_title(title)
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_plots(prefix: str, pca2: np.ndarray, tsne2: np.ndarray, meta: pd.DataFrame, output_dir: Path) -> None:
    sign_ids = LabelEncoder().fit_transform(meta["sign"].astype(str))
    signer_ids = LabelEncoder().fit_transform(meta["participant_id"].astype(str))
    plot(pca2, sign_ids, f"{prefix} PCA by sign", output_dir / f"{prefix.lower()}_pca_by_sign.png", "sign id")
    plot(tsne2, sign_ids, f"{prefix} t-SNE by sign", output_dir / f"{prefix.lower()}_tsne_by_sign.png", "sign id")
    plot(
        pca2,
        signer_ids,
        f"{prefix} PCA by participant",
        output_dir / f"{prefix.lower()}_pca_by_participant.png",
        "participant id",
    )
    plot(
        tsne2,
        signer_ids,
        f"{prefix} t-SNE by participant",
        output_dir / f"{prefix.lower()}_tsne_by_participant.png",
        "participant id",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kaggle-root", type=Path, default=ROOT / "data" / "asl-signs")
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=ROOT / "data" / "S2b_normalization" / "processed" / "selected_signs_T64_norm_shoulder",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figure")
    parser.add_argument("--max-samples", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0)
    args = parser.parse_args()

    meta = pd.read_csv(args.kaggle_root / "train.csv")
    meta = balanced_sample(meta, args.max_samples, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_features = load_raw_features(meta, args.kaggle_root)
    pre_features = load_preprocessed_features(meta, args.processed_root)

    raw_pca, raw_tsne, raw_pca_full = run_embedding(raw_features, args.seed, args.perplexity)
    pre_pca, pre_tsne, pre_pca_full = run_embedding(pre_features, args.seed, args.perplexity)

    make_plots("kaggle_raw", raw_pca, raw_tsne, meta, args.output_dir)
    make_plots("kaggle_preprocessed", pre_pca, pre_tsne, meta, args.output_dir)

    np.savez_compressed(
        args.output_dir / "kaggle_raw_preprocessed_pca_tsne_results.npz",
        sequence_id=meta["sequence_id"].to_numpy(),
        participant_id=meta["participant_id"].to_numpy(),
        sign=meta["sign"].astype(str).to_numpy(),
        raw_pca=raw_pca,
        raw_tsne=raw_tsne,
        raw_pca_full=raw_pca_full,
        preprocessed_pca=pre_pca,
        preprocessed_tsne=pre_tsne,
        preprocessed_pca_full=pre_pca_full,
    )
    meta.to_csv(args.output_dir / "kaggle_pca_tsne_sample_metadata.csv", index=False)
    print(f"saved {len(meta)} sampled sequences to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
