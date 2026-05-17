"""S1 Parts 2-7: Feature extraction, gloss overlap, intra-class variance,
duration analysis, signer imbalance, signer clustering, normalization sensitivity.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import (
    TRAIN_CSV, SELECTED_SIGNS, S1_ROOT, LANDMARK_GROUPS, EXPECTED_LANDMARKS,
    load_parquet, pivot_landmarks, get_landmark_group_columns,
    safe_stats_with_missing, safe_stats_fields,
    mask_aware_euclidean, mask_aware_cosine,
)

try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

S1_FIGURES = S1_ROOT / "figures"
S1_TABLES = S1_ROOT / "tables"


# =====================================================================
# Feature extraction (shared)
# =====================================================================

def extract_simple_features(df_raw):
    """Extract a concise set of features from a parquet file.

    Returns dict with per-group coordinate stats, velocity, and motion energy.
    """
    pivot, n_frames, expected, actual_points = pivot_landmarks(df_raw)

    features = {"num_frames": n_frames}

    for group_name, lm_indices in LANDMARK_GROUPS.items():
        cols = get_landmark_group_columns(pivot, group_name)
        if cols:
            vals = pivot[cols].values.reshape(-1)
        else:
            vals = np.array([])
        stats = safe_stats_with_missing(vals)
        for k, v in safe_stats_fields(f"{group_name}", stats).items():
            features[k] = v

        # Velocity
        if cols and n_frames > 1:
            diffs = np.diff(pivot[cols].values, axis=0)
            vel = np.sqrt((diffs ** 2).sum(axis=1))
            vstats = safe_stats_with_missing(vel)
        else:
            vstats = {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                      "valid_count": 0, "missing_count": 0, "valid_ratio": 0.0,
                      "missing_ratio": 1.0, "all_missing": 1}
        for k, v in safe_stats_fields(f"{group_name}_vel", vstats).items():
            features[k] = v

    # Motion energy
    all_cols = []
    for gn in LANDMARK_GROUPS:
        all_cols.extend(get_landmark_group_columns(pivot, gn))
    if all_cols and n_frames > 1:
        diffs = np.diff(pivot[all_cols].values, axis=0)
        energy = np.sqrt((diffs ** 2).sum(axis=1))
        e_stats = safe_stats_with_missing(energy)
    else:
        e_stats = {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                   "valid_count": 0, "missing_count": 0, "valid_ratio": 0.0,
                   "missing_ratio": 1.0, "all_missing": 1}
    for k, v in safe_stats_fields("motion_energy", e_stats).items():
        features[k] = v

    return features


def build_feature_matrix(meta, missingness, max_samples=None, quality_filter=None):
    """Extract features for samples. Returns DataFrame + numeric matrix."""
    merged = meta.merge(missingness[["path", "quality_bucket"]], on="path")
    if quality_filter:
        merged = merged[merged["quality_bucket"].isin(quality_filter)]

    if max_samples and len(merged) > max_samples:
        merged = merged.sample(n=max_samples, random_state=42)

    rows = []
    for _, row in merged.iterrows():
        try:
            df_raw = load_parquet(row["file_path"])
            feats = extract_simple_features(df_raw)
            feats["participant_id"] = row["participant_id"]
            feats["sequence_id"] = row["sequence_id"]
            feats["sign"] = row["sign"]
            feats["quality_bucket"] = row["quality_bucket"]
            rows.append(feats)
        except Exception:
            pass

    result = pd.DataFrame(rows)
    # Identify numeric columns for feature matrix
    numeric_cols = [c for c in result.columns
                    if c not in ("participant_id", "sequence_id", "sign", "quality_bucket")
                    and result[c].dtype in (float, int)]
    # Drop all-NaN columns
    numeric_cols = [c for c in numeric_cols if result[c].notna().any()]
    return result, numeric_cols


def prepare_feature_array(feature_df, numeric_cols):
    """Prepare feature array for ML: fill NaN, drop near-constant cols, standardize."""
    X = feature_df[numeric_cols].copy()
    # Fill NaN with column median of valid values
    for col in X.columns:
        col_median = X[col].median()
        if np.isfinite(col_median):
            X[col] = X[col].fillna(col_median)
        else:
            X[col] = X[col].fillna(0.0)
    # Replace remaining infs
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # Drop near-constant columns (std < 1e-8) and columns with >95% identical values
    valid_cols = []
    for col in X.columns:
        std = X[col].std()
        if std < 1e-8:
            continue
        # Drop if >95% of values are identical
        val_counts = X[col].value_counts()
        if val_counts.iloc[0] / len(X) > 0.95:
            continue
        valid_cols.append(col)
    X_filtered = X[valid_cols]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_filtered)
    return X_scaled, scaler, valid_cols


# =====================================================================
# Part 2: Gloss Overlap Analysis
# =====================================================================

def run_part2_gloss_overlap(feature_df, numeric_cols, X_scaled):
    """Compute inter-gloss and intra-gloss distances, find overlap pairs."""
    print("\n=== Part 2: Gloss Overlap Analysis ===")

    glosses = sorted(feature_df["sign"].unique())
    n_gloss = len(glosses)

    # Compute gloss centroids
    centroids = {}
    intra_dists = {}
    for g in glosses:
        mask = feature_df["sign"] == g
        g_X = X_scaled[mask]
        centroids[g] = g_X.mean(axis=0)
        if len(g_X) > 1:
            from sklearn.metrics import pairwise_distances
            d = pairwise_distances(g_X).mean()
            intra_dists[g] = d
        else:
            intra_dists[g] = 0.0

    # Inter-gloss centroid distances
    gloss_list = list(glosses)
    overlap_pairs = []
    for i in range(n_gloss):
        for j in range(i + 1, n_gloss):
            gi, gj = gloss_list[i], gloss_list[j]
            d = np.sqrt(((centroids[gi] - centroids[gj]) ** 2).sum())
            intra_avg = (intra_dists[gi] + intra_dists[gj]) / 2
            overlap_ratio = d / intra_avg if intra_avg > 0 else np.inf
            overlap_pairs.append({
                "gloss_a": gi, "gloss_b": gj,
                "centroid_distance": d,
                "intra_distance_a": intra_dists[gi],
                "intra_distance_b": intra_dists[gj],
                "overlap_ratio": overlap_ratio,
                "samples_a": (feature_df["sign"] == gi).sum(),
                "samples_b": (feature_df["sign"] == gj).sum(),
            })

    pairs_df = pd.DataFrame(overlap_pairs).sort_values("overlap_ratio")
    out = S1_TABLES / "raw_feature_overlap_pairs.csv"
    pairs_df.to_csv(out, index=False)
    print(f"  Saved: {out} ({len(pairs_df)} pairs)")

    # Top overlap pairs
    top_overlap = pairs_df.head(20)
    print("  Top-5 closest gloss pairs:")
    for _, r in top_overlap.head(5).iterrows():
        print(f"    {r['gloss_a']} vs {r['gloss_b']}: centroid_dist={r['centroid_distance']:.3f}, "
              f"overlap_ratio={r['overlap_ratio']:.3f}")

    # Visualize top overlap pairs
    fig, axes = plt.subplots(4, 3, figsize=(16, 18))
    for idx, (_, pair_row) in enumerate(top_overlap.head(12).iterrows()):
        ax = axes[idx // 3, idx % 3]
        ga, gb = pair_row["gloss_a"], pair_row["gloss_b"]

        mask_a = feature_df["sign"] == ga
        mask_b = feature_df["sign"] == gb

        # Use first 2 PCA components for scatter
        pca = PCA(n_components=2)
        subset = X_scaled[mask_a | mask_b]
        sub_pca = pca.fit_transform(subset)
        n_a = mask_a.sum()
        ax.scatter(sub_pca[:n_a, 0], sub_pca[:n_a, 1], alpha=0.5, s=10, label=f"{ga} ({n_a})")
        ax.scatter(sub_pca[n_a:, 0], sub_pca[n_a:, 1], alpha=0.5, s=10, label=f"{gb} ({pair_row['samples_b']})")
        ax.set_title(f"{ga} vs {gb}\ndist={pair_row['centroid_distance']:.3f} overlap={pair_row['overlap_ratio']:.3f}", fontsize=9)
        ax.legend(fontsize=7)

    fig.tight_layout()
    out_dir = S1_FIGURES / "gloss_overlap"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "top_overlap_pairs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure: gloss_overlap/top_overlap_pairs.png")

    return pairs_df


# =====================================================================
# Part 3: Intra-class Variance
# =====================================================================

def run_part3_intra_class_variance(feature_df, numeric_cols, X_scaled):
    """Analyze intra-class variance, dimensionality reduction by gloss and signer."""
    print("\n=== Part 3: Intra-class Variance ===")

    glosses = sorted(feature_df["sign"].unique())

    # Per-gloss variance statistics
    variance_rows = []
    for g in glosses:
        mask = feature_df["sign"] == g
        g_X = X_scaled[mask]
        signers = feature_df.loc[mask, "participant_id"].unique()

        # Trajectory variance: use motion_energy_std as proxy
        me_std_col = "motion_energy_std"
        me_std = feature_df.loc[mask, me_std_col].mean() if me_std_col in feature_df.columns else np.nan

        # Duration variance
        dur = feature_df.loc[mask, "num_frames"]
        dur_var = dur.std() / dur.mean() if dur.mean() > 0 else np.nan

        # Signer variance: mean pairwise distance between signer centroids
        signer_centroids = {}
        for s in signers:
            s_mask = (feature_df["sign"] == g) & (feature_df["participant_id"] == s)
            s_X = X_scaled[s_mask]
            if len(s_X) > 0:
                signer_centroids[s] = s_X.mean(axis=0)

        signer_dist = 0.0
        if len(signer_centroids) > 1:
            dists = []
            s_keys = list(signer_centroids.keys())
            for i in range(len(s_keys)):
                for j in range(i + 1, len(s_keys)):
                    d = np.sqrt(((signer_centroids[s_keys[i]] - signer_centroids[s_keys[j]]) ** 2).sum())
                    dists.append(d)
            signer_dist = np.mean(dists) if dists else 0.0

        # Pairwise sample distance
        if mask.sum() > 1:
            from sklearn.metrics import pairwise_distances
            intra_dist = pairwise_distances(g_X).mean()
        else:
            intra_dist = 0.0

        variance_rows.append({
            "sign": g,
            "num_samples": mask.sum(),
            "num_signers": len(signers),
            "intra_distance": intra_dist,
            "signer_centroid_distance": signer_dist,
            "duration_cv": dur_var,
            "motion_energy_std_mean": me_std,
        })

    var_df = pd.DataFrame(variance_rows).sort_values("intra_distance", ascending=False)
    out = S1_TABLES / "intra_class_variance.csv"
    var_df.to_csv(out, index=False)
    print(f"  Saved: {out}")

    # PCA visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    print(f"  PCA explained variance: {pca.explained_variance_ratio_[0]:.3f}, {pca.explained_variance_ratio_[1]:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # By gloss (top-10 most frequent)
    top_glosses = feature_df["sign"].value_counts().head(10).index.tolist()
    for g in top_glosses:
        mask = feature_df["sign"] == g
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], alpha=0.4, s=8, label=g)
    axes[0].set_title("PCA by Gloss (top-10)")
    axes[0].legend(markerscale=3, fontsize=7)

    # By signer
    signers = sorted(feature_df["participant_id"].unique())
    colors = plt.cm.tab20(np.linspace(0, 1, len(signers)))
    for i, s in enumerate(signers):
        mask = feature_df["participant_id"] == s
        axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1], alpha=0.4, s=8, color=colors[i], label=f"S{s}")
    axes[1].set_title("PCA by Signer")
    axes[1].legend(markerscale=3, fontsize=6, ncol=2)

    fig.tight_layout()
    out_dir = S1_FIGURES / "intra_class_variance"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "pca_by_gloss_and_signer.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # UMAP (if available, on a subset for speed)
    if HAS_UMAP and len(X_scaled) > 500:
        subset_idx = np.random.choice(len(X_scaled), min(5000, len(X_scaled)), replace=False)
        X_sub = X_scaled[subset_idx]
        sub_df = feature_df.iloc[subset_idx]
        print(f"  Computing UMAP on {len(X_sub)} samples...")
        reducer = umap.UMAP(n_components=2, random_state=42, n_jobs=1)
        X_umap = reducer.fit_transform(X_sub)

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        for g in top_glosses:
            mask = sub_df["sign"] == g
            if mask.sum() > 0:
                axes[0].scatter(X_umap[mask.values, 0], X_umap[mask.values, 1], alpha=0.4, s=8, label=g)
        axes[0].set_title("UMAP by Gloss (top-10)")
        axes[0].legend(markerscale=3, fontsize=7)

        for i, s in enumerate(signers):
            mask = sub_df["participant_id"] == s
            if mask.sum() > 0:
                axes[1].scatter(X_umap[mask.values, 0], X_umap[mask.values, 1], alpha=0.4, s=8, color=colors[i], label=f"S{s}")
        axes[1].set_title("UMAP by Signer")
        axes[1].legend(markerscale=3, fontsize=6, ncol=2)

        fig.tight_layout()
        fig.savefig(out_dir / "umap_by_gloss_and_signer.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved UMAP figure")
    else:
        print(f"  UMAP not available or dataset too small, skipping")

    # t-SNE
    if len(X_scaled) > 200:
        subset_idx = np.random.choice(len(X_scaled), min(3000, len(X_scaled)), replace=False)
        X_sub = X_scaled[subset_idx]
        sub_df = feature_df.iloc[subset_idx]
        print(f"  Computing t-SNE on {len(X_sub)} samples...")
        X_tsne = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(X_sub)

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        for g in top_glosses:
            mask = sub_df["sign"] == g
            if mask.sum() > 0:
                axes[0].scatter(X_tsne[mask.values, 0], X_tsne[mask.values, 1], alpha=0.4, s=8, label=g)
        axes[0].set_title("t-SNE by Gloss (top-10)")
        axes[0].legend(markerscale=3, fontsize=7)

        for i, s in enumerate(signers):
            mask = sub_df["participant_id"] == s
            if mask.sum() > 0:
                axes[1].scatter(X_tsne[mask.values, 0], X_tsne[mask.values, 1], alpha=0.4, s=8, color=colors[i], label=f"S{s}")
        axes[1].set_title("t-SNE by Signer")
        axes[1].legend(markerscale=3, fontsize=6, ncol=2)

        fig.tight_layout()
        fig.savefig(out_dir / "tsne_by_gloss_and_signer.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved t-SNE figure")

    return var_df


# =====================================================================
# Part 4: Duration Distribution
# =====================================================================

def run_part4_duration(feature_df):
    """Duration distribution by gloss and signer."""
    print("\n=== Part 4: Duration Distribution ===")

    df = feature_df.copy()

    # Per-gloss duration stats
    gloss_dur = df.groupby("sign")["num_frames"].agg(
        mean="mean", std="std", min="min", max="max",
        median="median", count="count"
    ).reset_index()
    gloss_dur["p25"] = df.groupby("sign")["num_frames"].quantile(0.25).values
    gloss_dur["p75"] = df.groupby("sign")["num_frames"].quantile(0.75).values
    out = S1_TABLES / "gloss_duration_stats.csv"
    gloss_dur.to_csv(out, index=False)
    print(f"  Saved: {out}")

    # Per-signer, per-gloss duration stats
    gloss_signer_dur = df.groupby(["sign", "participant_id"])["num_frames"].agg(
        mean="mean", std="std", count="count"
    ).reset_index()
    out = S1_TABLES / "gloss_signer_duration_stats.csv"
    gloss_signer_dur.to_csv(out, index=False)
    print(f"  Saved: {out}")

    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Duration histogram by gloss (top-5)
    top5 = df["sign"].value_counts().head(5).index
    for g in top5:
        axes[0, 0].hist(df[df["sign"] == g]["num_frames"], bins=30, alpha=0.5, label=g)
    axes[0, 0].set_title("Duration Histogram by Gloss (top-5)")
    axes[0, 0].set_xlabel("Frames"); axes[0, 0].set_ylabel("Count")
    axes[0, 0].legend()

    # Duration boxplot by signer
    signer_data = [df[df["participant_id"] == s]["num_frames"].values
                   for s in sorted(df["participant_id"].unique())]
    axes[0, 1].boxplot(signer_data, labels=sorted(df["participant_id"].unique()))
    axes[0, 1].set_title("Duration Boxplot by Signer")
    axes[0, 1].set_xlabel("Signer"); axes[0, 1].set_ylabel("Frames")
    axes[0, 1].tick_params(axis="x", rotation=90, labelsize=6)

    # Duration vs sample count scatter
    gloss_stats = df.groupby("sign").agg(
        mean_dur=("num_frames", "mean"),
        count=("num_frames", "count"),
    ).reset_index()
    axes[1, 0].scatter(gloss_stats["count"], gloss_stats["mean_dur"], alpha=0.6)
    axes[1, 0].set_title("Duration vs Sample Count by Gloss")
    axes[1, 0].set_xlabel("Sample Count"); axes[1, 0].set_ylabel("Mean Duration (frames)")

    # Gloss-signer duration heatmap (top-10 glosses, all signers)
    top10 = df["sign"].value_counts().head(10).index
    pivot_data = df[df["sign"].isin(top10)].pivot_table(
        values="num_frames", index="sign", columns="participant_id", aggfunc="mean"
    )
    im = axes[1, 1].imshow(pivot_data.values, aspect="auto", cmap="YlOrRd")
    axes[1, 1].set_xticks(range(len(pivot_data.columns)))
    axes[1, 1].set_xticklabels(pivot_data.columns, fontsize=6, rotation=90)
    axes[1, 1].set_yticks(range(len(pivot_data.index)))
    axes[1, 1].set_yticklabels(pivot_data.index, fontsize=8)
    axes[1, 1].set_title("Mean Duration: Gloss × Signer Heatmap")
    plt.colorbar(im, ax=axes[1, 1])

    fig.tight_layout()
    out_dir = S1_FIGURES / "duration"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "duration_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure: duration/duration_analysis.png")

    return gloss_dur


# =====================================================================
# Part 5: Signer Imbalance
# =====================================================================

def run_part5_signer_imbalance(feature_df):
    """Analyze gloss-signer coverage and imbalance."""
    print("\n=== Part 5: Signer Imbalance ===")

    df = feature_df.copy()

    # Per-gloss signer coverage
    gloss_coverage = df.groupby("sign").agg(
        num_signer=("participant_id", "nunique"),
        num_samples=("path" if "path" in df.columns else "sign", "count"),
    ).reset_index()

    # Per-signer per-gloss sample count
    per_signer_gloss = df.groupby(["sign", "participant_id"]).size().reset_index(name="count")

    # Signer entropy per gloss
    def signer_entropy(grp):
        counts = grp.groupby("participant_id").size()
        probs = counts / counts.sum()
        return - (probs * np.log(probs + 1e-10)).sum()

    entropy = df.groupby("sign").apply(signer_entropy).reset_index(name="signer_entropy")
    gloss_coverage = gloss_coverage.merge(entropy, on="sign")

    gloss_coverage.to_csv(S1_TABLES / "gloss_signer_coverage.csv", index=False)
    print(f"  Saved: gloss_signer_coverage.csv")

    # Per-signer coverage
    signer_coverage = df.groupby("participant_id").agg(
        num_glosses=("sign", "nunique"),
        num_samples=("sign", "count"),
        mean_duration=("num_frames", "mean"),
    ).reset_index()

    # Top glosses per signer
    top_glosses_per_signer = []
    for s in signer_coverage["participant_id"]:
        s_data = df[df["participant_id"] == s]
        top = s_data["sign"].value_counts().head(5)
        top_glosses_per_signer.append({
            "participant_id": s,
            "top_glosses": ", ".join(top.index),
        })
    top_df = pd.DataFrame(top_glosses_per_signer)
    signer_coverage = signer_coverage.merge(top_df, on="participant_id")

    signer_coverage.to_csv(S1_TABLES / "signer_coverage.csv", index=False)
    print(f"  Saved: signer_coverage.csv")

    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Gloss × signer sample-count heatmap
    gloss_signer_counts = df.pivot_table(
        index="sign", columns="participant_id", aggfunc="size", fill_value=0
    )
    im = axes[0, 0].imshow(gloss_signer_counts.values, aspect="auto", cmap="YlOrRd")
    axes[0, 0].set_title("Gloss × Signer Sample Count Heatmap")
    axes[0, 0].set_xlabel("Signer"); axes[0, 0].set_ylabel("Gloss")
    axes[0, 0].set_xticks(range(len(gloss_signer_counts.columns)))
    axes[0, 0].set_xticklabels(gloss_signer_counts.columns, fontsize=5, rotation=90)
    axes[0, 0].set_yticks(range(len(gloss_signer_counts.index)))
    axes[0, 0].set_yticklabels(gloss_signer_counts.index, fontsize=5)
    plt.colorbar(im, ax=axes[0, 0])

    # Per-gloss signer count histogram
    axes[0, 1].hist(gloss_coverage["num_signer"], bins=20, edgecolor="black")
    axes[0, 1].set_title("Per-Gloss Signer Count Histogram")
    axes[0, 1].set_xlabel("Number of Signers"); axes[0, 1].set_ylabel("Count")

    # Per-signer sample count barplot
    signer_order = signer_coverage.sort_values("num_samples")["participant_id"]
    axes[1, 0].bar(range(len(signer_order)), signer_coverage.set_index("participant_id").loc[signer_order, "num_samples"])
    axes[1, 0].set_title("Per-Signer Sample Count")
    axes[1, 0].set_xlabel("Signer"); axes[1, 0].set_ylabel("Samples")
    axes[1, 0].set_xticks(range(len(signer_order)))
    axes[1, 0].set_xticklabels(signer_order, fontsize=6, rotation=90)

    # Low-coverage glosses: samples vs signers scatter
    axes[1, 1].scatter(gloss_coverage["num_samples"], gloss_coverage["num_signer"],
                       alpha=0.5, s=gloss_coverage["signer_entropy"] * 20 + 20)
    axes[1, 1].set_title("Gloss Coverage: Samples vs Signers\n(marker size ∝ signer entropy)")
    axes[1, 1].set_xlabel("Number of Samples"); axes[1, 1].set_ylabel("Number of Signers")

    # Highlight low-coverage
    low_cov = gloss_coverage[
        (gloss_coverage["num_signer"] <= 10) | (gloss_coverage["signer_entropy"] < 1.5)
    ]
    if len(low_cov) > 0:
        print(f"  Low-coverage glosses (≤10 signers or low entropy): {len(low_cov)}")
        for _, r in low_cov.iterrows():
            print(f"    {r['sign']}: {r['num_signer']} signers, {r['num_samples']} samples, "
                  f"entropy={r['signer_entropy']:.2f}")

    fig.tight_layout()
    out_dir = S1_FIGURES / "signer_imbalance"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "signer_imbalance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure: signer_imbalance/signer_imbalance.png")

    return gloss_coverage, signer_coverage


# =====================================================================
# Part 6: Signer Clustering
# =====================================================================

def run_part6_signer_clustering(feature_df, numeric_cols, X_scaled):
    """Analyze signer clustering in feature space."""
    print("\n=== Part 6: Signer Clustering ===")

    signers = sorted(feature_df["participant_id"].unique())
    n_signers = len(signers)
    colors = plt.cm.tab20(np.linspace(0, 1, n_signers))
    signer_color_map = {s: colors[i] for i, s in enumerate(signers)}

    rng = np.random.RandomState(42)
    metric_idx = np.arange(len(X_scaled))
    if len(metric_idx) > 5000:
        metric_idx = rng.choice(metric_idx, 5000, replace=False)

    # Silhouette score by signer
    try:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_signer = le.fit_transform(feature_df["participant_id"].iloc[metric_idx])
        sil = silhouette_score(X_scaled[metric_idx], y_signer)
        print(f"  Overall silhouette score (signer): {sil:.4f}")
    except Exception as e:
        sil = np.nan
        print(f"  Silhouette score failed: {e}")

    # Per-signer statistics
    signer_metrics = []
    for s in signers:
        mask = feature_df["participant_id"] == s
        s_X = X_scaled[mask]
        if mask.sum() > 1:
            from sklearn.metrics import pairwise_distances
            if len(s_X) > 300:
                s_X = s_X[rng.choice(len(s_X), 300, replace=False)]
            intra_dist = pairwise_distances(s_X).mean()
        else:
            intra_dist = 0.0
        signer_metrics.append({
            "participant_id": s,
            "num_samples": mask.sum(),
            "intra_signer_distance": intra_dist,
        })

    # Inter-signer distances
    signer_centroids = {}
    for s in signers:
        mask = feature_df["participant_id"] == s
        signer_centroids[s] = X_scaled[mask].mean(axis=0)

    for i in range(n_signers):
        inter_dists = []
        for j in range(n_signers):
            if i != j:
                d = np.sqrt(((signer_centroids[signers[i]] - signer_centroids[signers[j]]) ** 2).sum())
                inter_dists.append(d)
        signer_metrics[i]["inter_signer_distance_mean"] = np.mean(inter_dists)
        signer_metrics[i]["nearest_signer_distance"] = np.min(inter_dists)
        signer_metrics[i]["intra_inter_ratio"] = (
            signer_metrics[i]["intra_signer_distance"] / signer_metrics[i]["nearest_signer_distance"]
            if signer_metrics[i]["nearest_signer_distance"] > 0 else np.inf
        )

    metrics_df = pd.DataFrame(signer_metrics)
    # Add nearest-neighbor same-signer ratio
    from sklearn.neighbors import NearestNeighbors
    X_metric = X_scaled[metric_idx]
    feature_metric = feature_df.iloc[metric_idx].reset_index(drop=True)
    nn = NearestNeighbors(n_neighbors=min(11, len(X_metric))).fit(X_metric)
    distances, indices = nn.kneighbors(X_metric)
    same_signer_ratios = []
    for idx, nn_indices in enumerate(indices):
        k = len(nn_indices) - 1
        nn_labels = feature_metric["participant_id"].iloc[nn_indices[1:]].values  # exclude self
        same = (nn_labels == feature_metric["participant_id"].iloc[idx]).sum()
        same_signer_ratios.append(same / k if k else np.nan)
    metrics_df["mean_nn_same_signer_ratio"] = np.mean(same_signer_ratios)
    print(f"  Mean NN same-signer ratio: {np.mean(same_signer_ratios):.4f}")

    out = S1_TABLES / "signer_clustering_metrics.csv"
    metrics_df.to_csv(out, index=False)
    print(f"  Saved: {out}")

    # Signer feature summary
    signer_feature_rows = []
    for s in signers:
        mask = feature_df["participant_id"] == s
        s_df = feature_df.loc[mask]
        row = {"participant_id": s, "num_samples": mask.sum()}
        for col in numeric_cols:
            vals = s_df[col].dropna()
            row[f"{col}_mean"] = vals.mean() if len(vals) > 0 else np.nan
            row[f"{col}_std"] = vals.std() if len(vals) > 0 else np.nan
        signer_feature_rows.append(row)
    signer_feat_df = pd.DataFrame(signer_feature_rows)
    out = S1_TABLES / "signer_feature_summary.csv"
    # Limit to manageable columns
    key_cols = ["participant_id", "num_samples"] + \
               [c for c in signer_feat_df.columns if "motion_energy" in c or "num_frames" in c or "_vel_" in c]
    signer_feat_df[key_cols].to_csv(out, index=False)
    print(f"  Saved: {out}")

    # PCA by signer
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for i, s in enumerate(signers):
        mask = feature_df["participant_id"] == s
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], alpha=0.3, s=8,
                        color=signer_color_map[s], label=f"S{s}")
    axes[0].set_title("PCA — Colored by Signer")
    axes[0].legend(markerscale=3, fontsize=6, ncol=2)

    # By gloss
    top10 = feature_df["sign"].value_counts().head(10).index
    for g in top10:
        mask = feature_df["sign"] == g
        axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1], alpha=0.3, s=8, label=g)
    axes[1].set_title("PCA — Colored by Gloss (top-10)")
    axes[1].legend(markerscale=3, fontsize=7)

    fig.tight_layout()
    out_dir = S1_FIGURES / "signer_clustering"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "pca_signer_clustering.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # UMAP
    if HAS_UMAP and len(X_scaled) > 500:
        subset_idx = np.random.choice(len(X_scaled), min(5000, len(X_scaled)), replace=False)
        X_sub = X_scaled[subset_idx]
        sub_df = feature_df.iloc[subset_idx]
        reducer = umap.UMAP(n_components=2, random_state=42, n_jobs=1)
        X_umap = reducer.fit_transform(X_sub)

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        for i, s in enumerate(signers):
            mask = sub_df["participant_id"] == s
            if mask.sum() > 0:
                axes[0].scatter(X_umap[mask.values, 0], X_umap[mask.values, 1],
                                alpha=0.3, s=8, color=signer_color_map[s], label=f"S{s}")
        axes[0].set_title("UMAP — Colored by Signer")
        axes[0].legend(markerscale=3, fontsize=6, ncol=2)

        for g in top10:
            mask = sub_df["sign"] == g
            if mask.sum() > 0:
                axes[1].scatter(X_umap[mask.values, 0], X_umap[mask.values, 1],
                                alpha=0.3, s=8, label=g)
        axes[1].set_title("UMAP — Colored by Gloss (top-10)")
        axes[1].legend(markerscale=3, fontsize=7)

        fig.tight_layout()
        fig.savefig(out_dir / "umap_signer_clustering.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved UMAP clustering figure")

    return metrics_df, sil


# =====================================================================
# Part 7: Normalization Sensitivity
# =====================================================================

def apply_normalizations(df_raw):
    """Apply different normalization strategies and return per-normalization features.

    N0: raw coordinates
    N1: shoulder-centered
    N2: shoulder-scale normalized
    N3: wrist/hand relative
    N4: face-relative motion
    N5: temporal resampling
    """
    pivot, n_frames, expected, actual_points = pivot_landmarks(df_raw)
    results = {}

    for norm_name in ["N0", "N1", "N2", "N3", "N4", "N5"]:
        p = pivot.copy()

        if norm_name == "N1":
            # Shoulder-centered
            for c in ["x", "y", "z"]:
                l_col = f"pose_11_{c}"
                r_col = f"pose_12_{c}"
                if l_col in p.columns and r_col in p.columns:
                    center = (p[l_col] + p[r_col]) / 2
                    for col in [name for name in p.columns if name.endswith(f"_{c}")]:
                        p[col] = p[col] - center

        elif norm_name == "N2":
            # Shoulder-scale normalized
            l_cols = [f"pose_11_{c}" for c in ["x", "y", "z"]]
            r_cols = [f"pose_12_{c}" for c in ["x", "y", "z"]]
            if all(c in p.columns for c in l_cols + r_cols):
                l_shoulder = p[l_cols].values
                r_shoulder = p[r_cols].values
                shoulder_dist = np.nanmean(np.sqrt(((r_shoulder - l_shoulder) ** 2).sum(axis=1)))
                if shoulder_dist > 1e-6:
                    for col in p.columns:
                        p[col] = p[col] / shoulder_dist

        elif norm_name == "N3":
            # Wrist/hand relative: hand coords relative to wrist
            for hand_side, wrist_idx in [("left_hand", 15), ("right_hand", 16)]:
                hand_indices = LANDMARK_GROUPS.get(hand_side, [])
                for lm_idx in hand_indices:
                    for ci, c in enumerate(["x", "y", "z"]):
                        col = f"{hand_side}_{lm_idx}_{c}"
                        wrist_col = f"pose_{wrist_idx}_{c}"
                        if col in p.columns and wrist_col in p.columns:
                            p[col] = p[col] - p[wrist_col]

        elif norm_name == "N4":
            # Face-relative motion: hand coords relative to nose
            for hand_side in ["left_hand", "right_hand"]:
                hand_indices = LANDMARK_GROUPS.get(hand_side, [])
                for lm_idx in hand_indices:
                    for ci, c in enumerate(["x", "y", "z"]):
                        col = f"{hand_side}_{lm_idx}_{c}"
                        nose_col = f"face_1_{c}"
                        if col in p.columns and nose_col in p.columns:
                            p[col] = p[col] - p[nose_col]

        elif norm_name == "N5":
            # Temporal resampling: linearly resample to fixed length
            target_len = 40
            if n_frames > 1 and n_frames != target_len:
                old_idx = np.linspace(0, 1, n_frames)
                new_idx = np.linspace(0, 1, target_len)
                new_data = {}
                for col in p.columns:
                    vals = p[col].values
                    mask = np.isfinite(vals)
                    if mask.sum() > 1:
                        new_data[col] = np.interp(new_idx, old_idx[mask], vals[mask])
                    else:
                        new_data[col] = np.full(target_len, np.nan)
                p = pd.DataFrame(new_data)

        # Extract features from normalized data
        feats = {"num_frames": n_frames if norm_name != "N5" else 40}

        for group_name, lm_indices in LANDMARK_GROUPS.items():
            cols = [f"{group_name}_{lm_idx}_{c}" for lm_idx in lm_indices for c in ["x", "y", "z"]]
            existing_cols = [c for c in cols if c in p.columns]
            if existing_cols:
                vals = p[existing_cols].values.reshape(-1)
            else:
                vals = np.array([])
            stats = safe_stats_with_missing(vals)
            for k, v in safe_stats_fields(f"{group_name}", stats).items():
                feats[k] = v

            if existing_cols and n_frames > 1:
                vals_2d = p[existing_cols].values
                diffs = np.diff(vals_2d, axis=0)
                vel = np.sqrt((diffs ** 2).sum(axis=1))
                vstats = safe_stats_with_missing(vel)
            else:
                vstats = {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                          "valid_count": 0, "missing_count": 0, "valid_ratio": 0.0,
                          "missing_ratio": 1.0, "all_missing": 1}
            for k, v in safe_stats_fields(f"{group_name}_vel", vstats).items():
                feats[k] = v

        results[norm_name] = feats

    return results


def run_part7_normalization_sensitivity(meta, missingness, max_samples=500):
    """Compare normalization strategies on a subset."""
    print("\n=== Part 7: Normalization Sensitivity ===")

    merged = meta.merge(missingness[["path", "quality_bucket"]], on="path")
    # Use all quality levels for normalization sensitivity
    subset = merged
    if len(subset) > max_samples:
        subset = subset.sample(n=max_samples, random_state=42)

    print(f"  Using {len(subset)} samples for normalization comparison")

    all_norm_features = {f"N{i}": [] for i in range(6)}

    for _, row in subset.iterrows():
        try:
            df_raw = load_parquet(row["file_path"])
            norm_feats = apply_normalizations(df_raw)
            for norm_name, feats in norm_feats.items():
                feats["participant_id"] = row["participant_id"]
                feats["sign"] = row["sign"]
                feats["sequence_id"] = row["sequence_id"]
                all_norm_features[norm_name].append(feats)
        except Exception:
            pass

    # Build feature matrices per normalization
    norm_dfs = {}
    for norm_name, rows in all_norm_features.items():
        if rows:
            df = pd.DataFrame(rows)
            norm_dfs[norm_name] = df

    # Sensitivity metrics (NO StandardScaler — normalization IS the preprocessing)
    sensitivity_rows = []
    for norm_name, df in norm_dfs.items():
        num_cols = [c for c in df.columns
                    if c not in ("participant_id", "sign", "sequence_id")
                    and df[c].dtype in (float, int)]
        num_cols = [c for c in num_cols if df[c].notna().any() and df[c].std() > 1e-8]
        if len(num_cols) < 5:
            continue

        X = df[num_cols].copy()
        for col in X.columns:
            m = X[col].median()
            if np.isfinite(m):
                X[col] = X[col].fillna(m)
            else:
                X[col] = X[col].fillna(0.0)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # L2-normalize per row for distance comparison
        from sklearn.preprocessing import normalize
        X_norm = normalize(X, norm="l2")

        # Intra-class distance
        glosses = df["sign"].unique()
        intra_dists = []
        for g in glosses:
            mask = df["sign"] == g
            g_X = X_norm[mask]
            if mask.sum() > 1:
                from sklearn.metrics import pairwise_distances
                intra_dists.append(pairwise_distances(g_X).mean())
        intra_mean = np.mean(intra_dists) if intra_dists else np.nan

        # Inter-class distance (centroid)
        centroids = {}
        for g in glosses:
            mask = df["sign"] == g
            centroids[g] = X_norm[mask].mean(axis=0)
        inter_pair_dists = []
        gloss_list = list(glosses)
        for i in range(len(gloss_list)):
            for j in range(i + 1, len(gloss_list)):
                d = np.sqrt(((centroids[gloss_list[i]] - centroids[gloss_list[j]]) ** 2).sum())
                inter_pair_dists.append(d)
        inter_mean = np.mean(inter_pair_dists) if inter_pair_dists else np.nan

        intra_inter_ratio = intra_mean / inter_mean if inter_mean and np.isfinite(inter_mean) else np.nan

        # Signer clustering: silhouette score
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_signer = le.fit_transform(df["participant_id"])
        try:
            sil = silhouette_score(X_norm, y_signer)
        except Exception:
            sil = np.nan

        # NN same-gloss / same-signer ratio
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=min(11, len(X_norm))).fit(X_norm)
        k = min(10, len(X_norm) - 1)
        _, indices = nn.kneighbors(X_norm)
        same_gloss_ratio = 0
        same_signer_ratio = 0
        for idx, nn_idx in enumerate(indices):
            nn_gloss = df["sign"].iloc[nn_idx[1:k+1]].values
            nn_signer = df["participant_id"].iloc[nn_idx[1:k+1]].values
            same_gloss_ratio += (nn_gloss == df["sign"].iloc[idx]).sum() / k
            same_signer_ratio += (nn_signer == df["participant_id"].iloc[idx]).sum() / k
        same_gloss_ratio /= len(indices)
        same_signer_ratio /= len(indices)

        sensitivity_rows.append({
            "normalization": norm_name,
            "num_samples": len(df),
            "num_features": len(num_cols),
            "intra_class_distance": intra_mean,
            "inter_class_distance": inter_mean,
            "intra_inter_ratio": intra_inter_ratio,
            "signer_silhouette_score": sil,
            "nn_same_gloss_ratio": same_gloss_ratio,
            "nn_same_signer_ratio": same_signer_ratio,
        })

    sens_df = pd.DataFrame(sensitivity_rows)
    out = S1_TABLES / "normalization_sensitivity_metrics.csv"
    sens_df.to_csv(out, index=False)
    print(f"  Saved: {out}")
    print(sens_df.to_string())

    # Normalization feature summary
    norm_summary_rows = []
    for norm_name, df in norm_dfs.items():
        row = {"normalization": norm_name, "num_samples": len(df)}
        for col in ["left_hand_mean", "right_hand_mean", "pose_mean", "face_mean",
                     "left_hand_vel_mean", "right_hand_vel_mean"]:
            if col in df.columns:
                row[f"{col}_avg"] = df[col].mean()
        norm_summary_rows.append(row)
    norm_summary_df = pd.DataFrame(norm_summary_rows)
    out = S1_TABLES / "normalization_feature_summary.csv"
    norm_summary_df.to_csv(out, index=False)
    print(f"  Saved: {out}")

    # Visualize PCA per normalization
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    norm_names = ["N0", "N1", "N2", "N3", "N4", "N5"]

    for ni, norm_name in enumerate(norm_names):
        ax = axes[ni // 3, ni % 3]
        if norm_name not in norm_dfs or len(norm_dfs[norm_name]) < 5:
            ax.text(0.5, 0.5, f"{norm_name}: insufficient data", transform=ax.transAxes, ha="center")
            continue

        df = norm_dfs[norm_name]
        num_cols = [c for c in df.columns
                    if c not in ("participant_id", "sign", "sequence_id")
                    and df[c].dtype in (float, int) and df[c].notna().any()]
        X = df[num_cols].copy()
        for col in X.columns:
            m = X[col].mean()
            X[col] = X[col].fillna(m if np.isfinite(m) else 0.0)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_scaled = StandardScaler().fit_transform(X)
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        signers = sorted(df["participant_id"].unique())
        colors = plt.cm.tab20(np.linspace(0, 1, len(signers)))
        for i, s in enumerate(signers):
            mask = df["participant_id"] == s
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], alpha=0.4, s=5, color=colors[i])
        ax.set_title(f"{norm_name}\nsilhouette={sens_df[sens_df['normalization']==norm_name]['signer_silhouette_score'].values[0]:.3f}"
                     if norm_name in sens_df["normalization"].values else norm_name)

    fig.suptitle("PCA by Signer — Normalization Sensitivity Comparison", fontsize=14)
    fig.tight_layout()
    out_dir = S1_FIGURES / "normalization_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "normalization_comparison_pca.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure: normalization_sensitivity/normalization_comparison_pca.png")

    # Bar chart comparing metrics
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metric_names = ["intra_inter_ratio", "signer_silhouette_score", "nn_same_gloss_ratio"]
    for ai, metric in enumerate(metric_names):
        vals = [sens_df[sens_df["normalization"] == n][metric].values[0]
                if n in sens_df["normalization"].values else 0
                for n in norm_names]
        axes[ai].bar(norm_names, vals)
        axes[ai].set_title(metric)
    fig.tight_layout()
    fig.savefig(out_dir / "normalization_metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure: normalization_sensitivity/normalization_metrics_comparison.png")

    return sens_df


# =====================================================================
# Main
# =====================================================================

def main():
    print("Loading metadata...")
    meta = pd.read_csv(TRAIN_CSV)
    meta["file_path"] = meta["path"].apply(lambda p: str(SELECTED_SIGNS / p))
    missingness = pd.read_csv(S1_ROOT / "tables" / "missingness_report.csv")

    print("Building feature matrix (all samples — missingness is a feature)...")
    # Use all samples to preserve hand presence signal; quality_bucket included as metadata
    feature_df, numeric_cols = build_feature_matrix(meta, missingness, quality_filter=["good", "usable", "risky"])
    print(f"  Feature matrix: {len(feature_df)} samples, {len(numeric_cols)} numeric features")

    print("Preparing feature array...")
    X_scaled, scaler, valid_cols = prepare_feature_array(feature_df, numeric_cols)
    print(f"  X_scaled shape: {X_scaled.shape}, valid features: {len(valid_cols)}")

    feature_df_filtered = feature_df[valid_cols + ["participant_id", "sign", "quality_bucket"]].copy()

    # Part 2
    pairs_df = run_part2_gloss_overlap(feature_df_filtered, valid_cols, X_scaled)

    # Part 3
    var_df = run_part3_intra_class_variance(feature_df_filtered, valid_cols, X_scaled)

    # Part 4
    duration_df = run_part4_duration(feature_df)

    # Part 5
    gloss_cov, signer_cov = run_part5_signer_imbalance(feature_df)

    # Part 6
    metrics_df, sil = run_part6_signer_clustering(feature_df_filtered, valid_cols, X_scaled)

    # Part 7 (on subset for speed)
    sens_df = run_part7_normalization_sensitivity(meta, missingness, max_samples=500)

    print("\n=== All parts complete ===")


if __name__ == "__main__":
    main()
