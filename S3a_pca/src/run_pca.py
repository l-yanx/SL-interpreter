"""
Fit PCA on train embeddings only, transform all splits.
Saves PCA coordinates and summary statistics.
"""
import json
import os
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from utils import build_path

EMB_DIR = build_path("S3a_pca/embeddings")
RESULTS_DIR = build_path("S3a_pca/results")
EMBEDDING_NAMES = ["cnn_output_pooled", "transformer_output_pooled", "final_embedding"]
SPLITS = ["train", "val", "test"]

os.makedirs(RESULTS_DIR, exist_ok=True)


def load_embeddings():
    """Load all embeddings from .npz files."""
    data = {}
    for name in EMBEDDING_NAMES:
        data[name] = {}
        for split in SPLITS:
            path = os.path.join(EMB_DIR, f"{name}_{split}.npz")
            d = np.load(path, allow_pickle=True)
            data[name][split] = {
                "embedding": d["embedding"],
                "gloss_label": d["gloss_label"],
                "gloss_name": d["gloss_name"],
                "signer_id": d["signer_id"],
                "sample_id": d["sample_id"],
            }
    return data


def run_pca():
    data = load_embeddings()
    print("Loaded all embeddings.")

    pca_summary = {}
    all_coordinates = []

    for name in EMBEDDING_NAMES:
        train_emb = data[name]["train"]["embedding"]
        print(f"\n--- {name} ---")
        print(f"  Train shape: {train_emb.shape}")

        # Fit on train only
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_emb)

        pca = PCA(n_components=2)
        pca.fit(train_scaled)

        pc1_ratio = float(pca.explained_variance_ratio_[0])
        pc2_ratio = float(pca.explained_variance_ratio_[1])
        ratio_sum = pc1_ratio + pc2_ratio
        print(f"  PC1: {pc1_ratio:.4f}, PC2: {pc2_ratio:.4f}, Sum: {ratio_sum:.4f}")

        pca_summary[name] = {
            "pc1_explained_variance_ratio": pc1_ratio,
            "pc2_explained_variance_ratio": pc2_ratio,
            "pc1_plus_pc2": ratio_sum,
        }

        # Transform all splits
        for split in SPLITS:
            emb = data[name][split]["embedding"]
            scaled = scaler.transform(emb)
            coords = pca.transform(scaled)

            n = len(emb)
            for i in range(n):
                all_coordinates.append({
                    "embedding_type": name,
                    "split": split,
                    "sample_id": str(data[name][split]["sample_id"][i]),
                    "signer_id": int(data[name][split]["signer_id"][i]),
                    "gloss_name": str(data[name][split]["gloss_name"][i]),
                    "gloss_label": int(data[name][split]["gloss_label"][i]),
                    "pc1": float(coords[i, 0]),
                    "pc2": float(coords[i, 1]),
                })

    # Save summary
    summary_path = os.path.join(RESULTS_DIR, "pca_summary.json")
    with open(summary_path, "w") as f:
        json.dump(pca_summary, f, indent=2)
    print(f"\nSaved pca_summary.json")

    # Save coordinates CSV
    import csv
    csv_path = os.path.join(RESULTS_DIR, "pca_coordinates.csv")
    fieldnames = ["embedding_type", "split", "sample_id", "signer_id",
                  "gloss_name", "gloss_label", "pc1", "pc2"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_coordinates)
    print(f"Saved pca_coordinates.csv ({len(all_coordinates)} rows)")


if __name__ == "__main__":
    run_pca()
