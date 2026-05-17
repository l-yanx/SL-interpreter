"""
Build signer probe split from merged S3 train/val/test.
For each signer: 8:1:1 split with seed=42.
Handles edge cases (<3 samples per signer).
Saves probe_train/val/test.csv + summary JSON.
"""
import os
import sys
import json
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from utils import build_path, S3_SPLIT_DIR, S3B_SPLIT_DIR

SEED = 42
SPLIT_RATIOS = (0.8, 0.1, 0.1)

os.makedirs(S3B_SPLIT_DIR, exist_ok=True)


def main():
    rng = np.random.default_rng(SEED)

    # Load S3 splits
    dfs = {}
    for split in ["train", "val", "test"]:
        path = os.path.join(S3_SPLIT_DIR, f"{split}.csv")
        dfs[split] = pd.read_csv(path)
        dfs[split]["original_split"] = split

    # Merge
    df_all = pd.concat([dfs["train"], dfs["val"], dfs["test"]], ignore_index=True)
    print(f"Total S3 samples: {len(df_all)}")
    print(f"Total unique signers: {df_all['participant_id'].nunique()}")

    signer_counts = df_all["participant_id"].value_counts().sort_index()

    # Build probe splits
    train_rows, val_rows, test_rows = [], [], []
    removed_signers = []
    signer_split_stats = []

    for signer_id, count in signer_counts.items():
        signer_df = df_all[df_all["participant_id"] == signer_id]
        idxs = signer_df.index.values
        rng.shuffle(idxs)

        if count >= 10:
            n_val = max(1, int(count * SPLIT_RATIOS[1]))
            n_test = max(1, int(count * SPLIT_RATIOS[2]))
            n_train = count - n_val - n_test
        elif count >= 3:
            n_val = 1
            n_test = 1
            n_train = count - 2
        else:
            removed_signers.append(int(signer_id))
            continue

        train_idxs = idxs[:n_train]
        val_idxs = idxs[n_train:n_train + n_val]
        test_idxs = idxs[n_train + n_val:]

        train_rows.extend(train_idxs)
        val_rows.extend(val_idxs)
        test_rows.extend(test_idxs)

        signer_split_stats.append({
            "signer_id": int(signer_id),
            "total": count,
            "probe_train": n_train,
            "probe_val": n_val,
            "probe_test": n_test,
        })

    if removed_signers:
        print(f"Removed signers (<3 samples): {removed_signers}")

    # Build DataFrames
    probe_train = df_all.loc[train_rows].copy()
    probe_val = df_all.loc[val_rows].copy()
    probe_test = df_all.loc[test_rows].copy()

    # Save CSVs
    for split_name, df in [("train", probe_train), ("val", probe_val), ("test", probe_test)]:
        path = os.path.join(S3B_SPLIT_DIR, f"probe_{split_name}.csv")
        df.to_csv(path, index=False)
        print(f"  Saved probe_{split_name}.csv: {len(df)} samples, {df['participant_id'].nunique()} signers")

    # Compute gloss coverage stats
    gloss_stats = []
    gloss_distribution = {}
    for split_name, df in [("probe_train", probe_train), ("probe_val", probe_val), ("probe_test", probe_test)]:
        # Per-signer gloss coverage
        for signer_id in sorted(df["participant_id"].unique()):
            sdf = df[df["participant_id"] == signer_id]
            glosses = sorted(sdf["sign"].unique())
            gloss_stats.append({
                "signer_id": int(signer_id),
                "split": split_name,
                "n_samples": len(sdf),
                "n_glosses": len(glosses),
                "glosses": glosses,
            })
        # Overall gloss distribution per split
        gloss_distribution[split_name] = df["sign"].value_counts().to_dict()

    # Build signer mapping from probe_train
    train_signers = sorted(probe_train["participant_id"].unique())
    signer_to_idx = {s: i for i, s in enumerate(train_signers)}
    num_signers = len(signer_to_idx)

    # Verify val/test signers all in train
    for split_name, df in [("probe_val", probe_val), ("probe_test", probe_test)]:
        missing = set(df["participant_id"].unique()) - set(train_signers)
        if missing:
            raise RuntimeError(f"{split_name} has unknown signers not in probe_train: {missing}")

    random_baseline = 1.0 / num_signers
    # Majority baseline from probe_test
    test_signer_counts = probe_test["participant_id"].value_counts()
    majority_baseline = test_signer_counts.max() / len(probe_test)

    # Summary
    summary = {
        "seed": SEED,
        "split_ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
        "total_samples": len(df_all),
        "num_signers_total": df_all["participant_id"].nunique(),
        "num_signers_after_filter": num_signers,
        "removed_signers": removed_signers,
        "probe_train_samples": len(probe_train),
        "probe_val_samples": len(probe_val),
        "probe_test_samples": len(probe_test),
        "random_baseline_accuracy": random_baseline,
        "majority_baseline_accuracy": majority_baseline,
        "signer_split_stats": signer_split_stats,
        "gloss_stats": gloss_stats,
        "gloss_distribution": gloss_distribution,
        "signer_to_idx": {str(k): v for k, v in signer_to_idx.items()},
    }

    summary_path = os.path.join(S3B_SPLIT_DIR, "probe_split_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSaved probe_split_summary.json")
    print(f"Random baseline: {random_baseline:.4f}")
    print(f"Majority baseline: {majority_baseline:.4f}")


if __name__ == "__main__":
    main()
