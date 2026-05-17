"""
S3 data split: signer-based train/val/test split with low_quality filtering.
"""
import os
import json
import random
import pandas as pd
import numpy as np


def load_and_filter(csv_path: str):
    """Load S2b CSV and filter out low_quality samples."""
    df = pd.read_csv(csv_path)
    total = len(df)
    low_quality_count = int(df["low_quality"].sum())
    df_clean = df[df["low_quality"] == False].copy()
    filtered = len(df_clean)
    return df_clean, total, low_quality_count, filtered


def split_signers(df, train_n=17, val_n=2, test_n=2, seed=42):
    """Split signer list into train/val/test and assign samples accordingly."""
    signers = sorted(df["participant_id"].unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(signers)
    train_signers = signers[:train_n]
    val_signers = signers[train_n:train_n + val_n]
    test_signers = signers[train_n + val_n:train_n + val_n + test_n]
    assert len(set(train_signers) & set(val_signers)) == 0
    assert len(set(train_signers) & set(test_signers)) == 0
    assert len(set(val_signers) & set(test_signers)) == 0

    train_df = df[df["participant_id"].isin(train_signers)].copy()
    val_df = df[df["participant_id"].isin(val_signers)].copy()
    test_df = df[df["participant_id"].isin(test_signers)].copy()
    return train_df, val_df, test_df, train_signers, val_signers, test_signers


def build_summary(df, train_df, val_df, test_df, train_signers, val_signers, test_signers,
                  total, low_quality_count, filtered, seed):
    """Build summary dict for split_summary.json."""
    all_gloss = set(df["sign"].unique())
    train_gloss = set(train_df["sign"].unique())
    val_gloss = set(val_df["sign"].unique())
    test_gloss = set(test_df["sign"].unique())
    missing_val = sorted(all_gloss - val_gloss)
    missing_test = sorted(all_gloss - test_gloss)
    gloss_in_train = sorted(train_gloss)

    summary = {
        "seed": seed,
        "original_total": total,
        "low_quality_count": low_quality_count,
        "filtered_total": filtered,
        "filtered_signer_count": int(df["participant_id"].nunique()),
        "filtered_gloss_count": int(df["sign"].nunique()),
        "train_signers": [int(s) for s in train_signers],
        "val_signers": [int(s) for s in val_signers],
        "test_signers": [int(s) for s in test_signers],
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "train_signer_count": len(train_signers),
        "val_signer_count": len(val_signers),
        "test_signer_count": len(test_signers),
        "train_gloss_count": len(train_gloss),
        "val_gloss_count": len(val_gloss),
        "test_gloss_count": len(test_gloss),
        "sample_ratio": f"{len(train_df)}:{len(val_df)}:{len(test_df)}",
        "signer_intersection_ok": True,
        "missing_gloss_in_val": missing_val,
        "missing_gloss_in_test": missing_test,
        "glosses_in_train": gloss_in_train,
        "gloss_per_split": {
            "train": {g: int((train_df["sign"] == g).sum()) for g in gloss_in_train},
            "val": {g: int((val_df["sign"] == g).sum()) for g in sorted(val_gloss)},
            "test": {g: int((test_df["sign"] == g).sum()) for g in sorted(test_gloss)},
        },
        "signer_samples_per_split": {
            "train": {int(s): int((train_df["participant_id"] == s).sum()) for s in train_signers},
            "val": {int(s): int((val_df["participant_id"] == s).sum()) for s in val_signers},
            "test": {int(s): int((test_df["participant_id"] == s).sum()) for s in test_signers},
        },
    }
    return summary


def main():
    csv_path = "data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/train.csv"
    output_dir = "S3_train/splits"
    os.makedirs(output_dir, exist_ok=True)

    df_clean, total, low_quality_count, filtered = load_and_filter(csv_path)

    train_df, val_df, test_df, train_signers, val_signers, test_signers = split_signers(
        df_clean, train_n=17, val_n=2, test_n=2, seed=42
    )

    # Check for glosses in val/test not in train — stop if found
    train_gloss = set(train_df["sign"].unique())
    val_extra = set(val_df["sign"].unique()) - train_gloss
    test_extra = set(test_df["sign"].unique()) - train_gloss
    if val_extra:
        raise ValueError(f"Validation set contains glosses not in train: {val_extra}")
    if test_extra:
        raise ValueError(f"Test set contains glosses not in train: {test_extra}")

    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    summary = build_summary(df_clean, train_df, val_df, test_df, train_signers, val_signers, test_signers,
                            total, low_quality_count, filtered, seed=42)
    with open(os.path.join(output_dir, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Original: {total}, Low quality: {low_quality_count}, Filtered: {filtered}")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Train signers: {train_signers}")
    print(f"Val signers: {val_signers}")
    print(f"Test signers: {test_signers}")
    print(f"Val missing glosses: {summary['missing_gloss_in_val']}")
    print(f"Test missing glosses: {summary['missing_gloss_in_test']}")
    print("Split complete.")


if __name__ == "__main__":
    main()
