"""
Extract embeddings from S3_base best checkpoint for train/val/test splits.
Saves .npz files with embeddings and metadata.
"""
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from utils import (
    build_path, load_s3_base_checkpoint, build_dataloaders,
    extract_embeddings_from_loader,
)

# --- Paths from S3 output ---
CHECKPOINT = build_path("S3_train/checkpoints/S3_base_best.pth")
TRAIN_CSV = build_path("S3_train/splits/train.csv")
VAL_CSV = build_path("S3_train/splits/val.csv")
TEST_CSV = build_path("S3_train/splits/test.csv")
NPZ_BASE = build_path("data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences")
OUTPUT_DIR = build_path("S3a_pca/embeddings")
DEVICE = "cuda"
BATCH_SIZE = 64


def save_embeddings(data_dict: dict, name: str, split: str):
    path = os.path.join(OUTPUT_DIR, f"{name}_{split}.npz")
    np.savez_compressed(
        path,
        embedding=data_dict["embedding"],
        gloss_label=data_dict["gloss_label"],
        gloss_name=data_dict["gloss_name"],
        signer_id=data_dict["signer_id"],
        sample_id=data_dict["sample_id"],
        split=np.array([split] * len(data_dict["embedding"])),
    )
    print(f"  Saved {name}_{split}.npz: {data_dict['embedding'].shape}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    from dataset import GlossDataset
    label_to_idx, num_gloss = GlossDataset.build_label_mapping(TRAIN_CSV)
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    print(f"Label mapping: {num_gloss} glosses built from train.csv")

    model, ckpt = load_s3_base_checkpoint(CHECKPOINT, num_classes=num_gloss, device=DEVICE)
    epoch = ckpt.get("epoch", "unknown")
    print(f"Loaded S3_base checkpoint (epoch {epoch})")

    train_loader, val_loader, test_loader = build_dataloaders(
        TRAIN_CSV, VAL_CSV, TEST_CSV, NPZ_BASE, label_to_idx, BATCH_SIZE
    )
    print(f"Samples — train: {len(train_loader.dataset)}, val: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}")

    all_skipped = {}

    for split_name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        print(f"\nExtracting {split_name}...")
        cnn_data, tf_data, final_data, skipped = extract_embeddings_from_loader(model, loader, DEVICE)

        save_embeddings(cnn_data, "cnn_output_pooled", split_name)
        save_embeddings(tf_data, "transformer_output_pooled", split_name)
        save_embeddings(final_data, "final_embedding", split_name)

        if skipped:
            all_skipped[split_name] = skipped
            print(f"  Skipped {len(skipped)} all-invalid samples")

    if all_skipped:
        print(f"\nTotal skipped samples: {sum(len(v) for v in all_skipped.values())}")
    else:
        print("\nNo skipped samples (all frames valid).")

    print("\nEmbedding extraction complete.")


if __name__ == "__main__":
    main()
