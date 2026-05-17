"""
Shared utilities for S3a PCA visualization.
"""
import os
import sys
import numpy as np
import torch

S3_TRAIN_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "S3_train")
sys.path.insert(0, os.path.join(S3_TRAIN_DIR, "src"))

from models import create_model, GlossClassifier
from dataset import GlossDataset


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def build_path(rel_path: str) -> str:
    return os.path.join(PROJECT_ROOT, rel_path)


def load_s3_base_checkpoint(checkpoint_path: str, num_classes: int, device: str = "cuda"):
    """Load S3_base model from checkpoint. Returns model + checkpoint metadata."""
    model = create_model("S3_base", num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, checkpoint


def build_dataloaders(train_csv, val_csv, test_csv, npz_base_dir, label_to_idx, batch_size=64):
    """Build DataLoaders for train/val/test splits."""
    from torch.utils.data import DataLoader

    train_dataset = GlossDataset(train_csv, label_to_idx=label_to_idx, npz_base_dir=npz_base_dir)
    val_dataset = GlossDataset(val_csv, label_to_idx=label_to_idx, npz_base_dir=npz_base_dir)
    test_dataset = GlossDataset(test_csv, label_to_idx=label_to_idx, npz_base_dir=npz_base_dir)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, test_loader


def masked_temporal_mean_pool(features: torch.Tensor, frame_mask: torch.Tensor) -> np.ndarray:
    """Masked temporal mean pooling for sequence features [B, T, C]."""
    mask = frame_mask.unsqueeze(-1).float()
    masked_sum = (features * mask).sum(dim=1)
    valid_counts = mask.sum(dim=1).clamp(min=1)
    pooled = masked_sum / valid_counts
    return pooled.cpu().numpy()


def extract_embeddings_from_loader(model, loader, device):
    """
    Run inference and extract all embeddings + metadata.
    Returns dicts keyed by embedding type, each a list of dicts with metadata.
    """
    all_cnn = {"embedding": [], "gloss_label": [], "gloss_name": [],
               "signer_id": [], "sample_id": [], "npz_path": []}
    all_tf = {"embedding": [], "gloss_label": [], "gloss_name": [],
              "signer_id": [], "sample_id": [], "npz_path": []}
    all_final = {"embedding": [], "gloss_label": [], "gloss_name": [],
                 "signer_id": [], "sample_id": [], "npz_path": []}

    skipped = []

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            frame_mask = batch["frame_mask"].to(device)
            labels = batch["label"].cpu().numpy()
            glosses = batch["gloss"]
            signer_ids = batch["signer_id"].cpu().numpy()
            sample_ids = batch["sample_id"]

            # Skip samples with all-invalid frames
            valid_frames = frame_mask.sum(dim=1)
            for i in range(len(valid_frames)):
                if valid_frames[i] == 0:
                    skipped.append({
                        "sample_id": sample_ids[i],
                        "reason": "all frames invalid",
                    })
                    continue

            logits, features = model(x, frame_mask=frame_mask, return_features=True)

            cnn_pooled = masked_temporal_mean_pool(features["cnn_output"], frame_mask)
            tf_pooled = masked_temporal_mean_pool(features["transformer_output"], frame_mask)
            final_emb = features["final_embedding"].cpu().numpy()

            for emb_bucket, emb_data in [(all_cnn, cnn_pooled),
                                          (all_tf, tf_pooled),
                                          (all_final, final_emb)]:
                emb_bucket["embedding"].append(emb_data)
                emb_bucket["gloss_label"].append(labels)
                emb_bucket["gloss_name"].extend(glosses)
                emb_bucket["signer_id"].append(signer_ids)
                emb_bucket["sample_id"].extend(sample_ids)

    # Concatenate
    def _concat(bucket):
        bucket["embedding"] = np.concatenate(bucket["embedding"], axis=0)
        bucket["gloss_label"] = np.concatenate(bucket["gloss_label"], axis=0)
        bucket["signer_id"] = np.concatenate(bucket["signer_id"], axis=0)
        bucket["gloss_name"] = np.array(bucket["gloss_name"])
        bucket["sample_id"] = np.array(bucket["sample_id"])
        return bucket

    return _concat(all_cnn), _concat(all_tf), _concat(all_final), skipped
