"""
Shared utilities for S3b signer probe.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def build_path(rel_path: str) -> str:
    return os.path.join(PROJECT_ROOT, rel_path)


# --- Paths ---
S3A_EMB_DIR = build_path("S3a_pca/embeddings")
S3_SPLIT_DIR = build_path("S3_train/splits")
S3B_SPLIT_DIR = build_path("S3b_signer_probe/splits")
S3B_CKPT_DIR = build_path("S3b_signer_probe/checkpoints")
S3B_LOG_DIR = build_path("S3b_signer_probe/logs")
S3B_RESULTS_DIR = build_path("S3b_signer_probe/results")
S3B_FIG_DIR = build_path("S3b_signer_probe/figures")

EMBEDDING_NAMES = ["cnn_output_pooled", "transformer_output_pooled", "final_embedding"]


def load_s3a_embeddings():
    """Load all S3a embeddings keyed by (embedding_name, split)."""
    data = {}
    splits = ["train", "val", "test"]
    for name in EMBEDDING_NAMES:
        data[name] = {}
        for split in splits:
            path = os.path.join(S3A_EMB_DIR, f"{name}_{split}.npz")
            d = np.load(path, allow_pickle=True)
            data[name][split] = {
                "embedding": d["embedding"],
                "gloss_label": d["gloss_label"],
                "gloss_name": d["gloss_name"],
                "signer_id": d["signer_id"],
                "sample_id": d["sample_id"],
            }
    return data


# --- Probe Models ---

class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_signers):
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_signers)

    def forward(self, x):
        return self.classifier(x)


class MLPProbe(nn.Module):
    def __init__(self, input_dim, num_signers, hidden_dim=None, dropout=0.2):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = min(256, 2 * input_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_signers),
        )

    def forward(self, x):
        return self.net(x)


def create_probe(probe_type: str, input_dim: int, num_signers: int):
    if probe_type == "linear":
        return LinearProbe(input_dim, num_signers)
    elif probe_type == "mlp":
        return MLPProbe(input_dim, num_signers)
    else:
        raise ValueError(f"Unknown probe type: {probe_type}")


# --- Evaluation ---

def evaluate_probe(model, X, y, criterion, device="cuda"):
    """Evaluate probe on given data, return loss, accuracy, per-class accuracy."""
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32).to(device)
        y_t = torch.tensor(y, dtype=torch.long).to(device)
        logits = model(X_t)
        loss = criterion(logits, y_t).item()
        preds = logits.argmax(dim=1)
        acc = (preds == y_t).float().mean().item()

        per_class = {}
        y_np = y_t.cpu().numpy()
        p_np = preds.cpu().numpy()
        for c in np.unique(y_np):
            mask = y_np == c
            per_class[int(c)] = float((p_np[mask] == c).mean())

    return loss, acc, per_class


def save_metrics(metrics_dict: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics_dict, f, indent=2)


def save_checkpoint(model, optimizer, epoch, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
    }, path)
