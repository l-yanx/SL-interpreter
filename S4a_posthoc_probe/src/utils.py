"""
Shared utilities for S4a post-hoc signer linear probe.
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def build_path(rel_path: str) -> str:
    return os.path.join(PROJECT_ROOT, rel_path)


# --- Paths ---
S4_CKPT_PATH = build_path("S4_cnn_grl/checkpoints/S4_cnn_grl_best.pth")
S4_CONFIG_PATH = build_path("S4_cnn_grl/configs/S4_cnn_grl.yaml")
S3_SPLIT_DIR = build_path("S3_train/splits")
S3B_SPLIT_DIR = build_path("S3b_signer_probe/splits")
S4A_ROOT = build_path("S4a_posthoc_probe")
S4A_EMB_DIR = os.path.join(S4A_ROOT, "embeddings")
S4A_CKPT_DIR = os.path.join(S4A_ROOT, "checkpoints")
S4A_LOG_DIR = os.path.join(S4A_ROOT, "logs")
S4A_RESULTS_DIR = os.path.join(S4A_ROOT, "results")
S4A_FIG_DIR = os.path.join(S4A_ROOT, "figures")
S4A_REPORTS_DIR = os.path.join(S4A_ROOT, "reports")

NPZ_BASE_DIR = "data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences"

EMBEDDING_NAMES = ["cnn_output_pooled", "final_embedding"]

# S3b baseline results for comparison
S3B_BASELINE = {
    "cnn_output_pooled": {"linear_test_acc": 0.8212},
    "final_embedding": {"linear_test_acc": 0.5052},
}


# --- Probe Model ---

class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_signers):
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_signers)

    def forward(self, x):
        return self.classifier(x)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --- Masked pooling ---

def masked_mean_pool(x, frame_mask):
    """x: [B, T, C], frame_mask: [B, T]"""
    mask = frame_mask.float().unsqueeze(-1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    pooled = (x * mask).sum(dim=1) / denom
    return pooled


# --- Probe evaluation ---

@torch.no_grad()
def evaluate_probe(model, X, y, criterion, device="cuda"):
    model.eval()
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
