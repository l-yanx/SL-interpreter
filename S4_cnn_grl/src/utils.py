"""
Utilities: seed setting, early stopping, masked mean pooling,
preflight check, embedding extraction.
"""
import os
import random
import numpy as np
import torch
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """Early stopping tracker."""

    def __init__(self, patience=10, mode="max", min_delta=0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score = None
        self.best_epoch = -1
        self.counter = 0
        self.should_stop = False

    def __call__(self, epoch: int, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        improved = (score > self.best_score + self.min_delta) if self.mode == "max" else (score < self.best_score - self.min_delta)
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def masked_mean_pool(x, frame_mask):
    """
    Masked temporal mean pooling.

    Args:
        x: [B, T, C] features
        frame_mask: [B, T], True/1 for valid frames
    Returns:
        pooled: [B, C]
    """
    mask = frame_mask.float().unsqueeze(-1)      # [B, T, 1]
    denom = mask.sum(dim=1).clamp(min=1.0)       # [B, 1]
    pooled = (x * mask).sum(dim=1) / denom       # [B, C]
    return pooled


def run_preflight_check(train_csv, val_csv, test_csv, npz_base_dir):
    """
    Preflight checks before S4 training. Returns list of error messages.
    If any error is found, training must not proceed.

    Checks:
    - CSV files exist
    - All npz files referenced in CSVs exist
    - All samples have low_quality == 0/False
    - train/val/test signer sets are pairwise disjoint
    - val/test glosses are subset of train glosses
    - Each npz has sequence shape [64, 124, 3] and valid_mask shape [64, 124]
    """
    errors = []

    # 1. CSV files exist
    for label, path in [("train", train_csv), ("val", val_csv), ("test", test_csv)]:
        if not os.path.exists(path):
            errors.append(f"{label} CSV not found: {path}")

    if errors:
        return errors

    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)

    print(f"[Preflight] Loaded CSVs: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")

    # 2. Check low_quality
    for label, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        if "low_quality" in df.columns:
            bad = df[df["low_quality"].astype(str).str.lower().isin(["true", "1", "1.0"])]
            if len(bad) > 0:
                errors.append(f"{label}: {len(bad)} samples have low_quality != 0/False")
        else:
            errors.append(f"{label}: low_quality column not found in CSV")

    # 3. Check npz existence and shapes
    for label, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        missing = []
        bad_shape_seq = []
        bad_shape_mask = []
        for _, row in df.iterrows():
            npz_path = row["processed_path"]
            if not os.path.exists(npz_path):
                missing.append(npz_path)
                continue
            try:
                data = np.load(npz_path)
                seq = data["sequence"]
                mask = data["valid_mask"]
                if seq.shape != (64, 124, 3):
                    bad_shape_seq.append((npz_path, seq.shape))
                if mask.shape != (64, 124):
                    bad_shape_mask.append((npz_path, mask.shape))
            except Exception as e:
                errors.append(f"{label}: Failed to load {npz_path}: {e}")

        if missing:
            errors.append(f"{label}: {len(missing)} npz files missing (first: {missing[0]})")
        if bad_shape_seq:
            errors.append(f"{label}: {len(bad_shape_seq)} npz files have wrong sequence shape (first: {bad_shape_seq[0]})")
        if bad_shape_mask:
            errors.append(f"{label}: {len(bad_shape_mask)} npz files have wrong valid_mask shape (first: {bad_shape_mask[0]})")

    # 4. Signer disjoint check
    train_signers = set(df_train["participant_id"].unique())
    val_signers = set(df_val["participant_id"].unique())
    test_signers = set(df_test["participant_id"].unique())

    if train_signers & val_signers:
        errors.append(f"train ∩ val signers: {train_signers & val_signers}")
    if train_signers & test_signers:
        errors.append(f"train ∩ test signers: {train_signers & test_signers}")
    if val_signers & test_signers:
        errors.append(f"val ∩ test signers: {val_signers & test_signers}")

    print(f"[Preflight] Signers: train={len(train_signers)}, val={len(val_signers)}, test={len(test_signers)}, disjoint OK")

    # 5. Val/test glosses subset of train glosses
    train_glosses = set(df_train["sign"].unique())
    val_glosses = set(df_val["sign"].unique())
    test_glosses = set(df_test["sign"].unique())

    val_unknown = val_glosses - train_glosses
    test_unknown = test_glosses - train_glosses
    if val_unknown:
        errors.append(f"val contains {len(val_unknown)} unseen glosses: {val_unknown}")
    if test_unknown:
        errors.append(f"test contains {len(test_unknown)} unseen glosses: {test_unknown}")

    print(f"[Preflight] Glosses: train={len(train_glosses)}, val={len(val_glosses)}, test={len(test_glosses)}, subset OK")

    if errors:
        print(f"[Preflight] FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
    else:
        print("[Preflight] All checks passed.")

    return errors


@torch.no_grad()
def evaluate_gloss(model, dataloader, criterion, device):
    """Evaluate gloss loss and accuracy. Does NOT compute signer metrics."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        labels = batch["label"].to(device)
        outputs = model(x, frame_mask=frame_mask)
        gloss_logits = outputs["gloss_logits"]
        loss = criterion(gloss_logits, labels)
        total_loss += loss.item() * x.size(0)
        preds = gloss_logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    return avg_loss, acc, cm


@torch.no_grad()
def extract_embeddings(model, dataloader, device, layer="final_embedding"):
    """Extract embeddings, gloss labels, and signer IDs from a dataloader."""
    model.eval()
    embeddings = []
    glosses = []
    signer_ids = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        outputs = model(x, frame_mask=frame_mask)
        emb = outputs[layer].cpu().numpy()
        embeddings.append(emb)
        glosses.extend(batch["gloss"])
        signer_ids.extend(batch["signer_id"].cpu().numpy().tolist() if isinstance(batch["signer_id"], torch.Tensor) else batch["signer_id"])
    return np.concatenate(embeddings, axis=0), glosses, signer_ids
