"""
Utilities: seed, early stopping, masked mean pooling, preflight check, evaluation.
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
    mask = frame_mask.float().unsqueeze(-1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    pooled = (x * mask).sum(dim=1) / denom
    return pooled


def run_preflight_check(train_csv, val_csv, test_csv, npz_base_dir):
    errors = []

    for label, path in [("train", train_csv), ("val", val_csv), ("test", test_csv)]:
        if not os.path.exists(path):
            errors.append(f"{label} CSV not found: {path}")
    if errors:
        return errors

    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)

    print(f"[Preflight] Loaded CSVs: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")

    for label, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        if "low_quality" in df.columns:
            bad = df[df["low_quality"].astype(str).str.lower().isin(["true", "1", "1.0"])]
            if len(bad) > 0:
                errors.append(f"{label}: {len(bad)} samples have low_quality != 0/False")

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
            errors.append(f"{label}: {len(missing)} npz missing")
        if bad_shape_seq:
            errors.append(f"{label}: {len(bad_shape_seq)} npz wrong seq shape")
        if bad_shape_mask:
            errors.append(f"{label}: {len(bad_shape_mask)} npz wrong mask shape")

    train_signers = set(df_train["participant_id"].unique())
    val_signers = set(df_val["participant_id"].unique())
    test_signers = set(df_test["participant_id"].unique())

    if train_signers & val_signers:
        errors.append(f"train ∩ val signers: {train_signers & val_signers}")
    if train_signers & test_signers:
        errors.append(f"train ∩ test signers: {train_signers & test_signers}")
    if val_signers & test_signers:
        errors.append(f"val ∩ test signers: {val_signers & test_signers}")

    train_glosses = set(df_train["sign"].unique())
    val_glosses = set(df_val["sign"].unique())
    test_glosses = set(df_test["sign"].unique())

    val_unknown = val_glosses - train_glosses
    test_unknown = test_glosses - train_glosses
    if val_unknown:
        errors.append(f"val unseen glosses: {val_unknown}")
    if test_unknown:
        errors.append(f"test unseen glosses: {test_unknown}")

    num_gloss = len(train_glosses)
    num_train_signers = len(train_signers)

    print(f"[Preflight] Signers: train={len(train_signers)}, val={len(val_signers)}, test={len(test_signers)}, disjoint OK")
    print(f"[Preflight] Glosses: train={num_gloss}, val={len(val_glosses)}, test={len(test_glosses)}, subset OK")

    if errors:
        print(f"[Preflight] FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
    else:
        print("[Preflight] All checks passed.")
    return errors, num_gloss, num_train_signers


@torch.no_grad()
def evaluate_gloss(model, dataloader, criterion, device):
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
def evaluate_topk(model, dataloader, criterion, device):
    """Evaluate with Top-1, Top-3, Top-5 accuracy and return logits+labels."""
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_labels = []
    all_glosses = []
    all_signer_ids = []
    all_sample_ids = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        labels = batch["label"].to(device)
        outputs = model(x, frame_mask=frame_mask)
        gloss_logits = outputs["gloss_logits"]
        loss = criterion(gloss_logits, labels)
        total_loss += loss.item() * x.size(0)
        all_logits.append(gloss_logits.cpu())
        all_labels.extend(labels.cpu().tolist())
        all_glosses.extend(batch["gloss"])
        all_signer_ids.extend(batch["signer_id"].cpu().tolist() if isinstance(batch["signer_id"], torch.Tensor) else batch["signer_id"])
        all_sample_ids.extend(batch["sample_id"])
    all_logits = torch.cat(all_logits, dim=0)
    all_labels_t = torch.tensor(all_labels)
    avg_loss = total_loss / len(all_labels)

    top1_acc = accuracy_score(all_labels, all_logits.argmax(dim=1).numpy())
    top3_acc = (all_logits.topk(3, dim=1).indices == all_labels_t.unsqueeze(1)).any(dim=1).float().mean().item()
    top5_acc = (all_logits.topk(5, dim=1).indices == all_labels_t.unsqueeze(1)).any(dim=1).float().mean().item()

    # Rank distribution
    sorted_indices = all_logits.argsort(dim=1, descending=True)
    ranks = (sorted_indices == all_labels_t.unsqueeze(1)).nonzero(as_tuple=True)[1] + 1
    rank_dist = {
        "rank=1": (ranks == 1).sum().item(),
        "rank=2": (ranks == 2).sum().item(),
        "rank=3": (ranks == 3).sum().item(),
        "rank=4": (ranks == 4).sum().item(),
        "rank=5": (ranks == 5).sum().item(),
        "rank>5": (ranks > 5).sum().item(),
    }

    return {
        "loss": avg_loss,
        "top1_acc": top1_acc,
        "top3_acc": top3_acc,
        "top5_acc": top5_acc,
        "logits": all_logits,
        "labels": all_labels,
        "glosses": all_glosses,
        "signer_ids": all_signer_ids,
        "sample_ids": all_sample_ids,
        "rank_distribution": rank_dist,
    }


def compute_gate_stats(model, dataloader, device):
    """Compute gate mean/std/min/max over entire dataset."""
    model.eval()
    all_gates = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        outputs = model(x, frame_mask=frame_mask)
        all_gates.append(outputs["channel_gate"].detach().cpu().numpy())
    all_gates_cat = np.concatenate(all_gates, axis=0)
    return {
        "gate_mean": float(all_gates_cat.mean()),
        "gate_std": float(all_gates_cat.std()),
        "gate_min": float(all_gates_cat.min()),
        "gate_max": float(all_gates_cat.max()),
    }


def extract_embeddings(model, dataloader, device, layer="final_embedding"):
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


def save_predictions_topk(results, idx_to_label, output_path):
    """Save top-k predictions to CSV."""
    logits = results["logits"]
    labels = results["labels"]
    top5_vals, top5_idx = logits.topk(5, dim=1)
    rows = []
    for i in range(len(labels)):
        row = {
            "sample_index": i,
            "true_label": labels[i],
            "true_gloss": idx_to_label.get(labels[i], str(labels[i])),
            "gloss": results.get("glosses", [""] * len(labels))[i],
            "signer_id": results.get("signer_ids", [0] * len(labels))[i],
            "sample_id": results.get("sample_ids", [""] * len(labels))[i],
        }
        for k in range(5):
            row[f"pred_{k+1}_label"] = top5_idx[i, k].item()
            row[f"pred_{k+1}_gloss"] = idx_to_label.get(top5_idx[i, k].item(), str(top5_idx[i, k].item()))
            row[f"pred_{k+1}_score"] = top5_vals[i, k].item()
        rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
