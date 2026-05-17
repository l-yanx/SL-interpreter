"""
S3 training script for Small / Base / Large gloss classification models.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import json
import csv
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from src.dataset import GlossDataset
from src.models import create_model
from src.utils import set_seed, EarlyStopping, evaluate_model


def compute_per_class_accuracy(cm, idx_to_label):
    per_class = {}
    for i in range(len(cm)):
        total = cm[i].sum()
        acc = float(cm[i, i] / total) if total > 0 else 0.0
        gloss = idx_to_label.get(i, str(i))
        per_class[gloss] = {"accuracy": acc, "total": int(total)}
    return per_class


@torch.no_grad()
def evaluate_full(model, dataloader, criterion, device):
    """Evaluate and return loss, accuracy, logits, labels for top-k and confusion matrix."""
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_labels = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        labels = batch["label"].to(device)
        logits = model(x, frame_mask=frame_mask)
        loss = criterion(logits, labels)
        total_loss += loss.item() * x.size(0)
        all_logits.append(logits.cpu())
        all_labels.extend(labels.cpu().numpy().tolist())
    all_logits = torch.cat(all_logits, dim=0)
    all_labels_t = torch.tensor(all_labels)
    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_logits.argmax(dim=1).numpy())
    cm = confusion_matrix(all_labels, all_logits.argmax(dim=1).numpy())
    top3 = (all_logits.topk(3, dim=1).indices == all_labels_t.unsqueeze(1)).any(dim=1).float().mean().item()
    top5 = (all_logits.topk(5, dim=1).indices == all_labels_t.unsqueeze(1)).any(dim=1).float().mean().item()
    return avg_loss, acc, cm, top3, top5


def train_one_epoch(model, dataloader, criterion, optimizer, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(x, frame_mask=frame_mask)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total


def run_training(model_name, train_dataset, val_dataset, test_dataset, num_classes,
                 output_dir="S3_train", device="cuda", batch_size=64,
                 lr=5e-4, weight_decay=1e-4, max_epochs=50, early_stopping_patience=10,
                 grad_clip=1.0, num_workers=4, seed=42):
    set_seed(seed)

    idx_to_label = train_dataset.idx_to_label

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(device == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=(device == "cuda"))

    model = create_model(model_name, num_classes=num_classes)
    model.to(device)
    param_count = model.count_parameters()
    print(f"[{model_name}] Parameters: {param_count}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    early_stopping = EarlyStopping(patience=early_stopping_patience, mode="max")

    log_path = os.path.join(output_dir, "logs", f"{model_name}_train_log.csv")
    best_ckpt_path = os.path.join(output_dir, "checkpoints", f"{model_name}_best.pth")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.makedirs(os.path.dirname(best_ckpt_path), exist_ok=True)

    log_header = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(log_header)

    best_val_acc = 0.0
    best_epoch = -1

    for epoch in range(1, max_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, grad_clip)
        val_loss, val_acc, _ = evaluate_model(model, val_loader, criterion, device)

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, train_acc, val_loss, val_acc])

        print(f"[{model_name}] Epoch {epoch:3d}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "param_count": param_count,
            }, best_ckpt_path)

        if early_stopping(epoch, val_acc):
            print(f"[{model_name}] Early stopping at epoch {epoch}")
            break

    # Load best checkpoint and run full evaluation on train/val/test
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    train_loss, train_acc, train_cm, train_top3, train_top5 = evaluate_full(model, train_loader, criterion, device)
    val_loss, val_acc, val_cm, val_top3, val_top5 = evaluate_full(model, val_loader, criterion, device)
    test_loss, test_acc, test_cm, test_top3, test_top5 = evaluate_full(model, test_loader, criterion, device)

    train_val_gap = train_acc - val_acc
    val_test_gap = val_acc - test_acc

    print(f"[{model_name}] Best epoch {best_epoch}: train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, test_acc={test_acc:.4f}")

    # Save confusion matrices
    cm_path = os.path.join(output_dir, "results", f"{model_name}_confusion_matrices.npz")
    os.makedirs(os.path.dirname(cm_path), exist_ok=True)
    np.savez(cm_path, train_cm=train_cm, val_cm=val_cm, test_cm=test_cm)

    metrics = {
        "model": model_name,
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "test_loss": float(test_loss),
        "train_acc": float(train_acc),
        "val_acc": float(val_acc),
        "test_acc": float(test_acc),
        "train_top3_acc": float(train_top3),
        "val_top3_acc": float(val_top3),
        "test_top3_acc": float(test_top3),
        "train_top5_acc": float(train_top5),
        "val_top5_acc": float(val_top5),
        "test_top5_acc": float(test_top5),
        "train_val_gap": float(train_val_gap),
        "val_test_gap": float(val_test_gap),
        "best_epoch": best_epoch,
        "param_count": param_count,
        "checkpoint_path": best_ckpt_path,
        "per_class_accuracy": {
            "train": compute_per_class_accuracy(train_cm, idx_to_label),
            "val": compute_per_class_accuracy(val_cm, idx_to_label),
            "test": compute_per_class_accuracy(test_cm, idx_to_label),
        },
    }

    return metrics, model


def load_config(config_path="S3_train/configs/S3_baseline.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()
    train_cfg = cfg["training"]
    out_cfg = cfg["output"]
    split_cfg = cfg["split"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["S3_small", "S3_base", "S3_large"])
    parser.add_argument("--config", type=str, default="S3_train/configs/S3_baseline.yaml")
    parser.add_argument("--output_dir", type=str, default=out_cfg["root_dir"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=train_cfg["batch_size"])
    parser.add_argument("--lr", type=float, default=train_cfg["learning_rate"])
    parser.add_argument("--weight_decay", type=float, default=train_cfg["weight_decay"])
    parser.add_argument("--max_epochs", type=int, default=train_cfg["max_epochs"])
    parser.add_argument("--patience", type=int, default=train_cfg["early_stopping_patience"])
    parser.add_argument("--grad_clip", type=float, default=train_cfg["gradient_clip_norm"])
    parser.add_argument("--num_workers", type=int, default=train_cfg["num_workers"])
    parser.add_argument("--seed", type=int, default=train_cfg["seed"])
    args = parser.parse_args()

    split_dir = os.path.join(args.output_dir, "splits")
    npz_base = "data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences"

    label_to_idx, num_classes = GlossDataset.build_label_mapping(os.path.join(split_dir, "train.csv"))

    train_dataset = GlossDataset(os.path.join(split_dir, "train.csv"), label_to_idx, npz_base)
    val_dataset = GlossDataset(os.path.join(split_dir, "val.csv"), label_to_idx, npz_base)
    test_dataset = GlossDataset(os.path.join(split_dir, "test.csv"), label_to_idx, npz_base)

    metrics, model = run_training(
        model_name=args.model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        num_classes=num_classes,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        early_stopping_patience=args.patience,
        grad_clip=args.grad_clip,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    metrics_path = os.path.join(args.output_dir, "results", f"{args.model}_metrics.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
