"""
S3 evaluation: compute per-class accuracy, confusion matrix, and full metrics for a trained model.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import json
import argparse
import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from src.dataset import GlossDataset
from src.models import create_model
from src.utils import set_seed


def compute_per_class_accuracy(cm, idx_to_label):
    """Compute per-class accuracy from confusion matrix."""
    per_class = {}
    for i in range(len(cm)):
        total = cm[i].sum()
        acc = cm[i, i] / total if total > 0 else 0.0
        gloss = idx_to_label.get(i, str(i))
        per_class[gloss] = {"accuracy": acc, "total": int(total)}
    return per_class


def top_k_accuracy(logits, labels, k=3):
    topk = logits.topk(k, dim=1).indices
    correct = topk.eq(labels.unsqueeze(1)).any(dim=1)
    return correct.float().mean().item()


@torch.no_grad()
def full_evaluate(model, dataloader, criterion, device, idx_to_label):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_preds = []
    all_labels = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        labels = batch["label"].to(device)
        logits = model(x, frame_mask=frame_mask)
        loss = criterion(logits, labels)
        total_loss += loss.item() * x.size(0)
        all_logits.append(logits.cpu())
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels_t = torch.tensor(all_labels)
    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    top3 = top_k_accuracy(all_logits, all_labels_t, k=3)
    top5 = top_k_accuracy(all_logits, all_labels_t, k=5)
    per_class = compute_per_class_accuracy(cm, idx_to_label)
    return avg_loss, acc, cm, top3, top5, per_class


def main():
    import yaml

    with open("S3_train/configs/S3_baseline.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    train_cfg = cfg["training"]
    out_cfg = cfg["output"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["S3_small", "S3_base", "S3_large"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=out_cfg["root_dir"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=train_cfg["batch_size"])
    parser.add_argument("--num_workers", type=int, default=train_cfg["num_workers"])
    parser.add_argument("--seed", type=int, default=train_cfg["seed"])
    args = parser.parse_args()

    set_seed(args.seed)

    split_dir = os.path.join(args.output_dir, "splits")
    npz_base = "data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences"

    label_to_idx, num_classes = GlossDataset.build_label_mapping(os.path.join(split_dir, "train.csv"))
    idx_to_label = {v: k for k, v in label_to_idx.items()}

    train_dataset = GlossDataset(os.path.join(split_dir, "train.csv"), label_to_idx, npz_base)
    val_dataset = GlossDataset(os.path.join(split_dir, "val.csv"), label_to_idx, npz_base)
    test_dataset = GlossDataset(os.path.join(split_dir, "test.csv"), label_to_idx, npz_base)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=(args.device == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=(args.device == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=(args.device == "cuda"))

    model = create_model(args.model, num_classes=num_classes)
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(args.device)
    criterion = nn.CrossEntropyLoss()

    train_loss, train_acc, train_cm, train_top3, train_top5, train_per_class = full_evaluate(model, train_loader, criterion, args.device, idx_to_label)
    val_loss, val_acc, val_cm, val_top3, val_top5, val_per_class = full_evaluate(model, val_loader, criterion, args.device, idx_to_label)
    test_loss, test_acc, test_cm, test_top3, test_top5, test_per_class = full_evaluate(model, test_loader, criterion, args.device, idx_to_label)

    results = {
        "model": args.model,
        "train": {"loss": train_loss, "accuracy": train_acc, "top3_accuracy": train_top3, "top5_accuracy": train_top5},
        "val": {"loss": val_loss, "accuracy": val_acc, "top3_accuracy": val_top3, "top5_accuracy": val_top5},
        "test": {"loss": test_loss, "accuracy": test_acc, "top3_accuracy": test_top3, "top5_accuracy": test_top5},
        "train_val_gap": train_acc - val_acc,
        "val_test_gap": val_acc - test_acc,
        "best_epoch": ckpt.get("epoch", -1),
        "param_count": ckpt.get("param_count", -1),
        "per_class_accuracy": {
            "train": train_per_class,
            "val": val_per_class,
            "test": test_per_class,
        },
    }

    metrics_path = os.path.join(args.output_dir, "results", f"{args.model}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{args.model}] train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, test_acc={test_acc:.4f}")

    # Save confusion matrices as numpy
    cm_dir = os.path.join(args.output_dir, "results")
    np.savez(os.path.join(cm_dir, f"{args.model}_confusion_matrices.npz"),
             train_cm=train_cm, val_cm=val_cm, test_cm=test_cm)


if __name__ == "__main__":
    main()
