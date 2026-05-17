"""
S4 evaluation: compute gloss classification metrics for a trained S4 model.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import json
import argparse
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix

from src.dataset import S4Dataset
from src.models import S4Model
from src.utils import set_seed


def top_k_accuracy(logits, labels, k=3):
    topk = logits.topk(k, dim=1).indices
    correct = topk.eq(labels.unsqueeze(1)).any(dim=1)
    return correct.float().mean().item()


def per_class_accuracy(cm, idx_to_label):
    result = {}
    for i in range(len(cm)):
        total = cm[i].sum()
        acc = float(cm[i, i] / total) if total > 0 else 0.0
        result[idx_to_label.get(i, str(i))] = {"accuracy": acc, "total": int(total)}
    return result


@torch.no_grad()
def full_evaluate(model, dataloader, gloss_criterion, device, idx_to_label):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_labels = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        labels = batch["label"].to(device)
        outputs = model(x, frame_mask=frame_mask)
        logits = outputs["gloss_logits"]
        loss = gloss_criterion(logits, labels)
        total_loss += loss.item() * x.size(0)
        all_logits.append(logits.cpu())
        all_labels.extend(labels.cpu().tolist())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels_t = torch.tensor(all_labels)
    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_logits.argmax(dim=1).numpy())
    cm = confusion_matrix(all_labels, all_logits.argmax(dim=1).numpy())
    top3 = top_k_accuracy(all_logits, all_labels_t, k=3)
    top5 = top_k_accuracy(all_logits, all_labels_t, k=5)
    per_class = per_class_accuracy(cm, idx_to_label)
    return avg_loss, acc, cm, top3, top5, per_class


def main():
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="S4_cnn_grl/configs/S4_cnn_grl.yaml")
    parser.add_argument("--checkpoint", type=str, required=True,
                        default="S4_cnn_grl/checkpoints/S4_cnn_grl_best.pth")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    train_cfg = cfg["training"]
    out_cfg = cfg["output"]

    output_dir = args.output_dir if args.output_dir is not None else out_cfg["root_dir"]
    batch_size = args.batch_size if args.batch_size is not None else train_cfg["batch_size"]
    num_workers = args.num_workers if args.num_workers is not None else train_cfg["num_workers"]
    seed = args.seed if args.seed is not None else train_cfg["seed"]

    set_seed(seed)

    train_csv = cfg["data"]["train_csv"]
    val_csv = cfg["data"]["val_csv"]
    test_csv = cfg["data"]["test_csv"]
    npz_base = cfg["data"]["npz_base_dir"]

    ckpt = torch.load(args.checkpoint, map_location=args.device)

    label_to_idx = ckpt.get("label_to_idx")
    signer_to_idx = ckpt.get("signer_to_idx")
    if label_to_idx is None:
        label_to_idx, _ = S4Dataset.build_label_mapping(train_csv)
    if signer_to_idx is None:
        signer_to_idx, _ = S4Dataset.build_signer_mapping(train_csv)

    idx_to_label = {v: k for k, v in label_to_idx.items()}
    num_gloss = len(label_to_idx)
    num_signers = len(signer_to_idx)

    train_dataset = S4Dataset(train_csv, label_to_idx, signer_to_idx, npz_base)
    val_dataset = S4Dataset(val_csv, label_to_idx, signer_to_idx, npz_base)
    test_dataset = S4Dataset(test_csv, label_to_idx, signer_to_idx, npz_base)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=(args.device == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(args.device == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=(args.device == "cuda"))

    model_config = ckpt.get("config", {})
    model = S4Model(
        input_dim=model_config.get("input_dim", 372),
        cnn_channels=model_config.get("cnn_channels", [128, 256, 256]),
        kernel_size=model_config.get("kernel_size", 5),
        transformer_hidden_dim=model_config.get("transformer_hidden_dim", 256),
        transformer_heads=model_config.get("transformer_heads", 4),
        transformer_layers=model_config.get("transformer_layers", 2),
        transformer_ffn_dim=model_config.get("transformer_ffn_dim", 512),
        dropout=model_config.get("dropout", 0.2),
        num_gloss=num_gloss,
        num_signers=num_signers,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(args.device)

    gloss_criterion = nn.CrossEntropyLoss()

    train_loss, train_acc, train_cm, train_top3, train_top5, train_per_class = full_evaluate(
        model, train_loader, gloss_criterion, args.device, idx_to_label)
    val_loss, val_acc, val_cm, val_top3, val_top5, val_per_class = full_evaluate(
        model, val_loader, gloss_criterion, args.device, idx_to_label)
    test_loss, test_acc, test_cm, test_top3, test_top5, test_per_class = full_evaluate(
        model, test_loader, gloss_criterion, args.device, idx_to_label)

    results = {
        "model": "S4_cnn_grl",
        "best_epoch": ckpt.get("epoch", ckpt.get("best_val_gloss_accuracy", -1)),
        "param_count": ckpt.get("param_count", -1),
        "train": {"loss": train_loss, "accuracy": train_acc,
                   "top3_accuracy": train_top3, "top5_accuracy": train_top5},
        "val": {"loss": val_loss, "accuracy": val_acc,
                 "top3_accuracy": val_top3, "top5_accuracy": val_top5},
        "test": {"loss": test_loss, "accuracy": test_acc,
                  "top3_accuracy": test_top3, "top5_accuracy": test_top5},
        "train_val_gap": train_acc - val_acc,
        "val_test_gap": val_acc - test_acc,
        "per_class_accuracy": {
            "train": train_per_class,
            "val": val_per_class,
            "test": test_per_class,
        },
    }

    metrics_path = os.path.join(output_dir, "results", "S4_cnn_grl_metrics.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[S4_cnn_grl] train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, test_acc={test_acc:.4f}")

    cm_dir = os.path.join(output_dir, "results")
    os.makedirs(cm_dir, exist_ok=True)
    np.savez(os.path.join(cm_dir, "S4_cnn_grl_confusion_matrices.npz"),
             train_cm=train_cm, val_cm=val_cm, test_cm=test_cm)


if __name__ == "__main__":
    main()
