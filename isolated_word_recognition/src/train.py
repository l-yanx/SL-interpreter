"""
S5 training: S3_base backbone + Channel Attention GRL signer adversarial branch.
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
from sklearn.metrics import accuracy_score

from src.dataset import S5Dataset
from src.models import S5Model
from src.utils import (
    set_seed, EarlyStopping, run_preflight_check,
    evaluate_gloss, extract_embeddings,
)


def train_one_epoch(model, dataloader, gloss_criterion, signer_criterion,
                    optimizer, device, lambda_grl, lambda_signer_loss, grad_clip=1.0):
    model.train()
    total_loss_sum = 0.0
    gloss_loss_sum = 0.0
    signer_loss_sum = 0.0
    gloss_correct = 0
    signer_correct = 0
    total = 0
    all_gates = []

    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        gloss_labels = batch["label"].to(device)
        signer_labels = batch["signer_label"].to(device)

        optimizer.zero_grad()
        outputs = model(x, frame_mask=frame_mask, lambda_grl=lambda_grl)

        gloss_loss = gloss_criterion(outputs["gloss_logits"], gloss_labels)
        signer_loss = signer_criterion(outputs["signer_logits"], signer_labels)
        loss = gloss_loss + lambda_signer_loss * signer_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss_sum += loss.item() * x.size(0)
        gloss_loss_sum += gloss_loss.item() * x.size(0)
        signer_loss_sum += signer_loss.item() * x.size(0)

        gloss_preds = outputs["gloss_logits"].argmax(dim=1)
        gloss_correct += (gloss_preds == gloss_labels).sum().item()

        signer_preds = outputs["signer_logits"].argmax(dim=1)
        signer_correct += (signer_preds == signer_labels).sum().item()

        all_gates.append(outputs["channel_gate"].detach().cpu().numpy())

        total += x.size(0)

    # Compute gate statistics over all batches in this epoch
    all_gates_cat = np.concatenate(all_gates, axis=0)  # [total_samples, 256]
    gate_mean = float(all_gates_cat.mean())
    gate_std = float(all_gates_cat.std())

    return {
        "total_loss": total_loss_sum / total,
        "gloss_loss": gloss_loss_sum / total,
        "signer_loss": signer_loss_sum / total,
        "gloss_accuracy": gloss_correct / total,
        "signer_accuracy": signer_correct / total,
        "gate_mean": gate_mean,
        "gate_std": gate_std,
    }


def run_training(train_dataset, val_dataset, test_dataset, num_gloss, num_signers,
                 output_dir="S5_channel_attn_grl", device="cuda", batch_size=64,
                 lr=5e-4, weight_decay=1e-4, max_epochs=50,
                 early_stopping_patience=10, grad_clip=1.0,
                 num_workers=4, seed=42, lambda_grl=1.0, lambda_signer_loss=0.1):
    set_seed(seed)

    idx_to_label = train_dataset.idx_to_label
    signer_to_idx = train_dataset.signer_to_idx
    idx_to_signer = {v: k for k, v in signer_to_idx.items()}

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(device == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=(device == "cuda"))

    model = S5Model(
        input_dim=372,
        cnn_channels=[128, 256, 256],
        kernel_size=5,
        transformer_hidden_dim=256,
        transformer_heads=4,
        transformer_layers=2,
        transformer_ffn_dim=512,
        dropout=0.2,
        num_gloss=num_gloss,
        num_signers=num_signers,
    )
    model.to(device)
    param_count = model.count_parameters()
    print(f"[S5] Parameters: {param_count}")

    gloss_criterion = nn.CrossEntropyLoss()
    signer_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    early_stopping = EarlyStopping(patience=early_stopping_patience, mode="max")

    log_path = os.path.join(output_dir, "logs", "S5_channel_attn_grl_train_log.csv")
    best_ckpt_path = os.path.join(output_dir, "checkpoints", "S5_channel_attn_grl_best.pth")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.makedirs(os.path.dirname(best_ckpt_path), exist_ok=True)

    log_header = [
        "epoch", "train_total_loss", "train_gloss_loss", "train_signer_loss",
        "train_gloss_accuracy", "train_signer_accuracy",
        "train_channel_gate_mean", "train_channel_gate_std",
        "val_gloss_loss", "val_gloss_accuracy",
        "test_gloss_loss", "test_gloss_accuracy", "learning_rate",
    ]
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(log_header)

    best_val_acc = -float("inf")
    best_epoch = -1

    for epoch in range(1, max_epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, gloss_criterion, signer_criterion,
            optimizer, device, lambda_grl, lambda_signer_loss, grad_clip,
        )

        val_gloss_loss, val_gloss_acc, _ = evaluate_gloss(model, val_loader, gloss_criterion, device)
        test_gloss_loss, test_gloss_acc, _ = evaluate_gloss(model, test_loader, gloss_criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch,
                train_metrics["total_loss"], train_metrics["gloss_loss"],
                train_metrics["signer_loss"], train_metrics["gloss_accuracy"],
                train_metrics["signer_accuracy"],
                train_metrics["gate_mean"], train_metrics["gate_std"],
                val_gloss_loss, val_gloss_acc,
                test_gloss_loss, test_gloss_acc,
                current_lr,
            ])

        print(f"[S5] Epoch {epoch:3d}: "
              f"T_loss={train_metrics['total_loss']:.4f}, "
              f"T_gloss={train_metrics['gloss_loss']:.4f}, "
              f"T_sign={train_metrics['signer_loss']:.4f}, "
              f"T_gloss_acc={train_metrics['gloss_accuracy']:.4f}, "
              f"T_sign_acc={train_metrics['signer_accuracy']:.4f}, "
              f"gate_m={train_metrics['gate_mean']:.4f}, "
              f"gate_s={train_metrics['gate_std']:.4f}, "
              f"V_acc={val_gloss_acc:.4f}, "
              f"Te_acc={test_gloss_acc:.4f}")

        if val_gloss_acc > best_val_acc:
            best_val_acc = val_gloss_acc
            best_epoch = epoch
            config_dict = {
                "input_dim": 372,
                "cnn_channels": [128, 256, 256],
                "kernel_size": 5,
                "transformer_hidden_dim": 256,
                "transformer_heads": 4,
                "transformer_layers": 2,
                "transformer_ffn_dim": 512,
                "dropout": 0.2,
                "num_gloss": num_gloss,
                "num_signers": num_signers,
                "lambda_grl": lambda_grl,
                "lambda_signer_loss": lambda_signer_loss,
                "attention_reduction": 4,
            }
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_gloss_accuracy": best_val_acc,
                "config": config_dict,
                "label_to_idx": train_dataset.label_to_idx,
                "idx_to_label": idx_to_label,
                "signer_to_idx": signer_to_idx,
                "idx_to_signer": idx_to_signer,
                "param_count": param_count,
            }, best_ckpt_path)

        if early_stopping(epoch, val_gloss_acc):
            print(f"[S5] Early stopping at epoch {epoch}")
            break

    # Load best checkpoint and run final evaluation
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    train_gloss_loss, train_gloss_acc, train_cm = evaluate_gloss(model, train_loader, gloss_criterion, device)
    val_gloss_loss, val_gloss_acc, val_cm = evaluate_gloss(model, val_loader, gloss_criterion, device)
    test_gloss_loss, test_gloss_acc, test_cm = evaluate_gloss(model, test_loader, gloss_criterion, device)

    train_val_gap = train_gloss_acc - val_gloss_acc
    val_test_gap = val_gloss_acc - test_gloss_acc

    # Get final signer + gate metrics from best checkpoint
    model.eval()
    train_sign_correct = 0
    train_sign_total = 0
    train_sign_loss_sum = 0.0
    all_gates = []
    for batch in train_loader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        gloss_labels = batch["label"].to(device)
        signer_labels = batch["signer_label"].to(device)
        outputs = model(x, frame_mask=frame_mask)
        sign_loss = signer_criterion(outputs["signer_logits"], signer_labels)
        train_sign_loss_sum += sign_loss.item() * x.size(0)
        sign_preds = outputs["signer_logits"].argmax(dim=1)
        train_sign_correct += (sign_preds == signer_labels).sum().item()
        train_sign_total += x.size(0)
        all_gates.append(outputs["channel_gate"].detach().cpu().numpy())
    train_signer_loss = train_sign_loss_sum / train_sign_total
    train_signer_acc = train_sign_correct / train_sign_total
    all_gates_cat = np.concatenate(all_gates, axis=0)
    final_gate_mean = float(all_gates_cat.mean())
    final_gate_std = float(all_gates_cat.std())

    print(f"[S5] Best epoch {best_epoch}: train_gloss_acc={train_gloss_acc:.4f}, val_gloss_acc={val_gloss_acc:.4f}, test_gloss_acc={test_gloss_acc:.4f}")

    # Save confusion matrices
    cm_path = os.path.join(output_dir, "results", "S5_channel_attn_grl_confusion_matrices.npz")
    os.makedirs(os.path.dirname(cm_path), exist_ok=True)
    np.savez(cm_path, train_cm=train_cm, val_cm=val_cm, test_cm=test_cm)

    def per_class_accuracy(cm, i2l):
        result = {}
        for i in range(len(cm)):
            t = cm[i].sum()
            acc = float(cm[i, i] / t) if t > 0 else 0.0
            result[i2l.get(i, str(i))] = {"accuracy": acc, "total": int(t)}
        return result

    @torch.no_grad()
    def eval_with_logits(model, loader, criterion, dev):
        model.eval()
        total_l = 0.0
        all_logits = []
        all_labels = []
        for batch in loader:
            x = batch["x"].to(dev)
            fm = batch["frame_mask"].to(dev)
            lbl = batch["label"].to(dev)
            out = model(x, frame_mask=fm)
            loss = criterion(out["gloss_logits"], lbl)
            total_l += loss.item() * x.size(0)
            all_logits.append(out["gloss_logits"].cpu())
            all_labels.extend(lbl.cpu().tolist())
        all_logits = torch.cat(all_logits, dim=0)
        all_labels_t = torch.tensor(all_labels)
        avg_l = total_l / len(all_labels)
        acc = accuracy_score(all_labels, all_logits.argmax(dim=1).numpy())
        top3 = (all_logits.topk(3, dim=1).indices == all_labels_t.unsqueeze(1)).any(dim=1).float().mean().item()
        top5 = (all_logits.topk(5, dim=1).indices == all_labels_t.unsqueeze(1)).any(dim=1).float().mean().item()
        return avg_l, acc, top3, top5

    tr_loss, tr_acc, tr_top3, tr_top5 = eval_with_logits(model, train_loader, gloss_criterion, device)
    va_loss, va_acc, va_top3, va_top5 = eval_with_logits(model, val_loader, gloss_criterion, device)
    te_loss, te_acc, te_top3, te_top5 = eval_with_logits(model, test_loader, gloss_criterion, device)

    metrics = {
        "model": "S5_channel_attn_grl",
        "train_gloss_loss": float(tr_loss),
        "val_gloss_loss": float(va_loss),
        "test_gloss_loss": float(te_loss),
        "train_gloss_accuracy": float(tr_acc),
        "val_gloss_accuracy": float(va_acc),
        "test_gloss_accuracy": float(te_acc),
        "train_top3_accuracy": float(tr_top3),
        "val_top3_accuracy": float(va_top3),
        "test_top3_accuracy": float(te_top3),
        "train_top5_accuracy": float(tr_top5),
        "val_top5_accuracy": float(va_top5),
        "test_top5_accuracy": float(te_top5),
        "train_signer_loss": float(train_signer_loss),
        "train_signer_accuracy": float(train_signer_acc),
        "channel_gate_mean": final_gate_mean,
        "channel_gate_std": final_gate_std,
        "train_val_gloss_gap": float(train_val_gap),
        "val_test_gloss_gap": float(val_test_gap),
        "best_epoch": best_epoch,
        "param_count": param_count,
        "lambda_grl": lambda_grl,
        "lambda_signer_loss": lambda_signer_loss,
        "checkpoint_path": best_ckpt_path,
        "per_class_accuracy": {
            "train": per_class_accuracy(train_cm, idx_to_label),
            "val": per_class_accuracy(val_cm, idx_to_label),
            "test": per_class_accuracy(test_cm, idx_to_label),
        },
    }

    return metrics, model


def load_config(config_path="isolated_word_recognition/configs/s5_channel_attn_grl.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="isolated_word_recognition/configs/s5_channel_attn_grl.yaml")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--grad_clip", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lambda_grl", type=float, default=None)
    parser.add_argument("--lambda_signer_loss", type=float, default=None)
    parser.add_argument("--skip_preflight", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg["training"]
    out_cfg = cfg["output"]
    grl_cfg = cfg["grl"]

    output_dir = args.output_dir if args.output_dir is not None else out_cfg["root_dir"]
    device = args.device
    batch_size = args.batch_size if args.batch_size is not None else train_cfg["batch_size"]
    lr = args.lr if args.lr is not None else train_cfg["learning_rate"]
    weight_decay = args.weight_decay if args.weight_decay is not None else train_cfg["weight_decay"]
    max_epochs = args.max_epochs if args.max_epochs is not None else train_cfg["max_epochs"]
    patience = args.patience if args.patience is not None else train_cfg["early_stopping_patience"]
    grad_clip = args.grad_clip if args.grad_clip is not None else train_cfg["gradient_clip_norm"]
    num_workers = args.num_workers if args.num_workers is not None else train_cfg["num_workers"]
    seed = args.seed if args.seed is not None else train_cfg["seed"]
    lambda_grl = args.lambda_grl if args.lambda_grl is not None else grl_cfg["lambda_grl"]
    lambda_signer_loss = args.lambda_signer_loss if args.lambda_signer_loss is not None else grl_cfg["lambda_signer_loss"]

    train_csv = cfg["data"]["train_csv"]
    val_csv = cfg["data"]["val_csv"]
    test_csv = cfg["data"]["test_csv"]
    npz_base = cfg["data"]["npz_base_dir"]

    if not args.skip_preflight:
        errors = run_preflight_check(train_csv, val_csv, test_csv, npz_base)
        if errors:
            print("[ERROR] Preflight check failed. Use --skip_preflight.")
            sys.exit(1)

    label_to_idx, num_gloss = S5Dataset.build_label_mapping(train_csv)
    signer_to_idx, num_signers = S5Dataset.build_signer_mapping(train_csv)
    idx_to_signer = {v: k for k, v in signer_to_idx.items()}

    print(f"[S5] num_gloss={num_gloss}, num_train_signers={num_signers}")

    train_dataset = S5Dataset(train_csv, label_to_idx, signer_to_idx, npz_base)
    val_dataset = S5Dataset(val_csv, label_to_idx, signer_to_idx, npz_base)
    test_dataset = S5Dataset(test_csv, label_to_idx, signer_to_idx, npz_base)

    metrics, model = run_training(
        train_dataset=train_dataset, val_dataset=val_dataset, test_dataset=test_dataset,
        num_gloss=num_gloss, num_signers=num_signers,
        output_dir=output_dir, device=device, batch_size=batch_size,
        lr=lr, weight_decay=weight_decay, max_epochs=max_epochs,
        early_stopping_patience=patience, grad_clip=grad_clip,
        num_workers=num_workers, seed=seed,
        lambda_grl=lambda_grl, lambda_signer_loss=lambda_signer_loss,
    )

    metrics_path = os.path.join(output_dir, "results", "S5_channel_attn_grl_metrics.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")

    # S5 vs S3_base vs S4 comparison
    s3_base = {"train_acc": 0.9257, "val_acc": 0.7431, "test_acc": 0.7068, "train_val_gap": 0.1826}
    s4 = {"train_acc": 0.8897, "val_acc": 0.7211, "test_acc": 0.7140, "train_val_gap": 0.1685}
    comparison = {
        "S3_base": s3_base,
        "S4_CNN_GRL": s4,
        "S5_ChannelAttn_GRL": {
            "train_acc": metrics["train_gloss_accuracy"],
            "val_acc": metrics["val_gloss_accuracy"],
            "test_acc": metrics["test_gloss_accuracy"],
            "train_val_gap": metrics["train_val_gloss_gap"],
        },
        "delta_vs_S3": {
            "val_acc": metrics["val_gloss_accuracy"] - s3_base["val_acc"],
            "test_acc": metrics["test_gloss_accuracy"] - s3_base["test_acc"],
            "train_val_gap": metrics["train_val_gloss_gap"] - s3_base["train_val_gap"],
        },
        "delta_vs_S4": {
            "val_acc": metrics["val_gloss_accuracy"] - s4["val_acc"],
            "test_acc": metrics["test_gloss_accuracy"] - s4["test_acc"],
            "train_val_gap": metrics["train_val_gloss_gap"] - s4["train_val_gap"],
        },
    }
    comparison_path = os.path.join(output_dir, "results", "S5_vs_S3_S4_comparison.json")
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Comparison saved to {comparison_path}")


if __name__ == "__main__":
    main()
