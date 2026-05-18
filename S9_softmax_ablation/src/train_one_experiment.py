"""
Train a single S9 ablation experiment.
Parameterized by dropout, label_smoothing, classifier_type, weight_decay, lambda_signer_loss.
"""
import sys
import os
import json
import csv
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from S9_softmax_ablation.src.dataset import S9Dataset
from S9_softmax_ablation.src.models import S9Model
from S9_softmax_ablation.src.utils import (
    set_seed, EarlyStopping, evaluate_gloss, evaluate_topk,
    compute_gate_stats, save_predictions_topk,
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

    all_gates_cat = np.concatenate(all_gates, axis=0)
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


def run_experiment(config, output_dir="S9_softmax_ablation", device="cuda"):
    exp_name = config["experiment_name"]
    lambda_signer_loss = config["lambda_signer_loss"]
    dropout = config["dropout"]
    label_smoothing = config["label_smoothing"]
    classifier_type = config["classifier_type"]
    normalized_softmax_scale = config.get("normalized_softmax_scale", 30.0)
    weight_decay = config["weight_decay"]

    # Shared training settings
    seed = 42
    lr = 5e-4
    batch_size = 64
    max_epochs = 50
    early_stopping_patience = 10
    grad_clip = 1.0
    num_workers = 4
    lambda_grl = 1.0

    # Data paths
    train_csv = "S3_train/splits/train.csv"
    val_csv = "S3_train/splits/val.csv"
    test_csv = "S3_train/splits/test.csv"
    npz_base = "data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences"

    set_seed(seed)

    label_to_idx, num_gloss = S9Dataset.build_label_mapping(train_csv)
    signer_to_idx, num_signers = S9Dataset.build_signer_mapping(train_csv)
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    idx_to_signer = {v: k for k, v in signer_to_idx.items()}

    print(f"[{exp_name}] num_gloss={num_gloss}, num_train_signers={num_signers}")

    train_dataset = S9Dataset(train_csv, label_to_idx, signer_to_idx, npz_base)
    val_dataset = S9Dataset(val_csv, label_to_idx, signer_to_idx, npz_base)
    test_dataset = S9Dataset(test_csv, label_to_idx, signer_to_idx, npz_base)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(device == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=(device == "cuda"))

    model = S9Model(
        input_dim=372,
        cnn_channels=[128, 256, 256],
        kernel_size=5,
        transformer_hidden_dim=256,
        transformer_heads=4,
        transformer_layers=2,
        transformer_ffn_dim=512,
        dropout=dropout,
        num_gloss=num_gloss,
        num_signers=num_signers,
        classifier_type=classifier_type,
        normalized_softmax_scale=normalized_softmax_scale,
    )
    model.to(device)
    param_count = model.count_parameters()
    print(f"[{exp_name}] Parameters: {param_count}")

    gloss_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    signer_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    early_stopping = EarlyStopping(patience=early_stopping_patience, mode="max")

    log_path = os.path.join(output_dir, "logs", f"{exp_name}_train_log.csv")
    best_ckpt_path = os.path.join(output_dir, "checkpoints", f"{exp_name}_best.pth")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.makedirs(os.path.dirname(best_ckpt_path), exist_ok=True)

    log_header = [
        "epoch", "train_total_loss", "train_gloss_loss", "train_signer_loss",
        "train_gloss_accuracy", "train_signer_accuracy",
        "train_channel_gate_mean", "train_channel_gate_std",
        "val_gloss_loss", "val_gloss_accuracy", "learning_rate",
    ]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(log_header)

    best_val_acc = -float("inf")
    best_epoch = -1

    for epoch in range(1, max_epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, gloss_criterion, signer_criterion,
            optimizer, device, lambda_grl, lambda_signer_loss, grad_clip,
        )

        val_gloss_loss, val_gloss_acc, _ = evaluate_gloss(model, val_loader, gloss_criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch,
                train_metrics["total_loss"], train_metrics["gloss_loss"],
                train_metrics["signer_loss"], train_metrics["gloss_accuracy"],
                train_metrics["signer_accuracy"],
                train_metrics["gate_mean"], train_metrics["gate_std"],
                val_gloss_loss, val_gloss_acc,
                current_lr,
            ])

        print(f"[{exp_name}] Epoch {epoch:3d}: "
              f"T_loss={train_metrics['total_loss']:.4f}, "
              f"T_gloss={train_metrics['gloss_loss']:.4f}, "
              f"T_sign={train_metrics['signer_loss']:.4f}, "
              f"T_gloss_acc={train_metrics['gloss_accuracy']:.4f}, "
              f"T_sign_acc={train_metrics['signer_accuracy']:.4f}, "
              f"gate_m={train_metrics['gate_mean']:.4f}, "
              f"gate_s={train_metrics['gate_std']:.4f}, "
              f"V_acc={val_gloss_acc:.4f}")

        if val_gloss_acc > best_val_acc:
            best_val_acc = val_gloss_acc
            best_epoch = epoch
            config_dict = {
                "experiment_name": exp_name,
                "input_dim": 372,
                "cnn_channels": [128, 256, 256],
                "kernel_size": 5,
                "transformer_hidden_dim": 256,
                "transformer_heads": 4,
                "transformer_layers": 2,
                "transformer_ffn_dim": 512,
                "dropout": dropout,
                "num_gloss": num_gloss,
                "num_signers": num_signers,
                "lambda_grl": lambda_grl,
                "lambda_signer_loss": lambda_signer_loss,
                "label_smoothing": label_smoothing,
                "classifier_type": classifier_type,
                "normalized_softmax_scale": normalized_softmax_scale,
                "weight_decay": weight_decay,
                "attention_reduction": 4,
            }
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_top1_accuracy": best_val_acc,
                "config": config_dict,
                "label_to_idx": label_to_idx,
                "idx_to_label": idx_to_label,
                "signer_to_idx": signer_to_idx,
                "idx_to_signer": idx_to_signer,
                "param_count": param_count,
            }, best_ckpt_path)

        if early_stopping(epoch, val_gloss_acc):
            print(f"[{exp_name}] Early stopping at epoch {epoch}")
            break

    # Load best checkpoint
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    # Final evaluation on train/val/test with Top-K
    train_results = evaluate_topk(model, train_loader, gloss_criterion, device)
    val_results = evaluate_topk(model, val_loader, gloss_criterion, device)
    test_results = evaluate_topk(model, test_loader, gloss_criterion, device)

    # Gate stats on train set
    gate_stats = compute_gate_stats(model, train_loader, device)

    # Signer metrics on train set
    model.eval()
    train_sign_correct = 0
    train_sign_total = 0
    train_sign_loss_sum = 0.0
    for batch in train_loader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        signer_labels = batch["signer_label"].to(device)
        outputs = model(x, frame_mask=frame_mask)
        sign_loss = signer_criterion(outputs["signer_logits"], signer_labels)
        train_sign_loss_sum += sign_loss.item() * x.size(0)
        sign_preds = outputs["signer_logits"].argmax(dim=1)
        train_sign_correct += (sign_preds == signer_labels).sum().item()
        train_sign_total += x.size(0)
    train_signer_loss = train_sign_loss_sum / train_sign_total
    train_signer_acc = train_sign_correct / train_sign_total

    # Gaps
    top1_train_val_gap = train_results["top1_acc"] - val_results["top1_acc"]
    top3_train_val_gap = train_results["top3_acc"] - val_results["top3_acc"]
    top5_train_val_gap = train_results["top5_acc"] - val_results["top5_acc"]
    top1_val_test_gap = val_results["top1_acc"] - test_results["top1_acc"]
    top3_val_test_gap = val_results["top3_acc"] - test_results["top3_acc"]
    top5_val_test_gap = val_results["top5_acc"] - test_results["top5_acc"]

    # Rank distribution proportions
    n_total = sum(test_results["rank_distribution"].values())
    rank_dist_prop = {k: v / max(n_total, 1) for k, v in test_results["rank_distribution"].items()}

    # Save predictions
    save_predictions_topk(train_results, idx_to_label,
                          os.path.join(output_dir, "predictions", f"{exp_name}_train_predictions_topk.csv"))
    save_predictions_topk(val_results, idx_to_label,
                          os.path.join(output_dir, "predictions", f"{exp_name}_val_predictions_topk.csv"))
    save_predictions_topk(test_results, idx_to_label,
                          os.path.join(output_dir, "predictions", f"{exp_name}_test_predictions_topk.csv"))

    # Compile metrics
    metrics = {
        "experiment_name": exp_name,
        "lambda_signer_loss": lambda_signer_loss,
        "dropout": dropout,
        "label_smoothing": label_smoothing,
        "classifier_type": classifier_type,
        "weight_decay": weight_decay,
        "train_top1": float(train_results["top1_acc"]),
        "train_top3": float(train_results["top3_acc"]),
        "train_top5": float(train_results["top5_acc"]),
        "val_top1": float(val_results["top1_acc"]),
        "val_top3": float(val_results["top3_acc"]),
        "val_top5": float(val_results["top5_acc"]),
        "test_top1": float(test_results["top1_acc"]),
        "test_top3": float(test_results["top3_acc"]),
        "test_top5": float(test_results["top5_acc"]),
        "train_val_gap_top1": float(top1_train_val_gap),
        "train_val_gap_top3": float(top3_train_val_gap),
        "train_val_gap_top5": float(top5_train_val_gap),
        "val_test_gap_top1": float(top1_val_test_gap),
        "val_test_gap_top3": float(top3_val_test_gap),
        "val_test_gap_top5": float(top5_val_test_gap),
        "train_gloss_loss": float(train_results["loss"]),
        "val_gloss_loss": float(val_results["loss"]),
        "test_gloss_loss": float(test_results["loss"]),
        "train_signer_loss": float(train_signer_loss),
        "train_signer_accuracy": float(train_signer_acc),
        "channel_gate_mean": gate_stats["gate_mean"],
        "channel_gate_std": gate_stats["gate_std"],
        "channel_gate_min": gate_stats["gate_min"],
        "channel_gate_max": gate_stats["gate_max"],
        "best_epoch": best_epoch,
        "param_count": param_count,
        "test_rank_distribution": test_results["rank_distribution"],
        "test_rank_distribution_prop": rank_dist_prop,
    }

    # Save metrics
    metrics_path = os.path.join(output_dir, "results", f"{exp_name}_metrics.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[{exp_name}] Best epoch {best_epoch}: "
          f"train_top1={train_results['top1_acc']:.4f}, "
          f"val_top1={val_results['top1_acc']:.4f}, "
          f"test_top1={test_results['top1_acc']:.4f}, "
          f"test_top3={test_results['top3_acc']:.4f}, "
          f"test_top5={test_results['top5_acc']:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config")
    parser.add_argument("--output_dir", type=str, default="S9_softmax_ablation")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print(f"[train_one_experiment] Starting: {config['experiment_name']}")
    print(f"  lambda_signer_loss={config['lambda_signer_loss']}")
    print(f"  dropout={config['dropout']}")
    print(f"  label_smoothing={config['label_smoothing']}")
    print(f"  classifier_type={config['classifier_type']}")
    print(f"  weight_decay={config['weight_decay']}")

    metrics = run_experiment(config, output_dir=args.output_dir, device=args.device)

    print(f"[train_one_experiment] Completed: {config['experiment_name']}")
    return metrics


if __name__ == "__main__":
    main()
