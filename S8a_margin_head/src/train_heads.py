"""
S8a: Train Linear / CosFace / ArcFace heads on frozen S5 embeddings.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import json
import csv
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from S8a_margin_head.src.heads import LinearHead, CosFaceHead, ArcFaceHead
from S8a_margin_head.src.utils import (
    EmbeddingDataset, EarlyStopping, set_seed, run_s8a_preflight
)


@torch.no_grad()
def evaluate_head(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in dataloader:
        x = batch["embedding"].to(device)
        y = batch["label"].to(device)
        logits = model.get_logits(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


def train_one_head(head_type, s, m, eps, train_dataset, val_dataset, device, cfg, output_cfg):
    train_loader = DataLoader(train_dataset, batch_size=cfg["training"]["batch_size"],
                              shuffle=True, num_workers=cfg["training"]["num_workers"])
    val_loader = DataLoader(val_dataset, batch_size=cfg["training"]["batch_size"],
                            shuffle=False, num_workers=cfg["training"]["num_workers"])

    num_classes = 80
    emb_dim = train_dataset.embeddings.shape[1]

    if head_type == "linear":
        model = LinearHead(emb_dim, num_classes)
    elif head_type == "cosface":
        model = CosFaceHead(emb_dim, num_classes, s=s, m=m)
    elif head_type == "arcface":
        model = ArcFaceHead(emb_dim, num_classes, s=s, m=m, eps=eps)
    else:
        raise ValueError(f"Unknown head_type: {head_type}")

    model.to(device)
    param_count = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"],
                                  weight_decay=cfg["training"]["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    criterion_eval = nn.CrossEntropyLoss()  # eval always uses plain logits

    early_stopper = EarlyStopping(
        patience=cfg["training"]["early_stopping_patience"],
        mode=cfg["training"]["early_stopping_mode"],
    )

    log_dir = output_cfg["log_dir"]
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"S8a_{head_type}_head_train_log.csv")
    log_file = open(log_path, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["epoch", "train_loss", "train_top1", "val_loss", "val_top1"])

    best_val_acc = 0.0
    best_epoch = -1
    best_state = None
    gradient_clip = cfg["training"]["gradient_clip_norm"]

    for epoch in range(1, cfg["training"]["max_epochs"] + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            x = batch["embedding"].to(device)
            y = batch["label"].to(device)

            # CosFace/ArcFace need labels for margin; Linear ignores it
            if head_type == "linear":
                logits = model(x)
            else:
                logits = model(x, labels=y)

            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            if gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)

        train_loss = total_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate_head(model, val_loader, criterion_eval, device)

        writer.writerow([epoch, f"{train_loss:.6f}", f"{train_acc:.6f}", f"{val_loss:.6f}", f"{val_acc:.6f}"])

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if early_stopper(epoch, val_acc):
            print(f"  [{head_type}] Early stopping at epoch {epoch}, best_val={best_val_acc:.4f} at epoch {best_epoch}")
            break

    log_file.close()

    # Save checkpoint
    ckpt_dir = output_cfg["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"S8a_{head_type}_head_best.pth")
    torch.save({
        "head_state_dict": best_state,
        "epoch": best_epoch,
        "best_val_top1_accuracy": best_val_acc,
        "config": cfg,
        "label_to_idx": {str(g): i for i, g in enumerate(sorted(train_dataset.gloss_names))},
        "idx_to_label": {i: str(g) for i, g in enumerate(sorted(set(train_dataset.gloss_names)))},
        "head_type": head_type,
        "s": s if head_type != "linear" else None,
        "m": m if head_type != "linear" else None,
    }, ckpt_path)
    print(f"  [{head_type}] Saved best checkpoint: {ckpt_path} (epoch={best_epoch}, val={best_val_acc:.4f})")

    return {
        "head_type": head_type,
        "parameter_count": param_count,
        "best_epoch": best_epoch,
        "best_val_top1_accuracy": best_val_acc,
        "batch_size": cfg["training"]["batch_size"],
        "learning_rate": cfg["training"]["learning_rate"],
        "weight_decay": cfg["training"]["weight_decay"],
        "s": s,
        "m": m,
        "device": device,
        "seed": cfg["training"]["seed"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="S8a_margin_head/configs/S8a_margin_head.yaml")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = args.device
    train_csv = cfg["data"]["train_csv"]
    val_csv = cfg["data"]["val_csv"]
    test_csv = cfg["data"]["test_csv"]
    checkpoint_path = cfg["model"]["checkpoint_path"]
    config_path_cfg = cfg["model"]["config_path"]
    s7_emb_dir = cfg["embedding"]["s7_embeddings_dir"]
    output_cfg = cfg["output"]

    # Preflight
    print("=" * 60)
    print("[S8a] Running preflight check...")
    errors = run_s8a_preflight(checkpoint_path, config_path_cfg, train_csv, val_csv, test_csv, s7_emb_dir)
    if errors:
        print("[S8a] Preflight FAILED. Aborting.")
        sys.exit(1)
    print("=" * 60)

    set_seed(cfg["training"]["seed"])
    print(f"[S8a] Device: {device}, Seed: {cfg['training']['seed']}")

    # Load embeddings
    print("[S8a] Loading embeddings...")
    train_dataset = EmbeddingDataset(os.path.join(s7_emb_dir, "train_final_embedding.npz"))
    val_dataset = EmbeddingDataset(os.path.join(s7_emb_dir, "val_final_embedding.npz"))
    print(f"[S8a] Train: {len(train_dataset)}, Val: {len(val_dataset)}, Embedding dim: {train_dataset.embeddings.shape[1]}")

    # Train all heads
    training_summaries = []
    heads_config = cfg["heads"]

    for head_cfg in heads_config:
        head_type = head_cfg["type"]
        s = head_cfg["s"]
        m = head_cfg["m"]
        eps = head_cfg.get("eps", 1e-7)

        print(f"\n[S8a] Training {head_type.upper()} head...")
        summary = train_one_head(head_type, s, m, eps, train_dataset, val_dataset, device, cfg, output_cfg)
        training_summaries.append(summary)

    # Save training summaries
    os.makedirs(output_cfg["results_dir"], exist_ok=True)
    summary_path = os.path.join(output_cfg["results_dir"], "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(training_summaries, f, indent=2)
    print(f"\n[S8a] Saved training_summary.json")

    # CSV version
    summary_csv = os.path.join(output_cfg["results_dir"], "training_summary.csv")
    import pandas as pd
    pd.DataFrame(training_summaries).to_csv(summary_csv, index=False)
    print(f"[S8a] Saved training_summary.csv")

    print("\n[S8a] Head training complete.")


if __name__ == "__main__":
    main()
