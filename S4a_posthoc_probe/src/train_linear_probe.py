"""
Train linear signer probes on pre-extracted S4 embeddings.

Trains 2 probes:
  - cnn_output_pooled → Linear(256, 21)
  - final_embedding → Linear(256, 21)

Uses same probe split and hyperparameters as S3b.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import csv
import json
import numpy as np
import torch
import torch.nn as nn

from src.utils import (
    set_seed, LinearProbe, evaluate_probe, save_metrics,
    S4A_EMB_DIR, S4A_CKPT_DIR, S4A_LOG_DIR, S4A_RESULTS_DIR,
    S3B_BASELINE, EMBEDDING_NAMES,
)

SEED = 42
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
GRAD_CLIP = 1.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_embeddings(emb_name):
    """Load pre-extracted embeddings organized by probe split."""
    data = {}
    for split in ["train", "val", "test"]:
        path = os.path.join(S4A_EMB_DIR, f"{emb_name}_probe_{split}.npz")
        d = np.load(path, allow_pickle=True)
        data[split] = {
            "embedding": d["embedding"].astype(np.float32),
            "signer_label": d["signer_label"].astype(np.int64),
            "signer_id": d["signer_id"],
            "gloss_name": d["gloss_name"],
            "gloss_label": d["gloss_label"],
            "sample_id": d["sample_id"],
            "npz_path": d["npz_path"],
        }
    return data


def train_one_probe(emb_name, X_train, y_train, X_val, y_val, num_signers, input_dim):
    """Train a linear probe and return best model state dict and metrics."""
    set_seed(SEED)

    model = LinearProbe(input_dim, num_signers).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    param_count = sum(p.numel() for p in model.parameters())

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    log_path = os.path.join(S4A_LOG_DIR, f"{emb_name}_linear_probe_log.csv")
    ckpt_path = os.path.join(S4A_CKPT_DIR, f"{emb_name}_linear_probe_best.pth")
    os.makedirs(S4A_LOG_DIR, exist_ok=True)
    os.makedirs(S4A_CKPT_DIR, exist_ok=True)

    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0

    with open(log_path, "w", newline="") as logf:
        writer = csv.writer(logf)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            perm = torch.randperm(len(X_train_t))
            total_loss = 0.0
            correct = 0

            for i in range(0, len(perm), BATCH_SIZE):
                idxs = perm[i:i + BATCH_SIZE]
                xb = X_train_t[idxs].to(DEVICE)
                yb = y_train_t[idxs].to(DEVICE)

                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

                total_loss += loss.item() * len(idxs)
                correct += (logits.argmax(dim=1) == yb).sum().item()

            train_loss = total_loss / len(X_train_t)
            train_acc = correct / len(X_train_t)

            # Validation
            model.eval()
            with torch.no_grad():
                logits_val = model(X_val_t.to(DEVICE))
                val_loss = criterion(logits_val, y_val_t.to(DEVICE)).item()
                val_acc = (logits_val.argmax(dim=1) == y_val_t.to(DEVICE)).float().mean().item()

            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc])

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"    Early stopping at epoch {epoch}")
                break

    print(f"    Best epoch {best_epoch}: val_acc={best_val_acc:.4f}")

    # Save best checkpoint
    model.load_state_dict(best_state)
    torch.save({
        "model_state_dict": best_state,
        "epoch": best_epoch,
        "val_acc": best_val_acc,
        "input_dim": input_dim,
        "num_signers": num_signers,
        "probe_type": "linear",
    }, ckpt_path)

    return {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "param_count": param_count,
        "checkpoint_path": ckpt_path,
    }


def main():
    os.makedirs(S4A_CKPT_DIR, exist_ok=True)
    os.makedirs(S4A_LOG_DIR, exist_ok=True)
    os.makedirs(S4A_RESULTS_DIR, exist_ok=True)

    # Load probe split summary for signer_to_idx and baselines
    with open(os.path.join("S3b_signer_probe", "splits", "probe_split_summary.json")) as f:
        summary = json.load(f)
    num_signers = summary["num_signers_total"]
    random_baseline = summary["random_baseline_accuracy"]
    majority_baseline = summary["majority_baseline_accuracy"]

    print(f"Probe: num_signers={num_signers}, random_baseline={random_baseline:.4f}, majority_baseline={majority_baseline:.4f}")

    all_results = []

    for emb_name in EMBEDDING_NAMES:
        print(f"\n{'='*60}")
        print(f"Training linear probe: {emb_name}")

        emb_data = load_embeddings(emb_name)
        X_train = emb_data["train"]["embedding"]
        y_train = emb_data["train"]["signer_label"]
        X_val = emb_data["val"]["embedding"]
        y_val = emb_data["val"]["signer_label"]
        X_test = emb_data["test"]["embedding"]
        y_test = emb_data["test"]["signer_label"]

        input_dim = X_train.shape[1]
        print(f"  input_dim={input_dim}, train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

        train_info = train_one_probe(
            emb_name, X_train, y_train, X_val, y_val, num_signers, input_dim
        )

        # Evaluate best model
        model = LinearProbe(input_dim, num_signers).to(DEVICE)
        ckpt = torch.load(train_info["checkpoint_path"], map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        criterion = nn.CrossEntropyLoss()

        train_loss, train_acc, train_pc = evaluate_probe(model, X_train, y_train, criterion, DEVICE)
        val_loss, val_acc, val_pc = evaluate_probe(model, X_val, y_val, criterion, DEVICE)
        test_loss, test_acc, test_pc = evaluate_probe(model, X_test, y_test, criterion, DEVICE)

        s3b_baseline = S3B_BASELINE.get(emb_name, {}).get("linear_test_acc", None)
        delta = test_acc - s3b_baseline if s3b_baseline is not None else None

        metrics = {
            "embedding_type": emb_name,
            "probe_type": "linear",
            "input_dim": input_dim,
            "num_signers": num_signers,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "test_loss": test_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "best_epoch": train_info["best_epoch"],
            "param_count": train_info["param_count"],
            "random_baseline": random_baseline,
            "majority_baseline": majority_baseline,
            "normalized_test_acc": test_acc / random_baseline if random_baseline > 0 else 0,
            "s3b_baseline_test_acc": s3b_baseline,
            "delta_vs_s3b": delta,
            "per_class_accuracy": test_pc,
            "checkpoint_path": train_info["checkpoint_path"],
        }

        metrics_path = os.path.join(S4A_RESULTS_DIR, f"{emb_name}_linear_probe_metrics.json")
        save_metrics(metrics, metrics_path)
        all_results.append(metrics)

        print(f"  test_acc={test_acc:.4f} (S3b baseline={s3b_baseline}, delta={delta:+.4f})")

    # Save comparison CSVs
    comparison_path = os.path.join(S4A_RESULTS_DIR, "S4a_vs_S3b_probe_comparison.json")
    comparison = {
        "S3b_baseline": {
            "cnn_output_pooled_linear_test_acc": 0.8212,
            "final_embedding_linear_test_acc": 0.5052,
        },
        "S4a_results": {
            r["embedding_type"]: {
                "linear_test_acc": r["test_acc"],
                "delta_vs_S3b": r["delta_vs_s3b"],
            }
            for r in all_results
        },
        "random_baseline": random_baseline,
        "majority_baseline": majority_baseline,
    }
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2)

    csv_path = os.path.join(S4A_RESULTS_DIR, "S4a_signer_probe_comparison.csv")
    fields = ["embedding_type", "probe_type", "input_dim", "num_signers",
              "train_loss", "val_loss", "test_loss",
              "train_acc", "val_acc", "test_acc",
              "best_epoch", "param_count",
              "random_baseline", "majority_baseline", "normalized_test_acc",
              "s3b_baseline_test_acc", "delta_vs_s3b"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r.get(k, "") for k in fields})

    print(f"\nComparison saved to {comparison_path}")
    print(f"CSV saved to {csv_path}")
    print("\nAll probes trained.")


if __name__ == "__main__":
    main()
