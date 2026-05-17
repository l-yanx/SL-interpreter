"""
Train signer classifier probes on frozen S3_base embeddings.

For each of 3 embedding types × 2 probe types (linear/mlp) = 6 models:
- Load S3a pre-extracted embeddings
- Align with probe split
- Train with early stopping
- Save checkpoint, log CSV, metrics JSON
"""
import os
import sys
import csv
import json
import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from utils import (
    build_path, load_s3a_embeddings, create_probe, evaluate_probe,
    save_metrics, save_checkpoint,
    EMBEDDING_NAMES,
    S3A_EMB_DIR, S3B_SPLIT_DIR, S3B_CKPT_DIR, S3B_LOG_DIR, S3B_RESULTS_DIR,
)

# Training config
SEED = 42
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
GRAD_CLIP = 1.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROBE_TYPES = ["linear", "mlp"]


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_probe_data(embedding_data_all_splits, probe_df, signer_to_idx, id_to_signer_idx):
    """
    Match embedding data to probe split samples using (signer_id, sample_id).
    Returns X [N, C], y [N] aligned with probe split.
    """
    # Collect all embedding samples from S3a into lookup
    emb_lookup = {}
    for s3_split in ["train", "val", "test"]:
        ed = embedding_data_all_splits[s3_split]
        for i in range(len(ed["embedding"])):
            key = (int(ed["signer_id"][i]), str(ed["sample_id"][i]))
            emb_lookup[key] = ed["embedding"][i]

    X_list, y_list = [], []
    missing = 0
    for _, row in probe_df.iterrows():
        key = (int(row["participant_id"]), str(row["sequence_id"]))
        if key in emb_lookup:
            X_list.append(emb_lookup[key])
            y_list.append(signer_to_idx[int(row["participant_id"])])
        else:
            missing += 1

    if missing > 0:
        print(f"    Warning: {missing} samples not found in S3a embeddings")

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y


def train_one_probe(embedding_name, probe_type, X_train, y_train, X_val, y_val,
                    num_signers, input_dim):
    """Train a single probe classifier. Returns best model state and metrics."""
    set_seed(SEED)

    model = create_probe(probe_type, input_dim, num_signers).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    param_count = sum(p.numel() for p in model.parameters())

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    log_path = os.path.join(S3B_LOG_DIR, f"{embedding_name}_{probe_type}_probe_log.csv")
    ckpt_path = os.path.join(S3B_CKPT_DIR, f"{embedding_name}_{probe_type}_probe_best.pth")
    os.makedirs(S3B_LOG_DIR, exist_ok=True)
    os.makedirs(S3B_CKPT_DIR, exist_ok=True)

    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0

    with open(log_path, "w", newline="") as logf:
        writer = csv.writer(logf)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            # Shuffle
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

    # Save best model
    model.load_state_dict(best_state)
    torch.save({
        "model_state_dict": best_state,
        "epoch": best_epoch,
        "val_acc": best_val_acc,
        "input_dim": input_dim,
        "num_signers": num_signers,
        "probe_type": probe_type,
    }, ckpt_path)

    return {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "param_count": param_count,
        "checkpoint_path": ckpt_path,
    }


def main():
    os.makedirs(S3B_CKPT_DIR, exist_ok=True)
    os.makedirs(S3B_LOG_DIR, exist_ok=True)
    os.makedirs(S3B_RESULTS_DIR, exist_ok=True)

    # Load probe split
    import pandas as pd
    probe_train = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_train.csv"))
    probe_val = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_val.csv"))
    probe_test = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_test.csv"))

    with open(os.path.join(S3B_SPLIT_DIR, "probe_split_summary.json")) as f:
        summary = json.load(f)

    signer_to_idx = {int(k): v for k, v in summary["signer_to_idx"].items()}
    num_signers = len(signer_to_idx)
    print(f"Probe split: train={len(probe_train)}, val={len(probe_val)}, test={len(probe_test)}, signers={num_signers}")

    # Load all S3a embeddings
    s3a_data = load_s3a_embeddings()
    print("Loaded S3a embeddings")

    all_results = []

    for emb_name in EMBEDDING_NAMES:
        # Prepare data
        X_train, y_train = build_probe_data(s3a_data[emb_name], probe_train, signer_to_idx, None)
        X_val, y_val = build_probe_data(s3a_data[emb_name], probe_val, signer_to_idx, None)
        X_test, y_test = build_probe_data(s3a_data[emb_name], probe_test, signer_to_idx, None)
        input_dim = X_train.shape[1]
        print(f"\n{emb_name}: input_dim={input_dim}, train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

        for probe_type in PROBE_TYPES:
            print(f"  Training {probe_type} probe...")
            train_info = train_one_probe(
                emb_name, probe_type, X_train, y_train, X_val, y_val,
                num_signers, input_dim
            )

            # Evaluate on test set
            model = create_probe(probe_type, input_dim, num_signers).to(DEVICE)
            ckpt = torch.load(train_info["checkpoint_path"], map_location=DEVICE, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            criterion = nn.CrossEntropyLoss()

            train_loss, train_acc, train_pc = evaluate_probe(model, X_train, y_train, criterion, DEVICE)
            val_loss, val_acc, val_pc = evaluate_probe(model, X_val, y_val, criterion, DEVICE)
            test_loss, test_acc, test_pc = evaluate_probe(model, X_test, y_test, criterion, DEVICE)

            random_baseline = summary["random_baseline_accuracy"]
            majority_baseline = summary["majority_baseline_accuracy"]

            metrics = {
                "embedding_type": emb_name,
                "probe_type": probe_type,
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
                "per_class_accuracy": test_pc,
                "checkpoint_path": train_info["checkpoint_path"],
            }

            metrics_path = os.path.join(
                S3B_RESULTS_DIR, f"{emb_name}_{probe_type}_probe_metrics.json"
            )
            save_metrics(metrics, metrics_path)
            all_results.append(metrics)
            print(f"    Test acc={test_acc:.4f} (random={random_baseline:.4f}, majority={majority_baseline:.4f})")

    # Save comparison CSV
    comparison_path = os.path.join(S3B_RESULTS_DIR, "signer_probe_comparison.csv")
    fields = ["embedding_type", "probe_type", "input_dim", "num_signers",
              "train_loss", "val_loss", "test_loss",
              "train_acc", "val_acc", "test_acc",
              "best_epoch", "param_count",
              "random_baseline", "majority_baseline", "normalized_test_acc"]
    with open(comparison_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r.get(k, "") for k in fields})
    print(f"\nSaved signer_probe_comparison.csv")

    print("\nAll probes trained.")


if __name__ == "__main__":
    main()
