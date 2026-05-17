"""
Standalone evaluation script for S3b signer probes.
Loads trained probe checkpoints and evaluates on probe_test split.
Generates per-probe metrics JSON (with per-signer accuracy and confusion matrix data).
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from utils import (
    build_path, load_s3a_embeddings, create_probe, evaluate_probe, save_metrics,
    EMBEDDING_NAMES, S3B_SPLIT_DIR, S3B_CKPT_DIR, S3B_RESULTS_DIR,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_probe_data(embedding_data_all_splits, probe_df, signer_to_idx):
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

    if missing:
        print(f"    Warning: {missing} samples not found in S3a embeddings")

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y


def main():
    os.makedirs(S3B_RESULTS_DIR, exist_ok=True)

    # Load probe split info
    with open(os.path.join(S3B_SPLIT_DIR, "probe_split_summary.json")) as f:
        summary = json.load(f)
    signer_to_idx = {int(k): v for k, v in summary["signer_to_idx"].items()}
    idx_to_signer = {v: k for k, v in signer_to_idx.items()}
    num_signers = len(signer_to_idx)

    probe_train = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_train.csv"))
    probe_val = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_val.csv"))
    probe_test = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_test.csv"))

    random_baseline = summary["random_baseline_accuracy"]
    majority_baseline = summary["majority_baseline_accuracy"]

    # Load S3a embeddings
    s3a_data = load_s3a_embeddings()

    criterion = nn.CrossEntropyLoss()

    for emb_name in EMBEDDING_NAMES:
        X_train, y_train = build_probe_data(s3a_data[emb_name], probe_train, signer_to_idx)
        X_val, y_val = build_probe_data(s3a_data[emb_name], probe_val, signer_to_idx)
        X_test, y_test = build_probe_data(s3a_data[emb_name], probe_test, signer_to_idx)
        input_dim = X_train.shape[1]

        for probe_type in ["linear", "mlp"]:
            ckpt_path = os.path.join(S3B_CKPT_DIR, f"{emb_name}_{probe_type}_probe_best.pth")
            if not os.path.exists(ckpt_path):
                print(f"  Skip {emb_name}/{probe_type}: checkpoint not found")
                continue

            model = create_probe(probe_type, input_dim, num_signers).to(DEVICE)
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            param_count = sum(p.numel() for p in model.parameters())

            train_loss, train_acc, train_pc = evaluate_probe(model, X_train, y_train, criterion, DEVICE)
            val_loss, val_acc, val_pc = evaluate_probe(model, X_val, y_val, criterion, DEVICE)
            test_loss, test_acc, test_pc = evaluate_probe(model, X_test, y_test, criterion, DEVICE)

            # Confusion matrix data
            model.eval()
            X_test_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                logits = model(X_test_t)
                preds = logits.argmax(dim=1).cpu().numpy()
            cm = confusion_matrix(y_test, preds)

            # Build per-signer accuracy with signer IDs as keys
            per_signer_accuracy = {}
            for idx, acc in test_pc.items():
                signer_id = idx_to_signer[idx]
                per_signer_accuracy[str(signer_id)] = {"accuracy": acc, "n_samples": int((y_test == idx).sum())}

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
                "best_epoch": ckpt.get("epoch", -1),
                "param_count": param_count,
                "random_baseline": random_baseline,
                "majority_baseline": majority_baseline,
                "normalized_test_acc": test_acc / random_baseline if random_baseline > 0 else 0,
                "per_signer_accuracy": per_signer_accuracy,
                "confusion_matrix": cm.tolist(),
                "checkpoint_path": ckpt_path,
            }

            metrics_path = os.path.join(S3B_RESULTS_DIR, f"{emb_name}_{probe_type}_probe_metrics.json")
            save_metrics(metrics, metrics_path)
            print(f"{emb_name}/{probe_type}: test_acc={test_acc:.4f}, train_acc={train_acc:.4f}")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
