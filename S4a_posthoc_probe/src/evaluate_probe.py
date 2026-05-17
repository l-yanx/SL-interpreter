"""
Standalone evaluation of trained S4a linear signer probes.
Loads probe checkpoints and computes metrics on train/val/test.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import json
import argparse
import numpy as np
import torch
import torch.nn as nn

from src.utils import (
    set_seed, LinearProbe, evaluate_probe, S4A_EMB_DIR, S4A_CKPT_DIR, S4A_RESULTS_DIR,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", type=str, required=True,
                        choices=["cnn_output_pooled", "final_embedding"])
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to probe checkpoint (default: S4a_posthoc_probe/checkpoints/<embedding>_linear_probe_best.pth)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(42)

    emb_name = args.embedding
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpt_path = os.path.join(S4A_CKPT_DIR, f"{emb_name}_linear_probe_best.pth")

    ckpt = torch.load(ckpt_path, map_location=args.device)
    input_dim = ckpt["input_dim"]
    num_signers = ckpt["num_signers"]

    model = LinearProbe(input_dim, num_signers).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    criterion = nn.CrossEntropyLoss()

    results = {"embedding_type": emb_name, "probe_type": "linear",
               "checkpoint": ckpt_path, "best_epoch": ckpt["epoch"]}

    for split in ["train", "val", "test"]:
        emb_path = os.path.join(S4A_EMB_DIR, f"{emb_name}_probe_{split}.npz")
        data = np.load(emb_path, allow_pickle=True)
        X = data["embedding"].astype(np.float32)
        y = data["signer_label"].astype(np.int64)
        loss, acc, per_class = evaluate_probe(model, X, y, criterion, args.device)
        results[f"{split}_loss"] = loss
        results[f"{split}_acc"] = acc
        results[f"{split}_per_class_acc"] = per_class
        print(f"[{emb_name}] {split}: loss={loss:.4f}, acc={acc:.4f}")

    metrics_path = os.path.join(S4A_RESULTS_DIR, f"{emb_name}_linear_probe_metrics.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
