"""
Plot S4a probe results:
1. cnn_output_pooled linear probe confusion matrix
2. final_embedding linear probe confusion matrix
3. S4a vs S3b probe accuracy comparison
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from src.utils import (
    set_seed, LinearProbe, S4A_EMB_DIR, S4A_CKPT_DIR, S4A_RESULTS_DIR, S4A_FIG_DIR,
    S3B_BASELINE, EMBEDDING_NAMES,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def plot_confusion_matrix(cm, label_names, save_path, title="Confusion Matrix", normalize=True):
    if normalize:
        cm_disp = cm.astype(np.float32)
        row_sums = cm_disp.sum(axis=1, keepdims=True)
        cm_disp = np.divide(cm_disp, row_sums, where=row_sums != 0)
    else:
        cm_disp = cm

    n = len(label_names)
    fig, ax = plt.subplots(figsize=(max(10, n * 0.28), max(8, n * 0.25)))
    im = ax.imshow(cm_disp, cmap="Blues", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(label_names, fontsize=6, rotation=90)
    ax.set_yticklabels(label_names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_comparison_chart(results, save_path):
    """S4a vs S3b bar chart with random/majority baselines."""
    emb_names = ["cnn_output_pooled", "final_embedding"]
    s3b_vals = [S3B_BASELINE[e]["linear_test_acc"] for e in emb_names]
    s4a_vals = [results[e]["linear_test_acc"] for e in emb_names]

    # Load baselines from JSON
    with open(os.path.join("S3b_signer_probe", "splits", "probe_split_summary.json")) as f:
        summary = json.load(f)
    random_bl = summary["random_baseline_accuracy"]
    majority_bl = summary["majority_baseline_accuracy"]

    x = np.arange(len(emb_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width, s3b_vals, width, label="S3b (S3_base)", color="#4472C4")
    bars2 = ax.bar(x, s4a_vals, width, label="S4a (S4_CNN_GRL)", color="#ED7D31")
    ax.axhline(y=random_bl, color="gray", linestyle="--", linewidth=1, label=f"Random ({random_bl:.4f})")
    ax.axhline(y=majority_bl, color="black", linestyle=":", linewidth=1, label=f"Majority ({majority_bl:.4f})")

    ax.set_ylabel("Test Accuracy")
    ax.set_title("S4a vs S3b: Signer Linear Probe Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(["cnn_output_pooled", "final_embedding"], fontsize=11)
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.0)

    # Annotate values
    for bar, val in zip(bars1, s3b_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", fontsize=9)
    for bar, val in zip(bars2, s4a_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", fontsize=9)

    # Add delta annotations
    for i, (s3b, s4a) in enumerate(zip(s3b_vals, s4a_vals)):
        delta = s4a - s3b
        color = "green" if delta < 0 else "red"
        ax.annotate(f"Δ={delta:+.4f}", xy=(i, max(s3b, s4a) + 0.06),
                    ha="center", fontsize=9, color=color, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def main():
    set_seed(42)
    os.makedirs(S4A_FIG_DIR, exist_ok=True)

    # Load summary for signer mapping
    with open(os.path.join("S3b_signer_probe", "splits", "probe_split_summary.json")) as f:
        summary = json.load(f)
    signer_to_idx = {int(k): v for k, v in summary["signer_to_idx"].items()}
    idx_to_signer = {v: k for k, v in signer_to_idx.items()}
    signer_names = [str(idx_to_signer[i]) for i in range(len(idx_to_signer))]

    results = {}

    for emb_name in EMBEDDING_NAMES:
        # Load test data
        test_path = os.path.join(S4A_EMB_DIR, f"{emb_name}_probe_test.npz")
        test_data = np.load(test_path, allow_pickle=True)
        X_test = test_data["embedding"].astype(np.float32)
        y_test = test_data["signer_label"].astype(np.int64)

        # Load best checkpoint
        ckpt_path = os.path.join(S4A_CKPT_DIR, f"{emb_name}_linear_probe_best.pth")
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        input_dim = ckpt["input_dim"]
        num_signers = ckpt["num_signers"]

        model = LinearProbe(input_dim, num_signers).to(DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        with torch.no_grad():
            X_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
            logits = model(X_t)
            preds = logits.argmax(dim=1).cpu().numpy()

        cm = confusion_matrix(y_test, preds)

        # Plot confusion matrix
        plot_confusion_matrix(
            cm, signer_names,
            os.path.join(S4A_FIG_DIR, f"{emb_name}_linear_probe_confusion_matrix.png"),
            title=f"{emb_name} Linear Probe Test Confusion Matrix"
        )

        # Load metrics for summary
        metrics_path = os.path.join(S4A_RESULTS_DIR, f"{emb_name}_linear_probe_metrics.json")
        with open(metrics_path) as f:
            metrics = json.load(f)
        results[emb_name] = {
            "linear_test_acc": metrics["test_acc"],
            "delta_vs_s3b": metrics["delta_vs_s3b"],
        }

    # Plot comparison chart
    plot_comparison_chart(
        results,
        os.path.join(S4A_FIG_DIR, "S4a_vs_S3b_probe_accuracy_comparison.png")
    )

    print("All figures generated.")


if __name__ == "__main__":
    main()
