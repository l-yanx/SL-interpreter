"""
Generate confusion matrix plots and accuracy comparison chart for S3b probes.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from utils import (
    build_path, EMBEDDING_NAMES, create_probe, load_s3a_embeddings,
    S3B_SPLIT_DIR, S3B_CKPT_DIR, S3B_RESULTS_DIR, S3B_FIG_DIR,
)
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(S3B_FIG_DIR, exist_ok=True)

DISPLAY_NAMES = {
    "cnn_output_pooled": "CNN Output",
    "transformer_output_pooled": "Transformer Output",
    "final_embedding": "Final Embedding",
}


def build_probe_data(embedding_data_all_splits, probe_df, signer_to_idx):
    emb_lookup = {}
    for s3_split in ["train", "val", "test"]:
        ed = embedding_data_all_splits[s3_split]
        for i in range(len(ed["embedding"])):
            key = (int(ed["signer_id"][i]), str(ed["sample_id"][i]))
            emb_lookup[key] = ed["embedding"][i]

    X_list, y_list = [], []
    for _, row in probe_df.iterrows():
        key = (int(row["participant_id"]), str(row["sequence_id"]))
        if key in emb_lookup:
            X_list.append(emb_lookup[key])
            y_list.append(signer_to_idx[int(row["participant_id"])])
    return np.stack(X_list, axis=0).astype(np.float32), np.array(y_list, dtype=np.int64)


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm_norm, ax=ax, cmap="Blues", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels,
                cbar_kws={"label": "Accuracy"})
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {os.path.basename(save_path)}")


def plot_accuracy_comparison(comparison_df, save_path):
    fig, ax = plt.subplots(figsize=(12, 5))

    x = np.arange(len(EMBEDDING_NAMES))
    width = 0.35

    linear_data = comparison_df[comparison_df["probe_type"] == "linear"]
    mlp_data = comparison_df[comparison_df["probe_type"] == "mlp"]

    linear_accs = []
    mlp_accs = []
    for name in EMBEDDING_NAMES:
        lr = linear_data[linear_data["embedding_type"] == name]
        mr = comparison_df[(comparison_df["embedding_type"] == name) & (comparison_df["probe_type"] == "mlp")]
        linear_accs.append(lr["test_acc"].values[0] if len(lr) > 0 else 0)
        mlp_accs.append(mr["test_acc"].values[0] if len(mr) > 0 else 0)

    ax.bar(x - width/2, linear_accs, width, label="Linear Probe", color="steelblue")
    ax.bar(x + width/2, mlp_accs, width, label="MLP Probe", color="coral")

    random_bl = comparison_df["random_baseline"].values[0]
    majority_bl = comparison_df["majority_baseline"].values[0]
    ax.axhline(y=random_bl, color="gray", linestyle="--", linewidth=1, label=f"Random ({random_bl:.3f})")
    ax.axhline(y=majority_bl, color="darkgray", linestyle=":", linewidth=1, label=f"Majority ({majority_bl:.3f})")

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES[n] for n in EMBEDDING_NAMES])
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Signer Probe Accuracy Comparison")
    ax.legend(loc="lower right")
    ax.set_ylim(0, max(max(linear_accs), max(mlp_accs), random_bl, majority_bl) * 1.2)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved signer_probe_accuracy_comparison.png")


def main():
    # Load probe split and signer mapping
    with open(os.path.join(S3B_SPLIT_DIR, "probe_split_summary.json")) as f:
        summary = json.load(f)
    signer_to_idx = {int(k): v for k, v in summary["signer_to_idx"].items()}
    idx_to_signer = {v: k for k, v in signer_to_idx.items()}
    signer_labels = [str(idx_to_signer[i]) for i in range(len(signer_to_idx))]

    probe_test = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_test.csv"))

    # Load S3a embeddings
    s3a_data = load_s3a_embeddings()

    # Generate confusion matrices
    for emb_name in EMBEDDING_NAMES:
        X_test, y_test = build_probe_data(s3a_data[emb_name], probe_test, signer_to_idx)
        input_dim = X_test.shape[1]
        num_signers = len(signer_to_idx)

        for probe_type in ["linear", "mlp"]:
            ckpt_path = os.path.join(S3B_CKPT_DIR, f"{emb_name}_{probe_type}_probe_best.pth")
            if not os.path.exists(ckpt_path):
                print(f"  Skip {emb_name}/{probe_type}: checkpoint not found")
                continue

            model = create_probe(probe_type, input_dim, num_signers).to(DEVICE)
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            with torch.no_grad():
                X_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
                logits = model(X_t)
                preds = logits.argmax(dim=1).cpu().numpy()

            title = f"{DISPLAY_NAMES[emb_name]} — {probe_type.capitalize()} Probe"
            save_path = os.path.join(S3B_FIG_DIR, f"{emb_name}_{probe_type}_probe_confusion_matrix.png")
            plot_confusion_matrix(y_test, preds, signer_labels, title, save_path)

    # Accuracy comparison chart
    comparison_path = os.path.join(S3B_RESULTS_DIR, "signer_probe_comparison.csv")
    if os.path.exists(comparison_path):
        comparison_df = pd.read_csv(comparison_path)
        save_path = os.path.join(S3B_FIG_DIR, "signer_probe_accuracy_comparison.png")
        plot_accuracy_comparison(comparison_df, save_path)
    else:
        print("Warning: comparison CSV not found, skipping accuracy comparison plot")

    print("\nAll plots generated.")


if __name__ == "__main__":
    main()
