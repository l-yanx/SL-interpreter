"""
S3 visualization: loss/accuracy curves, confusion matrices, PCA/UMAP embeddings.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import json
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.dataset import GlossDataset
from src.models import create_model
from src.utils import set_seed, extract_embeddings


def plot_loss_accuracy(log_path, save_path):
    epochs = []
    train_loss, train_acc, val_loss, val_acc = [], [], [], []
    with open(log_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            train_acc.append(float(row["train_acc"]))
            val_loss.append(float(row["val_loss"]))
            val_acc.append(float(row["val_acc"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, train_loss, label="Train Loss")
    ax1.plot(epochs, val_loss, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()

    ax2.plot(epochs, train_acc, label="Train Accuracy")
    ax2.plot(epochs, val_acc, label="Val Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curve")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, label_names, save_path, title="Confusion Matrix", normalize=True):
    if normalize:
        cm_norm = cm.astype(np.float32)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_norm, row_sums, where=row_sums != 0)
    else:
        cm_norm = cm

    fig, ax = plt.subplots(figsize=(max(12, len(label_names) * 0.25), max(10, len(label_names) * 0.22)))
    im = ax.imshow(cm_norm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(label_names)))
    ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names, fontsize=5, rotation=90)
    ax.set_yticklabels(label_names, fontsize=5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_embedding(embeddings, labels, save_path, title="Embedding", method="pca",
                   color_by="gloss", max_categories=None):
    # Subsample points for speed but keep all categories
    if len(embeddings) > 5000:
        idx = np.random.choice(len(embeddings), 5000, replace=False)
        embeddings = embeddings[idx]
        labels = np.array(labels)[idx]

    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42)
            emb_2d = reducer.fit_transform(embeddings)
        except ImportError:
            reducer = PCA(n_components=2, random_state=42)
            emb_2d = reducer.fit_transform(embeddings)
            method = "pca"
    else:
        reducer = PCA(n_components=2, random_state=42)
        emb_2d = reducer.fit_transform(embeddings)

    unique_labels = sorted(set(labels))
    n_categories = len(unique_labels)

    fig, ax = plt.subplots(figsize=(14, 10))
    cmap = plt.cm.get_cmap("gist_ncar", n_categories)
    for i, label in enumerate(unique_labels):
        mask = [l == label for l in labels]
        ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], s=4, alpha=0.6, color=cmap(i))
    if n_categories <= 30:
        # Re-plot with labels for legend (only when manageable)
        for i, label in enumerate(unique_labels):
            mask = [l == label for l in labels]
            ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], s=4, alpha=0.6, color=cmap(i), label=str(label))
        ax.legend(markerscale=3, fontsize=5, loc="upper right", bbox_to_anchor=(1.20, 1))
    ax.set_title(f"{title} ({method.upper()}, {n_categories} categories)")
    ax.set_xlabel(f"{method.upper()} 1")
    ax.set_ylabel(f"{method.upper()} 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    import yaml

    with open("S3_train/configs/S3_baseline.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    train_cfg = cfg["training"]
    out_cfg = cfg["output"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["S3_small", "S3_base", "S3_large"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=out_cfg["root_dir"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=train_cfg["batch_size"])
    parser.add_argument("--num_workers", type=int, default=train_cfg["num_workers"])
    parser.add_argument("--seed", type=int, default=train_cfg["seed"])
    args = parser.parse_args()

    set_seed(args.seed)
    split_dir = os.path.join(args.output_dir, "splits")
    npz_base = "data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences"

    label_to_idx, num_classes = GlossDataset.build_label_mapping(os.path.join(split_dir, "train.csv"))
    idx_to_label = {v: k for k, v in label_to_idx.items()}

    test_dataset = GlossDataset(os.path.join(split_dir, "test.csv"), label_to_idx, npz_base)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=(args.device == "cuda"))

    model = create_model(args.model, num_classes=num_classes)
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(args.device)

    figures_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Loss/accuracy curves
    log_path = os.path.join(args.output_dir, "logs", f"{args.model}_train_log.csv")
    plot_loss_accuracy(log_path, os.path.join(figures_dir, f"{args.model}_loss_accuracy.png"))

    # Confusion matrix
    cm_path = os.path.join(args.output_dir, "results", f"{args.model}_confusion_matrices.npz")
    cm_data = np.load(cm_path)
    label_names = [idx_to_label[i] for i in range(num_classes)]
    plot_confusion_matrix(cm_data["test_cm"], label_names,
                          os.path.join(figures_dir, f"{args.model}_confusion_matrix.png"),
                          title=f"{args.model} Test Confusion Matrix")

    # Embedding: final_embedding colored by gloss (all categories, no drop)
    emb, glosses, signers = extract_embeddings(model, test_loader, args.device, layer="final_embedding")
    plot_embedding(emb, glosses,
                   os.path.join(figures_dir, f"{args.model}_embedding_gloss.png"),
                   title=f"{args.model} Final Embedding by Gloss", color_by="gloss",
                   max_categories=None)

    # Embedding: final_embedding colored by signer (all signers, legend included)
    plot_embedding(emb, [str(s) for s in signers],
                   os.path.join(figures_dir, f"{args.model}_embedding_signer.png"),
                   title=f"{args.model} Final Embedding by Signer", color_by="signer",
                   max_categories=None)

    print(f"Visualizations saved for {args.model}")


if __name__ == "__main__":
    main()
