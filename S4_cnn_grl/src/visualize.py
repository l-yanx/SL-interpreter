"""
S4 visualization: loss/accuracy curves, confusion matrix, PCA embeddings.

Generates:
1. train/val gloss loss and accuracy curves
2. train signer loss and accuracy curves
3. test gloss confusion matrix
4. final_embedding PCA by gloss
5. final_embedding PCA by signer
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import json
import csv
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.dataset import S4Dataset
from src.models import S4Model
from src.utils import set_seed, extract_embeddings


def plot_loss_accuracy(log_path, save_path):
    """Plot gloss and signer loss/accuracy curves from S4 training log."""
    epochs = []
    train_tot_loss, train_gloss_loss, train_sign_loss = [], [], []
    train_gloss_acc, train_sign_acc = [], []
    val_gloss_loss, val_gloss_acc = [], []
    test_gloss_loss, test_gloss_acc = [], []

    with open(log_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_tot_loss.append(float(row["train_total_loss"]))
            train_gloss_loss.append(float(row["train_gloss_loss"]))
            train_sign_loss.append(float(row["train_signer_loss"]))
            train_gloss_acc.append(float(row["train_gloss_accuracy"]))
            train_sign_acc.append(float(row["train_signer_accuracy"]))
            val_gloss_loss.append(float(row["val_gloss_loss"]))
            val_gloss_acc.append(float(row["val_gloss_accuracy"]))
            test_gloss_loss.append(float(row["test_gloss_loss"]))
            test_gloss_acc.append(float(row["test_gloss_accuracy"]))

    # Figure 1: Gloss loss and accuracy
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, train_gloss_loss, label="Train Gloss Loss")
    ax1.plot(epochs, val_gloss_loss, label="Val Gloss Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Gloss Loss Curve")
    ax1.legend()

    ax2.plot(epochs, train_gloss_acc, label="Train Gloss Accuracy")
    ax2.plot(epochs, val_gloss_acc, label="Val Gloss Accuracy")
    ax2.plot(epochs, test_gloss_acc, label="Test Gloss Accuracy", alpha=0.7, linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Gloss Accuracy Curve")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_signer_curves(log_path, save_path):
    """Plot signer loss and accuracy curves from S4 training log."""
    epochs = []
    train_sign_loss, train_sign_acc = [], []

    with open(log_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_sign_loss.append(float(row["train_signer_loss"]))
            train_sign_acc.append(float(row["train_signer_accuracy"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, train_sign_loss, label="Train Signer Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Signer Loss Curve")
    ax1.legend()

    ax2.plot(epochs, train_sign_acc, label="Train Signer Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Train Signer Accuracy Curve")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_confusion_matrix(cm, label_names, save_path, title="Confusion Matrix", normalize=True):
    if normalize:
        cm_disp = cm.astype(np.float32)
        row_sums = cm_disp.sum(axis=1, keepdims=True)
        cm_disp = np.divide(cm_disp, row_sums, where=row_sums != 0)
    else:
        cm_disp = cm

    fig, ax = plt.subplots(figsize=(max(12, len(label_names) * 0.25),
                                     max(10, len(label_names) * 0.22)))
    im = ax.imshow(cm_disp, cmap="Blues", aspect="auto")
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
    print(f"Saved: {save_path}")


def plot_pca_grid(embeddings_dict, labels_dict, save_path, title, n_categories=None):
    """
    PCA plot with train/val/test in three sub-panels using the same transform.

    embeddings_dict: {"train": emb_array, "val": emb_array, "test": emb_array}
    labels_dict: {"train": labels, "val": labels, "test": labels}
    """
    # Fit PCA on train only
    scaler = StandardScaler()
    pca = PCA(n_components=2, random_state=42)
    train_emb_2d = pca.fit_transform(scaler.fit_transform(embeddings_dict["train"]))

    fig, axes = plt.subplots(1, 3, figsize=(24, 7))

    splits = ["train", "val", "test"]
    for split_idx, split in enumerate(splits):
        ax = axes[split_idx]
        if split == "train":
            emb_2d = train_emb_2d
        else:
            emb_2d = pca.transform(scaler.transform(embeddings_dict[split]))

        labels = labels_dict[split]
        unique_labels = sorted(set(str(l) for l in labels))
        n_cat = len(unique_labels)

        cmap = plt.cm.get_cmap("gist_ncar", max(n_cat, 1))
        for i, label in enumerate(unique_labels):
            mask = [str(l) == label for l in labels]
            ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], s=3, alpha=0.5, color=cmap(i % n_cat))

        ax.set_title(f"{split} ({len(unique_labels)} categories)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def main():
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="S4_cnn_grl/configs/S4_cnn_grl.yaml")
    parser.add_argument("--checkpoint", type=str, required=True,
                        default="S4_cnn_grl/checkpoints/S4_cnn_grl_best.pth")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    train_cfg = cfg["training"]
    out_cfg = cfg["output"]

    output_dir = args.output_dir if args.output_dir is not None else out_cfg["root_dir"]
    batch_size = args.batch_size if args.batch_size is not None else train_cfg["batch_size"]
    num_workers = args.num_workers if args.num_workers is not None else train_cfg["num_workers"]
    seed = args.seed if args.seed is not None else train_cfg["seed"]

    set_seed(seed)

    train_csv = cfg["data"]["train_csv"]
    val_csv = cfg["data"]["val_csv"]
    test_csv = cfg["data"]["test_csv"]
    npz_base = cfg["data"]["npz_base_dir"]

    ckpt = torch.load(args.checkpoint, map_location=args.device)

    label_to_idx = ckpt.get("label_to_idx")
    signer_to_idx = ckpt.get("signer_to_idx")
    if label_to_idx is None:
        label_to_idx, _ = S4Dataset.build_label_mapping(train_csv)
    if signer_to_idx is None:
        signer_to_idx, _ = S4Dataset.build_signer_mapping(train_csv)

    idx_to_label = {v: k for k, v in label_to_idx.items()}
    num_gloss = len(label_to_idx)
    num_signers = len(signer_to_idx)

    train_dataset = S4Dataset(train_csv, label_to_idx, signer_to_idx, npz_base)
    val_dataset = S4Dataset(val_csv, label_to_idx, signer_to_idx, npz_base)
    test_dataset = S4Dataset(test_csv, label_to_idx, signer_to_idx, npz_base)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=(args.device == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(args.device == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=(args.device == "cuda"))

    model_config = ckpt.get("config", {})
    model = S4Model(
        input_dim=model_config.get("input_dim", 372),
        cnn_channels=model_config.get("cnn_channels", [128, 256, 256]),
        kernel_size=model_config.get("kernel_size", 5),
        transformer_hidden_dim=model_config.get("transformer_hidden_dim", 256),
        transformer_heads=model_config.get("transformer_heads", 4),
        transformer_layers=model_config.get("transformer_layers", 2),
        transformer_ffn_dim=model_config.get("transformer_ffn_dim", 512),
        dropout=model_config.get("dropout", 0.2),
        num_gloss=num_gloss,
        num_signers=num_signers,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(args.device)

    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # 1. Gloss loss/accuracy curves
    log_path = os.path.join(output_dir, "logs", "S4_cnn_grl_train_log.csv")
    if os.path.exists(log_path):
        plot_loss_accuracy(log_path, os.path.join(figures_dir, "S4_cnn_grl_loss_accuracy.png"))

        # 2. Signer loss/accuracy curves
        plot_signer_curves(log_path, os.path.join(figures_dir, "S4_cnn_grl_signer_loss_accuracy.png"))
    else:
        print(f"Log not found: {log_path}")

    # 3. Test confusion matrix
    cm_path = os.path.join(output_dir, "results", "S4_cnn_grl_confusion_matrices.npz")
    if os.path.exists(cm_path):
        cm_data = np.load(cm_path)
        label_names = [idx_to_label[i] for i in range(num_gloss)]
        plot_confusion_matrix(cm_data["test_cm"], label_names,
                              os.path.join(figures_dir, "S4_cnn_grl_confusion_matrix.png"),
                              title="S4_CNN_GRL Test Confusion Matrix")
    else:
        print(f"Confusion matrix not found: {cm_path}")

    # 4 & 5. PCA: final_embedding by gloss and by signer
    # Extract embeddings for train/val/test
    train_emb, train_glosses, train_signers = extract_embeddings(model, train_loader, args.device, "final_embedding")
    val_emb, val_glosses, val_signers = extract_embeddings(model, val_loader, args.device, "final_embedding")
    test_emb, test_glosses, test_signers = extract_embeddings(model, test_loader, args.device, "final_embedding")

    embeddings_dict = {"train": train_emb, "val": val_emb, "test": test_emb}

    # PCA by gloss
    gloss_labels_dict = {"train": train_glosses, "val": val_glosses, "test": test_glosses}
    plot_pca_grid(embeddings_dict, gloss_labels_dict,
                  os.path.join(figures_dir, "S4_cnn_grl_final_embedding_pca_gloss.png"),
                  title="S4_CNN_GRL Final Embedding PCA by Gloss")

    # PCA by signer
    signer_labels_dict = {
        "train": [str(s) for s in train_signers],
        "val": [str(s) for s in val_signers],
        "test": [str(s) for s in test_signers],
    }
    plot_pca_grid(embeddings_dict, signer_labels_dict,
                  os.path.join(figures_dir, "S4_cnn_grl_final_embedding_pca_signer.png"),
                  title="S4_CNN_GRL Final Embedding PCA by Signer")

    print("Visualizations complete.")


if __name__ == "__main__":
    main()
