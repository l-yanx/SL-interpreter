"""
S5 visualization: loss/accuracy curves, signer curves, gate stats,
confusion matrix, PCA embeddings.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import argparse
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.dataset import S5Dataset
from src.models import S5Model
from src.utils import set_seed, extract_embeddings


def plot_loss_accuracy(log_path, save_path):
    epochs, t_gloss, v_gloss = [], [], []
    t_gloss_acc, v_gloss_acc, te_gloss_acc = [], [], []
    with open(log_path, "r") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            t_gloss.append(float(row["train_gloss_loss"]))
            v_gloss.append(float(row["val_gloss_loss"]))
            t_gloss_acc.append(float(row["train_gloss_accuracy"]))
            v_gloss_acc.append(float(row["val_gloss_accuracy"]))
            te_gloss_acc.append(float(row["test_gloss_accuracy"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, t_gloss, label="Train Gloss Loss")
    ax1.plot(epochs, v_gloss, label="Val Gloss Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Gloss Loss Curve"); ax1.legend()

    ax2.plot(epochs, t_gloss_acc, label="Train Gloss Acc")
    ax2.plot(epochs, v_gloss_acc, label="Val Gloss Acc")
    ax2.plot(epochs, te_gloss_acc, label="Test Gloss Acc", alpha=0.7, linestyle="--")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Gloss Accuracy Curve"); ax2.legend()

    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Saved: {save_path}")


def plot_signer_curves(log_path, save_path):
    epochs, t_sign_loss, t_sign_acc = [], [], []
    with open(log_path, "r") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            t_sign_loss.append(float(row["train_signer_loss"]))
            t_sign_acc.append(float(row["train_signer_accuracy"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, t_sign_loss, label="Train Signer Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Signer Loss Curve"); ax1.legend()
    ax2.plot(epochs, t_sign_acc, label="Train Signer Acc")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Train Signer Accuracy Curve"); ax2.legend()
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Saved: {save_path}")


def plot_gate_stats(log_path, save_path):
    epochs, gate_mean, gate_std = [], [], []
    with open(log_path, "r") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            gate_mean.append(float(row["train_channel_gate_mean"]))
            gate_std.append(float(row["train_channel_gate_std"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, gate_mean, label="Gate Mean")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Mean"); ax1.set_title("Channel Gate Mean"); ax1.legend()
    ax2.plot(epochs, gate_std, label="Gate Std")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Std"); ax2.set_title("Channel Gate Std"); ax2.legend()
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Saved: {save_path}")


def plot_confusion_matrix(cm, label_names, save_path, title="Confusion Matrix", normalize=True):
    if normalize:
        cm_disp = cm.astype(np.float32)
        row_sums = cm_disp.sum(axis=1, keepdims=True)
        cm_disp = np.divide(cm_disp, row_sums, where=row_sums != 0)
    else:
        cm_disp = cm

    fig, ax = plt.subplots(figsize=(max(12, len(label_names) * 0.25), max(10, len(label_names) * 0.22)))
    im = ax.imshow(cm_disp, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(label_names))); ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names, fontsize=5, rotation=90)
    ax.set_yticklabels(label_names, fontsize=5)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved: {save_path}")


def plot_pca_grid(embeddings_dict, labels_dict, save_path, title):
    scaler = StandardScaler()
    pca = PCA(n_components=2, random_state=42)
    train_emb_2d = pca.fit_transform(scaler.fit_transform(embeddings_dict["train"]))

    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    for split_idx, split in enumerate(["train", "val", "test"]):
        ax = axes[split_idx]
        emb_2d = train_emb_2d if split == "train" else pca.transform(scaler.transform(embeddings_dict[split]))
        labels = labels_dict[split]
        unique_labels = sorted(set(str(l) for l in labels))
        cmap = plt.colormaps.get_cmap("gist_ncar")
        for i, label in enumerate(unique_labels):
            mask = [str(l) == label for l in labels]
            ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], s=3, alpha=0.5, color=cmap(i / max(len(unique_labels), 1)))
        ax.set_title(f"{split} ({len(unique_labels)} categories)")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved: {save_path}")


def main():
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="S5_channel_attn_grl/configs/S5_channel_attn_grl.yaml")
    parser.add_argument("--checkpoint", type=str, default="S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth")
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
        label_to_idx, _ = S5Dataset.build_label_mapping(train_csv)
    if signer_to_idx is None:
        signer_to_idx, _ = S5Dataset.build_signer_mapping(train_csv)

    idx_to_label = {v: k for k, v in label_to_idx.items()}
    num_gloss = len(label_to_idx)
    num_signers = len(signer_to_idx)

    train_dataset = S5Dataset(train_csv, label_to_idx, signer_to_idx, npz_base)
    val_dataset = S5Dataset(val_csv, label_to_idx, signer_to_idx, npz_base)
    test_dataset = S5Dataset(test_csv, label_to_idx, signer_to_idx, npz_base)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=(args.device == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(args.device == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=(args.device == "cuda"))

    model_config = ckpt.get("config", {})
    model = S5Model(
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

    log_path = os.path.join(output_dir, "logs", "S5_channel_attn_grl_train_log.csv")
    if os.path.exists(log_path):
        plot_loss_accuracy(log_path, os.path.join(figures_dir, "S5_channel_attn_grl_loss_accuracy.png"))
        plot_signer_curves(log_path, os.path.join(figures_dir, "S5_channel_attn_grl_signer_loss_accuracy.png"))
        plot_gate_stats(log_path, os.path.join(figures_dir, "S5_channel_gate_stats.png"))
    else:
        print(f"Log not found: {log_path}")

    cm_path = os.path.join(output_dir, "results", "S5_channel_attn_grl_confusion_matrices.npz")
    if os.path.exists(cm_path):
        cm_data = np.load(cm_path)
        label_names = [idx_to_label[i] for i in range(num_gloss)]
        plot_confusion_matrix(cm_data["test_cm"], label_names,
                              os.path.join(figures_dir, "S5_channel_attn_grl_confusion_matrix.png"),
                              title="S5 ChannelAttn GRL Test Confusion Matrix")

    # PCA
    train_emb, train_glosses, train_signers = extract_embeddings(model, train_loader, args.device, "final_embedding")
    val_emb, val_glosses, val_signers = extract_embeddings(model, val_loader, args.device, "final_embedding")
    test_emb, test_glosses, test_signers = extract_embeddings(model, test_loader, args.device, "final_embedding")

    emb_dict = {"train": train_emb, "val": val_emb, "test": test_emb}

    plot_pca_grid(emb_dict, {"train": train_glosses, "val": val_glosses, "test": test_glosses},
                  os.path.join(figures_dir, "S5_channel_attn_grl_final_embedding_pca_gloss.png"),
                  "S5 Final Embedding PCA by Gloss")

    plot_pca_grid(emb_dict,
                  {"train": [str(s) for s in train_signers], "val": [str(s) for s in val_signers], "test": [str(s) for s in test_signers]},
                  os.path.join(figures_dir, "S5_channel_attn_grl_final_embedding_pca_signer.png"),
                  "S5 Final Embedding PCA by Signer")

    print("Visualizations complete.")


if __name__ == "__main__":
    main()
