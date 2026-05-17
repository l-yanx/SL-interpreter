"""
S5 post-hoc signer linear probe: extract embeddings from frozen S5 model,
train linear probes on cnn_output_pooled and final_embedding,
compare with S3b and S4a baselines.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import csv
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

from src.models import S5Model
from src.utils import set_seed, masked_mean_pool

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Paths
S5_CKPT_PATH = "S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth"
S3B_SPLIT_DIR = "S3b_signer_probe/splits"
S3_SPLIT_DIR = "S3_train/splits"
S5_ROOT = "S5_channel_attn_grl"
S5_EMB_DIR = os.path.join(S5_ROOT, "posthoc_embeddings")
S5_PROBE_CKPT_DIR = os.path.join(S5_ROOT, "posthoc_checkpoints")
S5_PROBE_LOG_DIR = os.path.join(S5_ROOT, "posthoc_logs")
S5_FIG_DIR = os.path.join(S5_ROOT, "figures")
NPZ_BASE = "data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences"

EMBEDDING_NAMES = ["cnn_output_pooled", "final_embedding"]

# Baselines
S3B_BASELINE = {"cnn_output_pooled": 0.8212, "final_embedding": 0.5052}
S4A_BASELINE = {"cnn_output_pooled": 0.7443, "final_embedding": 0.3661}

# Probe training config (same as S3b/S4a)
LR = 1e-3
WD = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 15
GRAD_CLIP = 1.0


class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_signers):
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_signers)

    def forward(self, x):
        return self.classifier(x)


class ExtractionDataset(Dataset):
    def __init__(self, csv_path, label_to_idx, probe_signer_to_idx):
        self.df = pd.read_csv(csv_path)
        self.label_to_idx = label_to_idx
        self.probe_signer_to_idx = probe_signer_to_idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        data = np.load(row["processed_path"])
        sequence = data["sequence"]
        valid_mask = data["valid_mask"]

        x = torch.from_numpy(sequence.reshape(64, -1).astype(np.float32))
        valid_mask_t = torch.from_numpy(valid_mask.astype(np.float32))
        frame_mask = (valid_mask_t.sum(dim=1) > 0).float()

        signer_id = int(row["participant_id"])
        sample_id = str(row["sequence_id"])
        gloss = row["sign"]

        gloss_label = self.label_to_idx.get(gloss, -1)
        signer_label = self.probe_signer_to_idx.get(signer_id, -1)

        return {
            "x": x, "frame_mask": frame_mask,
            "gloss_label": gloss_label, "gloss_name": gloss,
            "signer_id": signer_id, "signer_label": signer_label,
            "sample_id": sample_id, "npz_path": row["processed_path"],
        }


def extract_s5_embeddings():
    """Extract embeddings from frozen S5 model, organized by S3b probe split."""
    ckpt = torch.load(S5_CKPT_PATH, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    label_to_idx = ckpt["label_to_idx"]
    num_gloss = len(label_to_idx)
    num_signers_model = config.get("num_signers", 17)

    if num_signers_model != 17:
        raise RuntimeError(f"S5 model signer head is {num_signers_model}, expected 17")

    model = S5Model(
        input_dim=config.get("input_dim", 372),
        cnn_channels=config.get("cnn_channels", [128, 256, 256]),
        kernel_size=config.get("kernel_size", 5),
        transformer_hidden_dim=config.get("transformer_hidden_dim", 256),
        transformer_heads=config.get("transformer_heads", 4),
        transformer_layers=config.get("transformer_layers", 2),
        transformer_ffn_dim=config.get("transformer_ffn_dim", 512),
        dropout=config.get("dropout", 0.2),
        num_gloss=num_gloss, num_signers=num_signers_model,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"S5 model frozen. epoch={ckpt.get('epoch')}")

    # Load probe split
    with open(os.path.join(S3B_SPLIT_DIR, "probe_split_summary.json")) as f:
        summary = json.load(f)
    probe_signer_to_idx = {int(k): v for k, v in summary["signer_to_idx"].items()}
    num_probe_signers = len(probe_signer_to_idx)
    if num_probe_signers != 21:
        raise RuntimeError(f"Probe signer count is {num_probe_signers}, expected 21")

    probe_train = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_train.csv"))
    probe_val = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_val.csv"))
    probe_test = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_test.csv"))

    probe_lookup = {}
    for df, sn in [(probe_train, "train"), (probe_val, "val"), (probe_test, "test")]:
        for _, row in df.iterrows():
            probe_lookup[(int(row["participant_id"]), str(row["sequence_id"]))] = sn

    os.makedirs(S5_EMB_DIR, exist_ok=True)
    accum = {e: {"train": {}, "val": {}, "test": {}} for e in EMBEDDING_NAMES}

    for s3_split in ["train", "val", "test"]:
        csv_path = os.path.join(S3_SPLIT_DIR, f"{s3_split}.csv")
        ds = ExtractionDataset(csv_path, label_to_idx, probe_signer_to_idx)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
        print(f"Processing S3 {s3_split}...")

        for batch in loader:
            x = batch["x"].to(DEVICE)
            fm = batch["frame_mask"].to(DEVICE)
            with torch.no_grad():
                outputs = model(x, frame_mask=fm)

            cnn_pooled = masked_mean_pool(outputs["cnn_output"], fm).cpu().numpy()
            final_emb = outputs["final_embedding"].cpu().numpy()

            for i in range(len(cnn_pooled)):
                key = (batch["signer_id"][i].item(), batch["sample_id"][i])
                ps = probe_lookup.get(key)
                if ps is None:
                    continue
                for emb_src, arr in [("cnn_output_pooled", cnn_pooled[i]), ("final_embedding", final_emb[i])]:
                    acc = accum[emb_src][ps]
                    acc.setdefault("embedding", []).append(arr)
                    acc.setdefault("signer_id", []).append(batch["signer_id"][i].item())
                    acc.setdefault("signer_label", []).append(batch["signer_label"][i].item())
                    acc.setdefault("gloss_name", []).append(batch["gloss_name"][i])
                    acc.setdefault("gloss_label", []).append(batch["gloss_label"][i].item())
                    acc.setdefault("sample_id", []).append(batch["sample_id"][i])
                    acc.setdefault("probe_split", []).append(ps)
                    acc.setdefault("original_split", []).append(s3_split)
                    acc.setdefault("npz_path", []).append(batch["npz_path"][i])

    for emb_name in EMBEDDING_NAMES:
        for ps in ["train", "val", "test"]:
            acc = accum[emb_name][ps]
            if not acc.get("embedding"):
                continue
            save_dict = {}
            for field in ["embedding", "signer_id", "signer_label", "gloss_name", "gloss_label",
                          "sample_id", "probe_split", "original_split", "npz_path"]:
                arr = acc[field]
                if field == "embedding":
                    save_dict[field] = np.stack(arr).astype(np.float32)
                elif field in ("signer_id", "signer_label", "gloss_label"):
                    save_dict[field] = np.array(arr, dtype=np.int64)
                else:
                    save_dict[field] = np.array(arr)
            path = os.path.join(S5_EMB_DIR, f"{emb_name}_probe_{ps}.npz")
            np.savez(path, **save_dict)
            print(f"Saved: {path} ({save_dict['embedding'].shape[0]} samples)")

    return accum, summary


def train_probes():
    """Train linear probes on extracted S5 embeddings."""
    with open(os.path.join(S3B_SPLIT_DIR, "probe_split_summary.json")) as f:
        summary = json.load(f)
    num_signers = summary["num_signers_total"]

    os.makedirs(S5_PROBE_CKPT_DIR, exist_ok=True)
    os.makedirs(S5_PROBE_LOG_DIR, exist_ok=True)

    all_results = {}

    for emb_name in EMBEDDING_NAMES:
        data = {}
        for split in ["train", "val", "test"]:
            path = os.path.join(S5_EMB_DIR, f"{emb_name}_probe_{split}.npz")
            d = np.load(path, allow_pickle=True)
            data[split] = {"embedding": d["embedding"].astype(np.float32),
                           "signer_label": d["signer_label"].astype(np.int64)}

        X_train, y_train = data["train"]["embedding"], data["train"]["signer_label"]
        X_val, y_val = data["val"]["embedding"], data["val"]["signer_label"]
        X_test, y_test = data["test"]["embedding"], data["test"]["signer_label"]
        input_dim = X_train.shape[1]

        set_seed(42)
        model = LinearProbe(input_dim, num_signers).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.long)

        log_path = os.path.join(S5_PROBE_LOG_DIR, f"{emb_name}_linear_probe_log.csv")
        ckpt_path = os.path.join(S5_PROBE_CKPT_DIR, f"{emb_name}_linear_probe_best.pth")

        best_val_acc = -1.0
        best_epoch = 0
        best_state = None
        patience_counter = 0

        with open(log_path, "w", newline="") as lf:
            w = csv.writer(lf)
            w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
            for epoch in range(1, MAX_EPOCHS + 1):
                model.train()
                perm = torch.randperm(len(X_train_t))
                total_loss, correct = 0.0, 0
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

                model.eval()
                with torch.no_grad():
                    lv = model(X_val_t.to(DEVICE))
                    val_loss = criterion(lv, y_val_t.to(DEVICE)).item()
                    val_acc = (lv.argmax(dim=1) == y_val_t.to(DEVICE)).float().mean().item()
                w.writerow([epoch, train_loss, train_acc, val_loss, val_acc])

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_epoch = epoch
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"  {emb_name}: Early stopping at epoch {epoch}")
                    break

        model.load_state_dict(best_state)
        torch.save({"model_state_dict": best_state, "epoch": best_epoch, "val_acc": best_val_acc,
                     "input_dim": input_dim, "num_signers": num_signers, "probe_type": "linear"}, ckpt_path)

        # Evaluate
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
        y_test_t = torch.tensor(y_test, dtype=torch.long).to(DEVICE)
        model.eval()
        with torch.no_grad():
            logits_t = model(X_test_t)
            test_loss = criterion(logits_t, y_test_t).item()
            test_acc = (logits_t.argmax(dim=1) == y_test_t).float().mean().item()

        print(f"  {emb_name}: best_epoch={best_epoch}, test_acc={test_acc:.4f}")

        s3b = S3B_BASELINE[emb_name]
        s4a = S4A_BASELINE[emb_name]
        all_results[emb_name] = {
            "test_acc": test_acc, "best_epoch": best_epoch,
            "delta_vs_S3b": test_acc - s3b, "delta_vs_S4a": test_acc - s4a,
        }

    return all_results


def plot_probe_comparison(s5_results, save_path):
    """Bar chart: S3b vs S4a vs S5 for both embeddings."""
    with open(os.path.join(S3B_SPLIT_DIR, "probe_split_summary.json")) as f:
        summary = json.load(f)
    random_bl = summary["random_baseline_accuracy"]
    majority_bl = summary["majority_baseline_accuracy"]

    emb_names = ["cnn_output_pooled", "final_embedding"]
    s3b = [S3B_BASELINE[e] for e in emb_names]
    s4a = [S4A_BASELINE[e] for e in emb_names]
    s5 = [s5_results[e]["test_acc"] for e in emb_names]

    x = np.arange(len(emb_names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, s3b, width, label="S3b (S3_base)", color="#4472C4")
    ax.bar(x, s4a, width, label="S4a (S4_CNN_GRL)", color="#ED7D31")
    ax.bar(x + width, s5, width, label="S5 (ChannelAttn_GRL)", color="#A5A5A5")
    ax.axhline(y=random_bl, color="gray", linestyle="--", linewidth=1, label=f"Random ({random_bl:.4f})")
    ax.axhline(y=majority_bl, color="black", linestyle=":", linewidth=1, label=f"Majority ({majority_bl:.4f})")

    ax.set_ylabel("Test Accuracy")
    ax.set_title("Post-hoc Signer Linear Probe: S3b vs S4a vs S5")
    ax.set_xticks(x)
    ax.set_xticklabels(emb_names, fontsize=10)
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def main():
    set_seed(42)
    os.makedirs(S5_EMB_DIR, exist_ok=True)
    os.makedirs(S5_PROBE_CKPT_DIR, exist_ok=True)
    os.makedirs(S5_PROBE_LOG_DIR, exist_ok=True)
    os.makedirs(S5_FIG_DIR, exist_ok=True)

    print("=" * 60)
    print("Step 1: Extract S5 embeddings")
    accum, summary = extract_s5_embeddings()

    print("\n" + "=" * 60)
    print("Step 2: Train linear probes")
    s5_results = train_probes()

    print("\n" + "=" * 60)
    print("Step 3: Plot comparison")
    plot_probe_comparison(
        s5_results,
        os.path.join(S5_FIG_DIR, "S5_posthoc_probe_accuracy_comparison.png")
    )

    # Save metrics
    metrics = {
        "model": "S5_ChannelAttn_GRL",
        "S3b_baseline": S3B_BASELINE,
        "S4a_baseline": S4A_BASELINE,
        "S5_results": s5_results,
        "random_baseline": summary["random_baseline_accuracy"],
        "majority_baseline": summary["majority_baseline_accuracy"],
    }
    metrics_path = os.path.join(S5_ROOT, "results", "S5_posthoc_probe_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")
    print("Post-hoc probe complete.")


if __name__ == "__main__":
    main()
