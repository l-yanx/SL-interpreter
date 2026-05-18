"""
S8a utilities: preflight check, dataset for head training.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class EmbeddingDataset(Dataset):
    """Dataset that yields (embedding, gloss_label, sample_id) from npz file."""
    def __init__(self, npz_path):
        data = np.load(npz_path, allow_pickle=True)
        self.embeddings = torch.from_numpy(data["embedding"].astype(np.float32))
        self.labels = torch.tensor(data["gloss_label"].astype(np.int64))
        self.sample_ids = [str(s) for s in data["sample_id"]]
        self.participant_ids = [int(s) for s in data["participant_id"]]
        self.gloss_names = [str(g) for g in data["gloss_name"]]
        self.npz_paths = [str(p) for p in data["npz_path"]]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "embedding": self.embeddings[idx],
            "label": self.labels[idx],
            "sample_id": self.sample_ids[idx],
            "participant_id": self.participant_ids[idx],
            "gloss_name": self.gloss_names[idx],
            "npz_path": self.npz_paths[idx],
        }


class EarlyStopping:
    def __init__(self, patience=15, mode="max", min_delta=0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score = None
        self.best_epoch = -1
        self.counter = 0
        self.should_stop = False

    def __call__(self, epoch, score):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        improved = (score > self.best_score + self.min_delta) if self.mode == "max" else (score < self.best_score - self.min_delta)
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_s8a_preflight(checkpoint_path, config_path, train_csv, val_csv, test_csv, s7_emb_dir):
    errors = []

    # S5 checkpoint
    if not os.path.exists(checkpoint_path):
        errors.append(f"S5 checkpoint missing: {checkpoint_path}")
    else:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        label_to_idx = ckpt.get("label_to_idx", {})
        ckpt_config = ckpt.get("config", {})
        ckpt_num_gloss = ckpt_config.get("num_gloss", len(label_to_idx))
        if len(label_to_idx) != 80:
            errors.append(f"S5 label_to_idx count = {len(label_to_idx)}, expected 80")
        if ckpt_num_gloss != 80:
            errors.append(f"S5 config.num_gloss = {ckpt_num_gloss}, expected 80")
        state_dict = ckpt.get("model_state_dict", {})
        cw = state_dict.get("classifier.weight")
        if cw is not None and list(cw.shape) != [80, 256]:
            errors.append(f"S5 classifier.weight shape = {list(cw.shape)}, expected [80, 256]")

    # S5 config
    if not os.path.exists(config_path):
        errors.append(f"S5 config missing: {config_path}")

    # S3 splits
    for label, path in [("train", train_csv), ("val", val_csv), ("test", test_csv)]:
        if not os.path.exists(path):
            errors.append(f"{label} CSV missing: {path}")

    # S7 embeddings
    for split in ["train", "val", "test"]:
        emb_path = os.path.join(s7_emb_dir, f"{split}_final_embedding.npz")
        if not os.path.exists(emb_path):
            errors.append(f"Embedding missing: {emb_path}")
            continue
        data = np.load(emb_path, allow_pickle=True)
        emb = data["embedding"]
        if emb.shape[1] != 256:
            errors.append(f"{split} embedding dim = {emb.shape[1]}, expected 256")
        gloss_labels = data["gloss_label"]
        if gloss_labels.min() < 0 or gloss_labels.max() > 79:
            errors.append(f"{split} gloss_label range = [{gloss_labels.min()}, {gloss_labels.max()}], expected [0, 79]")
        orig = data["original_split"]
        if not all(o == split for o in orig):
            errors.append(f"{split} original_split not all '{split}'")

    # S6 predictions for alignment check
    s6_pred_dir = "S6_topk_analysis/predictions"
    for split in ["train", "val", "test"]:
        pred_path = os.path.join(s6_pred_dir, f"{split}_predictions_topk.csv")
        emb_path = os.path.join(s7_emb_dir, f"{split}_final_embedding.npz")
        if os.path.exists(pred_path) and os.path.exists(emb_path):
            pred_df = pd.read_csv(pred_path)
            emb_data = np.load(emb_path, allow_pickle=True)
            pred_ids = pred_df["sample_id"].astype(str).tolist()
            emb_ids = [str(s) for s in emb_data["sample_id"]]
            if pred_ids != emb_ids:
                errors.append(f"{split}: S6 predictions order != S7 embedding order")

    # Signer disjointness
    if all(os.path.exists(p) for p in [train_csv, val_csv, test_csv]):
        df_train = pd.read_csv(train_csv)
        df_val = pd.read_csv(val_csv)
        df_test = pd.read_csv(test_csv)
        train_s = set(df_train["participant_id"].unique())
        val_s = set(df_val["participant_id"].unique())
        test_s = set(df_test["participant_id"].unique())
        if train_s & val_s:
            errors.append(f"train ∩ val signers: {train_s & val_s}")
        if train_s & test_s:
            errors.append(f"train ∩ test signers: {train_s & test_s}")
        if val_s & test_s:
            errors.append(f"val ∩ test signers: {val_s & test_s}")
        train_g = set(df_train["sign"].unique())
        val_g = set(df_val["sign"].unique())
        test_g = set(df_test["sign"].unique())
        if val_g - train_g:
            errors.append(f"val unseen glosses: {val_g - train_g}")
        if test_g - train_g:
            errors.append(f"test unseen glosses: {test_g - train_g}")
        print(f"[S8a Preflight] Signers: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}, disjoint OK")
        print(f"[S8a Preflight] Glosses: train={len(train_g)}, val={len(val_g)}, test={len(test_g)}, subset OK")

    if errors:
        print(f"[S8a Preflight] FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
    else:
        print("[S8a Preflight] All checks passed.")
    return errors
