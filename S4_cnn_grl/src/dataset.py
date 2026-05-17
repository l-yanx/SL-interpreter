"""
S4 dataset for gloss classification with signer adversarial branch.
Extends S3 GlossDataset with signer label mapping.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class S4Dataset(Dataset):
    """Dataset for S4: gloss classification + signer adversarial training."""

    def __init__(self, csv_path: str, label_to_idx: dict | None = None,
                 signer_to_idx: dict | None = None,
                 npz_base_dir: str = "data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences"):
        self.df = pd.read_csv(csv_path)
        self.npz_base_dir = npz_base_dir
        self._label_to_idx = label_to_idx
        self._signer_to_idx = signer_to_idx
        self._idx_to_label = None
        if label_to_idx is not None:
            self._idx_to_label = {v: k for k, v in label_to_idx.items()}

    @staticmethod
    def build_label_mapping(train_csv_path: str):
        """Build gloss label -> index mapping from train split only."""
        df = pd.read_csv(train_csv_path)
        glosses = sorted(df["sign"].unique().tolist())
        label_to_idx = {g: i for i, g in enumerate(glosses)}
        return label_to_idx, len(glosses)

    @staticmethod
    def build_signer_mapping(train_csv_path: str):
        """Build signer -> index mapping from train split only."""
        df = pd.read_csv(train_csv_path)
        signers = sorted(df["participant_id"].unique().tolist())
        signer_to_idx = {int(s): i for i, s in enumerate(signers)}
        return signer_to_idx, len(signers)

    @property
    def label_to_idx(self):
        return self._label_to_idx

    @property
    def idx_to_label(self):
        return self._idx_to_label

    @property
    def signer_to_idx(self):
        return self._signer_to_idx

    @property
    def num_classes(self):
        return len(self._label_to_idx) if self._label_to_idx else 0

    @property
    def num_signers(self):
        return len(self._signer_to_idx) if self._signer_to_idx else 0

    def set_label_mapping(self, label_to_idx: dict):
        self._label_to_idx = label_to_idx
        self._idx_to_label = {v: k for k, v in label_to_idx.items()}

    def set_signer_mapping(self, signer_to_idx: dict):
        self._signer_to_idx = signer_to_idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        npz_path = row["processed_path"]
        gloss = row["sign"]
        signer_id = int(row["participant_id"])
        sample_id = str(row["sequence_id"])

        data = np.load(npz_path)
        sequence = data["sequence"]  # [64, 124, 3], float32
        valid_mask = data["valid_mask"]  # [64, 124], uint8

        x = torch.from_numpy(sequence.reshape(64, -1).astype(np.float32))  # [64, 372]
        valid_mask = torch.from_numpy(valid_mask.astype(np.float32))  # [64, 124]
        frame_mask = (valid_mask.sum(dim=1) > 0).float()  # [64]

        gloss_label = self._label_to_idx.get(gloss, -1) if self._label_to_idx else -1
        signer_label = self._signer_to_idx.get(signer_id, -1) if self._signer_to_idx else -1

        return {
            "x": x,
            "frame_mask": frame_mask,
            "label": gloss_label,
            "signer_label": signer_label,
            "gloss": gloss,
            "signer_id": signer_id,
            "sample_id": sample_id,
        }
