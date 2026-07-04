from __future__ import annotations

"""S5 model predictor: loads checkpoint and runs inference on processed .npz files."""

import sys
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

# Ensure isolated_word_recognition is importable
_repo_root = Path(__file__).resolve().parent.parent
_iwr = str(_repo_root / "isolated_word_recognition")
if _iwr not in sys.path:
    sys.path.insert(0, _iwr)

from src.dataset import S5Dataset  # noqa: E402
from src.models import S5Model     # noqa: E402


@dataclass
class Prediction:
    predicted_class: str
    confidence: float
    top_k: list[dict]
    logits_shape: tuple[int, ...]


class S5Predictor:
    def __init__(
        self,
        checkpoint_path: str | Path = "isolated_word_recognition/checkpoints/S5_channel_attn_grl_best.pth",
        config_path: str | Path = "isolated_word_recognition/configs/s5_channel_attn_grl.yaml",
        device: str = "cpu",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        # Load checkpoint
        ckpt = torch.load(str(self.checkpoint_path), map_location=device, weights_only=False)

        # Load config
        with open(config_path, "r") as f:
            self._cfg = yaml.safe_load(f)

        # Build label / signer mappings
        train_csv = self._cfg["data"]["train_csv"]
        label_to_idx = ckpt.get("label_to_idx")
        signer_to_idx = ckpt.get("signer_to_idx")
        if label_to_idx is None:
            label_to_idx, _ = S5Dataset.build_label_mapping(train_csv)
        if signer_to_idx is None:
            signer_to_idx, _ = S5Dataset.build_signer_mapping(train_csv)

        self.label_to_idx = label_to_idx
        self.idx_to_label = {v: k for k, v in label_to_idx.items()}
        self.num_gloss = len(label_to_idx)
        self.num_signers = len(signer_to_idx)

        # Build model from checkpoint config
        model_cfg = ckpt.get("config", {})
        self.model = S5Model(
            input_dim=model_cfg.get("input_dim", 372),
            cnn_channels=model_cfg.get("cnn_channels", [128, 256, 256]),
            kernel_size=model_cfg.get("kernel_size", 5),
            transformer_hidden_dim=model_cfg.get("transformer_hidden_dim", 256),
            transformer_heads=model_cfg.get("transformer_heads", 4),
            transformer_layers=model_cfg.get("transformer_layers", 2),
            transformer_ffn_dim=model_cfg.get("transformer_ffn_dim", 512),
            dropout=model_cfg.get("dropout", 0.2),
            num_gloss=self.num_gloss,
            num_signers=self.num_signers,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict_npz(self, npz_path: str | Path, top_k: int = 5) -> Prediction:
        """Run inference on a processed .npz file.

        Args:
            npz_path: Path to processed .npz with sequence [64, 124, 3] and valid_mask.
            top_k: Number of top predictions to return.

        Returns:
            Prediction with predicted_class, confidence, and top_k list.
        """
        data = np.load(str(npz_path))
        sequence = data["sequence"].astype(np.float32)
        valid_mask = data["valid_mask"].astype(np.float32)

        if sequence.shape != (64, 124, 3):
            raise ValueError(
                f"Expected sequence shape (64, 124, 3), got {sequence.shape}"
            )

        # Convert to S5 input format: [1, 64, 372] + frame_mask [1, 64]
        x = torch.from_numpy(sequence.reshape(64, 372)).unsqueeze(0).to(self.device)
        frame_mask = torch.from_numpy(
            (valid_mask.sum(axis=1) > 0).astype(np.float32)
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(x, frame_mask=frame_mask, lambda_grl=0.0)
            probs = torch.softmax(outputs["gloss_logits"], dim=-1)[0]
            values, indices = torch.topk(probs, k=min(top_k, probs.numel()))

        predicted_class = self.idx_to_label[int(indices[0])]
        confidence = float(values[0])
        top_k_list = [
            {"class": self.idx_to_label[int(i)], "confidence": float(v)}
            for v, i in zip(values, indices)
        ]

        return Prediction(
            predicted_class=predicted_class,
            confidence=confidence,
            top_k=top_k_list,
            logits_shape=tuple(outputs["gloss_logits"].shape),
        )
