"""
S3 Small / Base / Large backbone models for gloss classification.
CNN + Transformer Encoder + Masked Temporal Mean Pooling + Linear Classifier.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBlock(nn.Module):
    """1D-CNN block: Conv1d -> BatchNorm1d -> GELU -> Dropout."""

    def __init__(self, in_channels, out_channels, kernel_size=5, dropout=0.2):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, C, T]
        x = self.conv(x)
        x = self.bn(x)
        x = F.gelu(x)
        x = self.dropout(x)
        return x


class GlossClassifier(nn.Module):
    """Gloss classification backbone with CNN + Transformer + Masked Pooling."""

    def __init__(self, input_dim=372, cnn_channels=None, kernel_size=5,
                 transformer_hidden_dim=256, transformer_heads=4,
                 transformer_layers=2, transformer_ffn_dim=512,
                 dropout=0.2, num_classes=80):
        super().__init__()
        cnn_channels = cnn_channels or [128, 256, 256]
        self.cnn_channels = cnn_channels

        # CNN blocks
        cnn_layers = []
        c_in = input_dim
        for c_out in cnn_channels:
            cnn_layers.append(CNNBlock(c_in, c_out, kernel_size, dropout))
            c_in = c_out
        self.cnn = nn.Sequential(*cnn_layers)

        # Transformer encoder
        self.transformer_proj = nn.Linear(cnn_channels[-1], transformer_hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_hidden_dim,
            nhead=transformer_heads,
            dim_feedforward=transformer_ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)

        # Classifier
        self.classifier = nn.Linear(transformer_hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)
        self._transformer_hidden_dim = transformer_hidden_dim

    def forward(self, x, frame_mask=None, return_features=False):
        """
        Args:
            x: [B, T, D] input features
            frame_mask: [B, T] mask where 1=valid frame, 0=invalid
            return_features: if True, return intermediate features
        Returns:
            logits: [B, num_classes]
            Optionally: dict of intermediate features
        """
        B, T, D = x.shape

        # CNN: [B, D, T] -> [B, C_out, T]
        x_cnn_in = x.transpose(1, 2)  # [B, D, T]
        x_cnn_out = self.cnn(x_cnn_in)  # [B, C_out, T]
        cnn_output = x_cnn_out.transpose(1, 2)  # [B, T, C_out]

        # Transformer
        x_t = self.transformer_proj(cnn_output)  # [B, T, H]
        x_t = self.dropout(x_t)
        transformer_output = self.transformer(x_t)  # [B, T, H]

        # Masked temporal mean pooling
        if frame_mask is not None:
            mask = frame_mask.unsqueeze(-1).float()  # [B, T, 1]
            masked_sum = (transformer_output * mask).sum(dim=1)  # [B, H]
            valid_counts = mask.sum(dim=1).clamp(min=1)  # [B, 1]
            pooled = masked_sum / valid_counts  # [B, H]
        else:
            pooled = transformer_output.mean(dim=1)

        # Classification
        final_embedding = self.dropout(pooled)
        logits = self.classifier(final_embedding)

        if return_features:
            return logits, {
                "cnn_output": cnn_output,
                "transformer_output": transformer_output,
                "final_embedding": final_embedding,
            }
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(model_name: str, num_classes: int, **kwargs):
    """Factory to create Small / Base / Large models."""
    configs = {
        "S3_small": {
            "cnn_channels": [128, 128],
            "transformer_hidden_dim": 128,
            "transformer_heads": 4,
            "transformer_layers": 1,
            "transformer_ffn_dim": 256,
        },
        "S3_base": {
            "cnn_channels": [128, 256, 256],
            "transformer_hidden_dim": 256,
            "transformer_heads": 4,
            "transformer_layers": 2,
            "transformer_ffn_dim": 512,
        },
        "S3_large": {
            "cnn_channels": [256, 256, 512],
            "transformer_hidden_dim": 512,
            "transformer_heads": 8,
            "transformer_layers": 3,
            "transformer_ffn_dim": 1024,
        },
    }
    if model_name not in configs:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(configs.keys())}")
    cfg = configs[model_name]
    cfg.update(kwargs)
    cfg["input_dim"] = 372
    cfg["kernel_size"] = 5
    cfg["dropout"] = 0.2
    cfg["num_classes"] = num_classes
    return GlossClassifier(**cfg)
