"""
S4 model: S3_base backbone + GRL signer adversarial branch at CNN output.

Structure:
  Input [B, 64, 372]
    → 1D-CNN blocks → cnn_output [B, 64, 256]
    ├── GRL signer branch: masked mean pool → GRL → Linear(256, num_signers) → signer_logits
    └── Gloss branch: Transformer → masked mean pool → Linear(256, num_gloss) → gloss_logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .grl import grad_reverse
from .utils import masked_mean_pool


class CNNBlock(nn.Module):
    """1D-CNN block: Conv1d -> BatchNorm1d -> GELU -> Dropout."""

    def __init__(self, in_channels, out_channels, kernel_size=5, dropout=0.2):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = F.gelu(x)
        x = self.dropout(x)
        return x


class S4Model(nn.Module):
    """S4 model with GRL signer adversarial branch at CNN output."""

    def __init__(self, input_dim=372, cnn_channels=None, kernel_size=5,
                 transformer_hidden_dim=256, transformer_heads=4,
                 transformer_layers=2, transformer_ffn_dim=512,
                 dropout=0.2, num_gloss=80, num_signers=17):
        super().__init__()
        cnn_channels = cnn_channels or [128, 256, 256]
        self.cnn_channels = cnn_channels
        self.transformer_hidden_dim = transformer_hidden_dim

        # CNN blocks
        cnn_layers = []
        c_in = input_dim
        for c_out in cnn_channels:
            cnn_layers.append(CNNBlock(c_in, c_out, kernel_size, dropout))
            c_in = c_out
        self.cnn = nn.Sequential(*cnn_layers)

        # Signer classifier: Linear(256, num_signers)
        self.signer_classifier = nn.Linear(cnn_channels[-1], num_signers)

        # Transformer encoder (gloss branch)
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

        # Gloss classifier
        self.classifier = nn.Linear(transformer_hidden_dim, num_gloss)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, frame_mask=None, lambda_grl=1.0):
        """
        Args:
            x: [B, T, D] input features
            frame_mask: [B, T] mask where 1=valid frame, 0=invalid
            lambda_grl: gradient reversal strength for GRL
        Returns:
            dict with keys:
                gloss_logits, signer_logits, cnn_output,
                transformer_output, final_embedding
        """
        B, T, D = x.shape

        # CNN: [B, D, T] -> [B, C_out, T]
        x_cnn_in = x.transpose(1, 2)
        x_cnn_out = self.cnn(x_cnn_in)
        cnn_output = x_cnn_out.transpose(1, 2)  # [B, T, C_out]

        # Signer adversarial branch
        cnn_pooled = masked_mean_pool(cnn_output, frame_mask)  # [B, C_out]
        rev_feat = grad_reverse(cnn_pooled, lambda_grl)
        signer_logits = self.signer_classifier(rev_feat)

        # Gloss branch: Transformer
        x_t = self.transformer_proj(cnn_output)
        x_t = self.dropout(x_t)
        transformer_output = self.transformer(x_t)  # [B, T, H]

        # Masked temporal mean pooling for gloss branch
        if frame_mask is not None:
            mask = frame_mask.unsqueeze(-1).float()
            masked_sum = (transformer_output * mask).sum(dim=1)
            valid_counts = mask.sum(dim=1).clamp(min=1)
            pooled = masked_sum / valid_counts
        else:
            pooled = transformer_output.mean(dim=1)

        final_embedding = self.dropout(pooled)
        gloss_logits = self.classifier(final_embedding)

        return {
            "gloss_logits": gloss_logits,
            "signer_logits": signer_logits,
            "cnn_output": cnn_output,
            "transformer_output": transformer_output,
            "final_embedding": final_embedding,
        }

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
