"""
S9 model: S5 backbone + configurable classifier (ordinary or normalized softmax).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from S9_softmax_ablation.src.grl import grad_reverse
from S9_softmax_ablation.src.utils import masked_mean_pool


class CNNBlock(nn.Module):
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


class ChannelAttention(nn.Module):
    """SE-block style channel attention: Linear(C, C//4)-GELU-Linear(C//4, C)-Sigmoid."""

    def __init__(self, channels=256, reduction=4):
        super().__init__()
        hidden = channels // reduction
        self.net = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class S9Model(nn.Module):
    def __init__(self, input_dim=372, cnn_channels=None, kernel_size=5,
                 transformer_hidden_dim=256, transformer_heads=4,
                 transformer_layers=2, transformer_ffn_dim=512,
                 dropout=0.2, num_gloss=80, num_signers=17,
                 attention_reduction=4, classifier_type="ordinary_softmax",
                 normalized_softmax_scale=30.0):
        super().__init__()
        cnn_channels = cnn_channels or [128, 256, 256]
        self.cnn_channels = cnn_channels
        self.transformer_hidden_dim = transformer_hidden_dim
        self.classifier_type = classifier_type
        self.normalized_softmax_scale = normalized_softmax_scale

        # CNN blocks
        cnn_layers = []
        c_in = input_dim
        for c_out in cnn_channels:
            cnn_layers.append(CNNBlock(c_in, c_out, kernel_size, dropout))
            c_in = c_out
        self.cnn = nn.Sequential(*cnn_layers)

        # Channel attention for signer branch
        self.channel_attention = ChannelAttention(cnn_channels[-1], attention_reduction)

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
        self.classifier = nn.Linear(transformer_hidden_dim, num_gloss, bias=(classifier_type == "ordinary_softmax"))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, frame_mask=None, lambda_grl=1.0):
        B, T, D = x.shape

        # CNN
        x_cnn_in = x.transpose(1, 2)
        x_cnn_out = self.cnn(x_cnn_in)
        cnn_output = x_cnn_out.transpose(1, 2)  # [B, T, 256]

        # Signer branch with channel attention + GRL
        cnn_pooled = masked_mean_pool(cnn_output, frame_mask)  # [B, 256]
        gate = self.channel_attention(cnn_pooled)              # [B, 256]
        signer_feature = cnn_pooled * gate                     # [B, 256]
        rev_feat = grad_reverse(signer_feature, lambda_grl)
        signer_logits = self.signer_classifier(rev_feat)

        # Gloss branch: Transformer (unchanged cnn_output)
        x_t = self.transformer_proj(cnn_output)
        x_t = self.dropout(x_t)
        transformer_output = self.transformer(x_t)

        # Masked temporal mean pooling for gloss
        if frame_mask is not None:
            mask = frame_mask.unsqueeze(-1).float()
            masked_sum = (transformer_output * mask).sum(dim=1)
            valid_counts = mask.sum(dim=1).clamp(min=1)
            pooled = masked_sum / valid_counts
        else:
            pooled = transformer_output.mean(dim=1)

        final_embedding = self.dropout(pooled)

        # Gloss logits: ordinary softmax or normalized softmax
        if self.classifier_type == "normalized_softmax":
            x_norm = F.normalize(final_embedding, dim=1)
            w_norm = F.normalize(self.classifier.weight, dim=1)
            gloss_logits = self.normalized_softmax_scale * F.linear(x_norm, w_norm)
        else:
            gloss_logits = self.classifier(final_embedding)

        return {
            "gloss_logits": gloss_logits,
            "signer_logits": signer_logits,
            "cnn_output": cnn_output,
            "transformer_output": transformer_output,
            "final_embedding": final_embedding,
            "channel_gate": gate,
            "signer_feature": signer_feature,
        }

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
