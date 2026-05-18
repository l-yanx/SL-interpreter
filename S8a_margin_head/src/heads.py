"""
S8a: CosFace and ArcFace margin classification heads.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LinearHead(nn.Module):
    def __init__(self, embedding_dim=256, num_classes=80):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return F.linear(x, self.weight)

    def get_logits(self, x):
        return F.linear(x, self.weight)


class CosFaceHead(nn.Module):
    def __init__(self, embedding_dim=256, num_classes=80, s=30.0, m=0.20):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, labels=None):
        x_norm = F.normalize(x, dim=1)
        w_norm = F.normalize(self.weight, dim=1)
        cosine = F.linear(x_norm, w_norm)
        if labels is None:
            return self.s * cosine
        phi = cosine - self.m
        one_hot = F.one_hot(labels, num_classes=self.weight.size(0)).float()
        logits = self.s * (one_hot * phi + (1 - one_hot) * cosine)
        return logits

    def get_logits(self, x):
        x_norm = F.normalize(x, dim=1)
        w_norm = F.normalize(self.weight, dim=1)
        cosine = F.linear(x_norm, w_norm)
        return self.s * cosine


class ArcFaceHead(nn.Module):
    def __init__(self, embedding_dim=256, num_classes=80, s=30.0, m=0.20, eps=1e-7):
        super().__init__()
        self.s = s
        self.m = m
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, labels=None):
        x_norm = F.normalize(x, dim=1)
        w_norm = F.normalize(self.weight, dim=1)
        cosine = F.linear(x_norm, w_norm).clamp(-1 + self.eps, 1 - self.eps)
        if labels is None:
            return self.s * cosine
        theta = torch.acos(cosine)
        phi = torch.cos(theta + self.m)
        one_hot = F.one_hot(labels, num_classes=self.weight.size(0)).float()
        logits = self.s * (one_hot * phi + (1 - one_hot) * cosine)
        return logits

    def get_logits(self, x):
        x_norm = F.normalize(x, dim=1)
        w_norm = F.normalize(self.weight, dim=1)
        cosine = F.linear(x_norm, w_norm).clamp(-1 + self.eps, 1 - self.eps)
        return self.s * cosine
