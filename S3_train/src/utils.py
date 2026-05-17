"""
Utilities: seed setting, early stopping, metrics computation.
"""
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """Early stopping tracker."""

    def __init__(self, patience=10, mode="max", min_delta=0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score = None
        self.best_epoch = -1
        self.counter = 0
        self.should_stop = False

    def __call__(self, epoch: int, score: float) -> bool:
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


@torch.no_grad()
def evaluate_model(model, dataloader, criterion, device):
    """Run evaluation on a given dataloader."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        labels = batch["label"].to(device)
        logits = model(x, frame_mask=frame_mask)
        loss = criterion(logits, labels)
        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    return avg_loss, acc, cm


@torch.no_grad()
def extract_embeddings(model, dataloader, device, layer="final_embedding"):
    """Extract embeddings, gloss labels, and signer IDs from a dataloader."""
    model.eval()
    embeddings = []
    glosses = []
    signer_ids = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        _, feats = model(x, frame_mask=frame_mask, return_features=True)
        emb = feats[layer].cpu().numpy()
        embeddings.append(emb)
        glosses.extend(batch["gloss"])
        signer_ids.extend(batch["signer_id"].cpu().numpy().tolist())
    return np.concatenate(embeddings, axis=0), glosses, signer_ids
