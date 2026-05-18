"""
S7: Extract final_embedding from S5 model for train/val/test.
Embedding order must exactly match S6 predictions CSV row order.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import json
import argparse
import yaml
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from S5_channel_attn_grl.src.dataset import S5Dataset
from S5_channel_attn_grl.src.models import S5Model
from S7_hard_pair_analysis.src.utils import run_s7_preflight


@torch.no_grad()
def extract_embeddings_for_predictions(model, dataloader, device):
    """Extract final_embedding preserving DataLoader order."""
    model.eval()
    all_embeddings = []
    all_sample_ids = []
    all_glosses = []
    all_labels = []
    all_signer_ids = []
    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        outputs = model(x, frame_mask=frame_mask)
        emb = outputs["final_embedding"].cpu().numpy()
        all_embeddings.append(emb)
        all_sample_ids.extend(batch["sample_id"])
        all_glosses.extend(batch["gloss"])
        all_labels.extend(batch["label"].cpu().tolist())
        all_signer_ids.extend(batch["signer_id"].cpu().tolist() if isinstance(batch["signer_id"], torch.Tensor) else batch["signer_id"])
    return (np.concatenate(all_embeddings, axis=0),
            [str(s) for s in all_sample_ids],
            all_glosses,
            all_labels,
            all_signer_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="S7_hard_pair_analysis/configs/S7_hard_pair_analysis.yaml")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = args.device
    batch_size = args.batch_size
    num_workers = args.num_workers
    train_csv = cfg["data"]["train_csv"]
    val_csv = cfg["data"]["val_csv"]
    test_csv = cfg["data"]["test_csv"]
    checkpoint_path = cfg["model"]["checkpoint_path"]
    config_path = cfg["model"]["config_path"]
    s6_predictions_dir = cfg["s6_inputs"]["predictions_dir"]
    s6_results_dir = cfg["s6_inputs"]["results_dir"]
    embeddings_dir = cfg["output"]["embeddings_dir"]

    os.makedirs(embeddings_dir, exist_ok=True)

    # Preflight
    print("=" * 60)
    print("[S7] Running preflight check...")
    errors = run_s7_preflight(s6_predictions_dir, s6_results_dir, checkpoint_path, config_path,
                              train_csv, val_csv, test_csv)
    if errors:
        print("[S7] Preflight FAILED. Aborting.")
        sys.exit(1)
    print("=" * 60)

    # Load S5 checkpoint
    print("[S7] Loading S5 checkpoint...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    label_to_idx = ckpt.get("label_to_idx")
    signer_to_idx = ckpt.get("signer_to_idx")
    if label_to_idx is None:
        label_to_idx, _ = S5Dataset.build_label_mapping(train_csv)
    if signer_to_idx is None:
        signer_to_idx, _ = S5Dataset.build_signer_mapping(train_csv)

    print(f"[S7] num_gloss={len(label_to_idx)}, num_signers={len(signer_to_idx)}")

    # Build model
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
        num_gloss=len(label_to_idx),
        num_signers=len(signer_to_idx),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"[S7] Model loaded and frozen.")

    # Process each split
    splits_info = [("train", train_csv), ("val", val_csv), ("test", test_csv)]

    for split_name, csv_path in splits_info:
        print(f"[S7] Extracting {split_name} embeddings...")

        # Load S6 predictions to get expected order
        pred_df = pd.read_csv(os.path.join(s6_predictions_dir, f"{split_name}_predictions_topk.csv"))
        expected_ids = pred_df["sample_id"].astype(str).tolist()

        # Build dataset with fixed order matching predictions CSV
        # The S6 predictions were built using S5Dataset with the same CSV,
        # so we use the same dataset class here
        dataset = S5Dataset(csv_path, label_to_idx, signer_to_idx)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(device == "cuda"))

        embeddings, sample_ids, glosses, labels, signer_ids = extract_embeddings_for_predictions(
            model, loader, device)

        # Verify order alignment
        assert sample_ids == expected_ids, \
            f"{split_name}: extracted sample_ids order does not match S6 predictions order! " \
            f"first mismatch at: extracted={sample_ids[0]}, expected={expected_ids[0]}"
        print(f"[S7] {split_name}: order aligned OK ({len(embeddings)} samples)")

        # Save
        npz_path = os.path.join(embeddings_dir, f"{split_name}_final_embedding.npz")
        np.savez_compressed(
            npz_path,
            embedding=embeddings,
            sample_id=np.array(sample_ids),
            participant_id=np.array(signer_ids),
            gloss_name=np.array(glosses),
            gloss_label=np.array(labels),
            original_split=np.array([split_name] * len(sample_ids)),
            top1_pred_gloss=pred_df["top1_pred_gloss"].values,
            top5_pred_glosses=pred_df["top5_pred_glosses"].values,
            rank_of_true_gloss=pred_df["rank_of_true_gloss"].values,
            top1_correct=pred_df["top1_correct"].values,
            top5_correct=pred_df["top5_correct"].values,
            npz_path=pred_df["npz_path"].values,
        )
        print(f"[S7] Saved: {npz_path}")

    print("[S7] Embedding extraction complete.")


if __name__ == "__main__":
    main()
