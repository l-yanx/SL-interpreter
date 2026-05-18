"""
S6 Top-k evaluation: load S5 checkpoint, run inference, export per-sample predictions.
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
import torch.nn as nn
from torch.utils.data import DataLoader

from S5_channel_attn_grl.src.dataset import S5Dataset
from S5_channel_attn_grl.src.models import S5Model
from S5_channel_attn_grl.src.utils import set_seed
from S6_topk_analysis.src.utils import run_s6_preflight


def compute_rank_of_true(logits, labels):
    """Compute 1-based rank of true class among all classes (sorted descending)."""
    sorted_indices = logits.argsort(dim=1, descending=True)
    ranks = (sorted_indices == labels.unsqueeze(1)).nonzero(as_tuple=True)[1] + 1
    return ranks


def compute_topk_correct(logits, labels, ks=(1, 3, 5)):
    results = {}
    for k in ks:
        topk = logits.topk(k, dim=1).indices
        correct = topk.eq(labels.unsqueeze(1)).any(dim=1)
        results[k] = correct
    return results


def get_topk_info(logits, k, idx_to_label):
    """Get top-k predictions (labels, glosses, probs) for a batch."""
    probs = torch.softmax(logits, dim=1)
    topk_probs, topk_indices = probs.topk(k, dim=1)
    labels_list = topk_indices.tolist()
    glosses_list = [[idx_to_label.get(li, str(li)) for li in row] for row in labels_list]
    probs_list = [[round(float(p), 6) for p in row] for row in topk_probs.tolist()]
    return labels_list, glosses_list, probs_list


@torch.no_grad()
def evaluate_and_export(model, dataloader, criterion, device, idx_to_label, split_name, output_dir):
    model.eval()
    all_logits = []
    all_labels = []
    all_glosses = []
    all_sample_ids = []
    all_signer_ids = []
    all_participant_ids = []
    all_npz_paths = []

    for batch in dataloader:
        x = batch["x"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        labels = batch["label"].to(device)
        outputs = model(x, frame_mask=frame_mask)
        logits = outputs["gloss_logits"]
        all_logits.append(logits.cpu())
        all_labels.extend(labels.cpu().tolist())
        all_glosses.extend(batch["gloss"])
        all_sample_ids.extend(batch["sample_id"])
        all_signer_ids.extend(batch["signer_id"].cpu().tolist() if isinstance(batch["signer_id"], torch.Tensor) else batch["signer_id"])
        all_participant_ids.extend([batch["signer_id"][i].item() if isinstance(batch["signer_id"], torch.Tensor) else batch["signer_id"][i] for i in range(len(batch["signer_id"]))])
        all_npz_paths.extend([""] * len(batch["label"]))

    all_logits = torch.cat(all_logits, dim=0)
    all_labels_t = torch.tensor(all_labels)

    # Compute loss
    avg_loss = float(nn.CrossEntropyLoss()(all_logits, all_labels_t).item())

    # Top-k correct
    topk_correct = compute_topk_correct(all_logits, all_labels_t, ks=(1, 3, 5))

    # Accuracy
    top1_acc = float(topk_correct[1].float().mean().item())
    top3_acc = float(topk_correct[3].float().mean().item())
    top5_acc = float(topk_correct[5].float().mean().item())

    # Rank of true gloss (1-based)
    ranks = compute_rank_of_true(all_logits, all_labels_t)

    # Top-k info for export
    top1_labels_list, top1_glosses_list, top1_probs_list = get_topk_info(all_logits, 1, idx_to_label)
    top3_labels_list, top3_glosses_list, top3_probs_list = get_topk_info(all_logits, 3, idx_to_label)
    top5_labels_list, top5_glosses_list, top5_probs_list = get_topk_info(all_logits, 5, idx_to_label)

    # Also need npz paths from dataset
    dataset = dataloader.dataset
    npz_paths = [str(dataset.df.iloc[i]["processed_path"]) for i in range(len(dataset))]

    # Build per-sample DataFrame
    rows = []
    for i in range(len(all_labels)):
        top1_correct_val = 1 if topk_correct[1][i].item() else 0
        top3_correct_val = 1 if topk_correct[3][i].item() else 0
        top5_correct_val = 1 if topk_correct[5][i].item() else 0
        is_top1_wrong_top5_correct_val = 1 if (top1_correct_val == 0 and top5_correct_val == 1) else 0

        rows.append({
            "sample_id": str(all_sample_ids[i]),
            "original_split": split_name,
            "participant_id": int(all_participant_ids[i]),
            "signer_id": int(all_signer_ids[i]),
            "gloss_name": str(all_glosses[i]),
            "gloss_label": int(all_labels[i]),
            "top1_pred_label": int(top1_labels_list[i][0]),
            "top1_pred_gloss": str(top1_glosses_list[i][0]),
            "top1_prob": float(top1_probs_list[i][0]),
            "top3_pred_labels": json.dumps(top3_labels_list[i]),
            "top3_pred_glosses": json.dumps(top3_glosses_list[i]),
            "top3_probs": json.dumps(top3_probs_list[i]),
            "top5_pred_labels": json.dumps(top5_labels_list[i]),
            "top5_pred_glosses": json.dumps(top5_glosses_list[i]),
            "top5_probs": json.dumps(top5_probs_list[i]),
            "top1_correct": top1_correct_val,
            "top3_correct": top3_correct_val,
            "top5_correct": top5_correct_val,
            "rank_of_true_gloss": int(ranks[i].item()),
            "is_top1_wrong_top5_correct": is_top1_wrong_top5_correct_val,
            "npz_path": npz_paths[i],
        })

    df = pd.DataFrame(rows)

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{split_name}_predictions_topk.csv")
    df.to_csv(csv_path, index=False)
    print(f"[S6] Saved {split_name} predictions: {csv_path} ({len(df)} samples)")

    return {
        "loss": avg_loss,
        "top1_acc": top1_acc,
        "top3_acc": top3_acc,
        "top5_acc": top5_acc,
        "df": df,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="S6_topk_analysis/configs/S6_topk_analysis.yaml")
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
    predictions_dir = cfg["output"]["predictions_dir"]
    results_dir = cfg["output"]["results_dir"]
    figures_dir = cfg["output"]["figures_dir"]

    os.makedirs(predictions_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # Preflight check
    print("=" * 60)
    print("[S6] Running preflight check...")
    errors = run_s6_preflight(train_csv, val_csv, test_csv, checkpoint_path, config_path)
    if errors:
        print("[S6] Preflight FAILED. Aborting.")
        sys.exit(1)
    print("=" * 60)

    # Load S5 checkpoint
    print("[S6] Loading S5 checkpoint...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    print(f"[S6] Checkpoint epoch: {ckpt.get('epoch', 'unknown')}")

    label_to_idx = ckpt.get("label_to_idx")
    signer_to_idx = ckpt.get("signer_to_idx")
    if label_to_idx is None:
        label_to_idx, _ = S5Dataset.build_label_mapping(train_csv)
    if signer_to_idx is None:
        signer_to_idx, _ = S5Dataset.build_signer_mapping(train_csv)

    idx_to_label = {v: k for k, v in label_to_idx.items()}
    num_gloss = len(label_to_idx)
    num_signers = len(signer_to_idx)

    print(f"[S6] num_gloss={num_gloss}, num_signers={num_signers}")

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
        num_gloss=num_gloss,
        num_signers=num_signers,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    param_count = sum(p.numel() for p in model.parameters())
    print(f"[S6] Model loaded. Parameters: {param_count:,}")

    # Build datasets/loaders
    train_dataset = S5Dataset(train_csv, label_to_idx, signer_to_idx)
    val_dataset = S5Dataset(val_csv, label_to_idx, signer_to_idx)
    test_dataset = S5Dataset(test_csv, label_to_idx, signer_to_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(device == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=(device == "cuda"))

    print(f"[S6] Datasets: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")

    # Evaluate
    print("=" * 60)
    print("[S6] Running evaluation...")
    gloss_criterion = nn.CrossEntropyLoss()

    train_results = evaluate_and_export(model, train_loader, gloss_criterion, device, idx_to_label, "train", predictions_dir)
    val_results = evaluate_and_export(model, val_loader, gloss_criterion, device, idx_to_label, "val", predictions_dir)
    test_results = evaluate_and_export(model, test_loader, gloss_criterion, device, idx_to_label, "test", predictions_dir)

    # Compute summary metrics
    def compute_summary(results, split_name):
        df = results["df"]
        n = len(df)
        top1_wrong_top5_correct = int(df["is_top1_wrong_top5_correct"].sum())
        top1_errors = int((1 - df["top1_correct"]).sum())
        return {
            "split": split_name,
            "loss": results["loss"],
            "num_samples": n,
            "top1_acc": results["top1_acc"],
            "top3_acc": results["top3_acc"],
            "top5_acc": results["top5_acc"],
            "top5_minus_top1": results["top5_acc"] - results["top1_acc"],
            "top1_wrong_top5_correct_count": top1_wrong_top5_correct,
            "top1_wrong_top5_correct_ratio_among_all": top1_wrong_top5_correct / n if n > 0 else 0.0,
            "top1_wrong_top5_correct_ratio_among_top1_errors": top1_wrong_top5_correct / top1_errors if top1_errors > 0 else 0.0,
        }

    summaries = [
        compute_summary(train_results, "train"),
        compute_summary(val_results, "val"),
        compute_summary(test_results, "test"),
    ]

    # Gaps
    gaps = {}
    for metric in ["top1_acc", "top3_acc", "top5_acc"]:
        train_val = summaries[0][metric] - summaries[1][metric]
        val_test = summaries[1][metric] - summaries[2][metric]
        gaps[metric] = {"train_val_gap": round(train_val, 6), "val_test_gap": round(val_test, 6)}

    # Save summary JSON
    summary_json = {
        "model": "S5_channel_attn_grl",
        "checkpoint_path": checkpoint_path,
        "best_epoch": ckpt.get("epoch", -1),
        "summaries": summaries,
        "gaps": gaps,
        "s5_previous_metrics": {
            "train_top1": 0.876619063434075,
            "val_top1": 0.7420907840440165,
            "test_top1": 0.7287878787878788,
            "train_top3": 0.9817336201667786,
            "val_top3": 0.9233149886131287,
            "test_top3": 0.9041666388511658,
            "train_top5": 0.9908252954483032,
            "val_top5": 0.955295741558075,
            "test_top5": 0.9386363625526428,
        },
    }

    json_path = os.path.join(results_dir, "topk_summary_metrics.json")
    with open(json_path, "w") as f:
        json.dump(summary_json, f, indent=2)
    print(f"[S6] Saved summary metrics: {json_path}")

    # Save summary CSV
    df_summary = pd.DataFrame(summaries)
    csv_path = os.path.join(results_dir, "topk_summary_metrics.csv")
    df_summary.to_csv(csv_path, index=False)
    print(f"[S6] Saved summary CSV: {csv_path}")

    # Print summary
    print("=" * 60)
    print("[S6] Top-k Results:")
    for s in summaries:
        print(f"  {s['split']:5s}: Top1={s['top1_acc']:.4f}, Top3={s['top3_acc']:.4f}, Top5={s['top5_acc']:.4f}, "
              f"Top5-Top1={s['top5_minus_top1']:.4f}, top1_wrong_top5_correct={s['top1_wrong_top5_correct_count']}")
    print("  Gaps (train-val / val-test):")
    for metric, g in gaps.items():
        print(f"    {metric}: train_val_gap={g['train_val_gap']:.4f}, val_test_gap={g['val_test_gap']:.4f}")


if __name__ == "__main__":
    main()
