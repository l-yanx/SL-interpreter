"""
S8a: Evaluate trained heads — generate predictions, metrics, rank distribution, per-gloss, logit margin.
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

from S8a_margin_head.src.heads import LinearHead, CosFaceHead, ArcFaceHead
from S8a_margin_head.src.utils import EmbeddingDataset


def compute_rank_of_true(logits, labels):
    sorted_indices = logits.argsort(dim=1, descending=True)
    ranks = (sorted_indices == labels.unsqueeze(1)).nonzero(as_tuple=True)[1] + 1
    return ranks


def get_topk_info(logits, k, idx_to_label):
    probs = torch.softmax(logits, dim=1)
    topk_probs, topk_indices = probs.topk(k, dim=1)
    labels_list = topk_indices.tolist()
    glosses_list = [[idx_to_label.get(li, str(li)) for li in row] for row in labels_list]
    probs_list = [[round(float(p), 6) for p in row] for row in topk_probs.tolist()]
    return labels_list, glosses_list, probs_list


@torch.no_grad()
def evaluate_head_full(model, dataset, device, idx_to_label):
    model.eval()
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)

    all_logits = []
    all_labels = []

    for batch in loader:
        x = batch["embedding"].to(device)
        y = batch["label"].to(device)
        logits = model.get_logits(x)
        all_logits.append(logits.cpu())
        all_labels.extend(y.cpu().tolist())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels_t = torch.tensor(all_labels)

    top1_preds = all_logits.argmax(dim=1)
    top1_correct = (top1_preds == all_labels_t).numpy()
    top3_correct = all_logits.topk(3, dim=1).indices.eq(all_labels_t.unsqueeze(1)).any(dim=1).numpy()
    top5_correct = all_logits.topk(5, dim=1).indices.eq(all_labels_t.unsqueeze(1)).any(dim=1).numpy()
    ranks = compute_rank_of_true(all_logits, all_labels_t).numpy()

    top1_l, top1_g, top1_p = get_topk_info(all_logits, 1, idx_to_label)
    top3_l, top3_g, top3_p = get_topk_info(all_logits, 3, idx_to_label)
    top5_l, top5_g, top5_p = get_topk_info(all_logits, 5, idx_to_label)

    return {
        "all_logits": all_logits,
        "all_labels": np.array(all_labels),
        "top1_preds": top1_preds.numpy(),
        "ranks": ranks,
        "top1_correct": top1_correct,
        "top3_correct": top3_correct,
        "top5_correct": top5_correct,
        "top1_acc": float(top1_correct.mean()),
        "top3_acc": float(top3_correct.mean()),
        "top5_acc": float(top5_correct.mean()),
        "top1_labels": top1_l,
        "top1_glosses": top1_g,
        "top1_probs": top1_p,
        "top3_labels": top3_l,
        "top3_glosses": top3_g,
        "top3_probs": top3_p,
        "top5_labels": top5_l,
        "top5_glosses": top5_g,
        "top5_probs": top5_p,
    }


def export_predictions(dataset, results, split_name, head_type, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for i in range(len(dataset)):
        t1c = int(results["top1_correct"][i])
        t5c = int(results["top5_correct"][i])
        rows.append({
            "sample_id": dataset.sample_ids[i],
            "original_split": split_name,
            "participant_id": dataset.participant_ids[i],
            "gloss_name": dataset.gloss_names[i],
            "gloss_label": int(dataset.labels[i]),
            "top1_pred_label": int(results["top1_labels"][i][0]),
            "top1_pred_gloss": results["top1_glosses"][i][0],
            "top1_prob": float(results["top1_probs"][i][0]),
            "top3_pred_labels": json.dumps(results["top3_labels"][i]),
            "top3_pred_glosses": json.dumps(results["top3_glosses"][i]),
            "top3_probs": json.dumps(results["top3_probs"][i]),
            "top5_pred_labels": json.dumps(results["top5_labels"][i]),
            "top5_pred_glosses": json.dumps(results["top5_glosses"][i]),
            "top5_probs": json.dumps(results["top5_probs"][i]),
            "top1_correct": t1c,
            "top3_correct": int(results["top3_correct"][i]),
            "top5_correct": t5c,
            "rank_of_true_gloss": int(results["ranks"][i]),
            "is_top1_wrong_top5_correct": 1 if (t1c == 0 and t5c == 1) else 0,
            "npz_path": dataset.npz_paths[i],
        })
    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, f"{head_type}_{split_name}_predictions_topk.csv")
    df.to_csv(csv_path, index=False)
    return df


def rank_bucket_summary(ranks, top1_arr, top5_arr):
    total = len(ranks)
    buckets = {str(r): int((ranks == r).sum()) for r in [1, 2, 3, 4, 5]}
    buckets[">5"] = int((ranks > 5).sum())

    mask = (top1_arr == 0) & (top5_arr == 1)
    tw_ranks = ranks[mask]
    tw_buckets = {}
    for r in [2, 3, 4, 5]:
        tw_buckets[str(r)] = int((tw_ranks == r).sum())

    tw_count = int(mask.sum())
    err_count = int((top1_arr == 0).sum())
    return {
        "buckets": buckets,
        "tw_tc_buckets": tw_buckets,
        "tw_count": tw_count,
        "tw_ratio_all": tw_count / total if total > 0 else 0,
        "tw_ratio_errors": tw_count / err_count if err_count > 0 else 0,
    }


def logit_margin_stats(logits, labels, preds):
    err_mask = preds != labels
    err_idx = np.where(err_mask)[0]
    if len(err_idx) == 0:
        return {"mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0, "count": 0}
    true_logits = logits[err_idx, labels[err_idx]].numpy()
    pred_logits = logits[err_idx, preds[err_idx]].numpy()
    margins = pred_logits - true_logits
    return {
        "mean": float(margins.mean()),
        "median": float(np.median(margins)),
        "p25": float(np.percentile(margins, 25)),
        "p75": float(np.percentile(margins, 75)),
        "count": len(err_idx),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="S8a_margin_head/configs/S8a_margin_head.yaml")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = args.device
    s7_emb_dir = cfg["embedding"]["s7_embeddings_dir"]
    ckpt_dir = cfg["output"]["checkpoint_dir"]
    predictions_dir = cfg["output"]["predictions_dir"]
    results_dir = cfg["output"]["results_dir"]

    os.makedirs(predictions_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    datasets = {}
    for split in ["train", "val", "test"]:
        datasets[split] = EmbeddingDataset(os.path.join(s7_emb_dir, f"{split}_final_embedding.npz"))

    all_glosses = sorted(set(datasets["train"].gloss_names))
    idx_to_label = {i: g for i, g in enumerate(all_glosses)}
    num_classes = len(all_glosses)
    emb_dim = datasets["train"].embeddings.shape[1]
    print(f"[S8a] Evaluate: num_classes={num_classes}, emb_dim={emb_dim}")

    head_types = ["linear", "cosface", "arcface"]

    # S5 original reference (from S6)
    s5_data = {
        "train": {"top1": 0.8766, "top3": 0.9817, "top5": 0.9908},
        "val": {"top1": 0.7421, "top3": 0.9233, "top5": 0.9553},
        "test": {"top1": 0.7288, "top3": 0.9042, "top5": 0.9386},
    }
    # S5 rank distribution (from S7)
    s5_rank = {"1": 0.7288, "2": 0.1347, "3": 0.0409, "4": 0.0223, "5": 0.0121, ">5": 0.0614}

    all_summaries = []
    all_rank_rows = []
    all_margin_rows = []
    per_gloss_all = {}

    for head_type in head_types:
        print(f"\n[S8a] Evaluating {head_type} head...")
        ckpt_path = os.path.join(ckpt_dir, f"S8a_{head_type}_head_best.pth")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        if head_type == "linear":
            model = LinearHead(emb_dim, num_classes)
        elif head_type == "cosface":
            model = CosFaceHead(emb_dim, num_classes, s=ckpt.get("s", 30.0), m=ckpt.get("m", 0.2))
        else:
            model = ArcFaceHead(emb_dim, num_classes, s=ckpt.get("s", 30.0), m=ckpt.get("m", 0.2))

        model.load_state_dict(ckpt["head_state_dict"])
        model.to(device)
        model.eval()
        print(f"  Loaded {head_type} head (epoch={ckpt['epoch']}, val={ckpt['best_val_top1_accuracy']:.4f})")

        for split in ["train", "val", "test"]:
            res = evaluate_head_full(model, datasets[split], device, idx_to_label)
            df = export_predictions(datasets[split], res, split, head_type, predictions_dir)
            print(f"  {split}: Top1={res['top1_acc']:.4f}, Top3={res['top3_acc']:.4f}, Top5={res['top5_acc']:.4f}")

            rb = rank_bucket_summary(res["ranks"], res["top1_correct"], res["top5_correct"])

            # Summary row
            all_summaries.append({
                "head_type": head_type,
                "split": split,
                "top1_acc": res["top1_acc"],
                "top3_acc": res["top3_acc"],
                "top5_acc": res["top5_acc"],
                "top5_minus_top1": res["top5_acc"] - res["top1_acc"],
                "top1_wrong_top5_correct_count": rb["tw_count"],
                "top1_wrong_top5_correct_ratio_all": rb["tw_ratio_all"],
                "top1_wrong_top5_correct_ratio_errors": rb["tw_ratio_errors"],
            })

            # Rank buckets
            for b, c in rb["buckets"].items():
                all_rank_rows.append({
                    "head_type": head_type,
                    "split": split,
                    "rank_bucket": b,
                    "count": c,
                    "ratio": round(c / len(res["ranks"]), 6),
                })

            # TWTC rank buckets
            if split == "test":
                tw_total = rb["tw_count"]
                for r in ["2", "3", "4", "5"]:
                    c = rb["tw_tc_buckets"].get(r, 0)
                    all_rank_rows.append({
                        "head_type": head_type,
                        "split": "test_twtc",
                        "rank_bucket": r,
                        "count": c,
                        "ratio": round(c / tw_total, 6) if tw_total > 0 else 0.0,
                    })

                # Logit margin
                lm = logit_margin_stats(res["all_logits"], res["all_labels"], res["top1_preds"])
                all_margin_rows.append({
                    "head_type": head_type,
                    "test_error_count": lm["count"],
                    "logit_margin_pred_minus_true_mean": lm["mean"],
                    "logit_margin_pred_minus_true_median": lm["median"],
                    "p25": lm["p25"],
                    "p75": lm["p75"],
                })

                # Per-gloss
                pg_rows = []
                for g in sorted(df["gloss_name"].unique()):
                    gdf = df[df["gloss_name"] == g]
                    pg_rows.append({
                        "gloss_name": g,
                        "num_samples": len(gdf),
                        "top1_acc": float(gdf["top1_correct"].mean()),
                        "top3_acc": float(gdf["top3_correct"].mean()),
                        "top5_acc": float(gdf["top5_correct"].mean()),
                        "top5_minus_top1": float(gdf["top5_correct"].mean() - gdf["top1_correct"].mean()),
                    })
                pg_df = pd.DataFrame(pg_rows)
                pg_df.to_csv(os.path.join(results_dir, f"per_gloss_metrics_{head_type}.csv"), index=False)
                per_gloss_all[head_type] = pg_df

    # Add S5 original entries
    for split in ["train", "val", "test"]:
        all_summaries.append({
            "head_type": "S5_original",
            "split": split,
            "top1_acc": s5_data[split]["top1"],
            "top3_acc": s5_data[split]["top3"],
            "top5_acc": s5_data[split]["top5"],
            "top5_minus_top1": s5_data[split]["top5"] - s5_data[split]["top1"],
            "top1_wrong_top5_correct_count": None,
            "top1_wrong_top5_correct_ratio_all": None,
            "top1_wrong_top5_correct_ratio_errors": None,
        })
        for b, ratio in s5_rank.items():
            all_rank_rows.append({
                "head_type": "S5_original",
                "split": split,
                "rank_bucket": b,
                "count": None,
                "ratio": ratio,
            })

    # Save all
    summaries_df = pd.DataFrame(all_summaries)
    summaries_df.to_csv(os.path.join(results_dir, "topk_summary_comparison.csv"), index=False)
    with open(os.path.join(results_dir, "topk_summary_comparison.json"), "w") as f:
        json.dump(all_summaries, f, indent=2)

    pd.DataFrame(all_rank_rows).to_csv(os.path.join(results_dir, "rank_distribution_comparison.csv"), index=False)
    pd.DataFrame(all_margin_rows).to_csv(os.path.join(results_dir, "logit_margin_summary.csv"), index=False)

    # Per-gloss comparison
    s6_test = pd.read_csv("S6_topk_analysis/predictions/test_predictions_topk.csv")
    merged = s6_test.groupby("gloss_name")["top1_correct"].mean().reset_index()
    merged.columns = ["gloss_name", "S5_top1"]
    for ht in head_types:
        if ht in per_gloss_all:
            pg = per_gloss_all[ht][["gloss_name", "top1_acc"]]
            pg.columns = ["gloss_name", f"{ht}_top1"]
            merged = merged.merge(pg, on="gloss_name", how="outer")
    for ht in head_types:
        if f"{ht}_top1" in merged.columns:
            merged[f"{ht}_delta"] = merged[f"{ht}_top1"] - merged["S5_top1"]
    merged.to_csv(os.path.join(results_dir, "per_gloss_comparison.csv"), index=False)

    # Print gaps
    print("\n[S8a] Top-1 Gaps:")
    for ht in ["S5_original"] + head_types:
        sub = summaries_df[summaries_df["head_type"] == ht]
        t1 = float(sub[sub["split"] == "train"]["top1_acc"].iloc[0])
        v1 = float(sub[sub["split"] == "val"]["top1_acc"].iloc[0])
        ts1 = float(sub[sub["split"] == "test"]["top1_acc"].iloc[0])
        print(f"  {ht}: train-val={t1-v1:.4f}, val-test={v1-ts1:.4f}")

    print("\n[S8a] Logit Margin Summary:")
    for _, row in pd.DataFrame(all_margin_rows).iterrows():
        print(f"  {row['head_type']}: mean={row['logit_margin_pred_minus_true_mean']:.4f}, "
              f"median={row['logit_margin_pred_minus_true_median']:.4f}, "
              f"p25={row['p25']:.4f}, p75={row['p75']:.4f}, n={int(row['test_error_count'])}")

    print("[S8a] Evaluation complete.")


if __name__ == "__main__":
    main()
