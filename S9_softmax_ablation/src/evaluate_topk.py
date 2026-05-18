"""
Post-hoc Top-K evaluation and metric compilation for S9 experiments.
Generates ablation_summary_metrics.csv/json and rank_distribution_comparison.csv.
"""
import sys
import os
import json
import csv
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from S9_softmax_ablation.src.dataset import S9Dataset
from S9_softmax_ablation.src.models import S9Model
from S9_softmax_ablation.src.utils import evaluate_topk, set_seed


S5_HISTORICAL = {
    "train_top1": 0.8766, "train_top3": 0.9817, "train_top5": 0.9908,
    "val_top1": 0.7421, "val_top3": 0.9233, "val_top5": 0.9553,
    "test_top1": 0.7288, "test_top3": 0.9042, "test_top5": 0.9386,
    "train_val_gap_top1": 0.1345,
    "test_rank_distribution": {
        "rank=1": 0.7288, "rank=2": 0.1347, "rank=3": 0.0409,
        "rank=4": 0.0223, "rank=5": 0.0121, "rank>5": 0.0614,
    },
}


def load_experiment_metrics(exp_name, results_dir="S9_softmax_ablation/results"):
    path = os.path.join(results_dir, f"{exp_name}_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def compile_summary(exp_names, results_dir="S9_softmax_ablation/results",
                    output_dir="S9_softmax_ablation/results"):
    """Compile all experiment metrics into summary CSV and JSON."""
    rows = []
    s5 = S5_HISTORICAL
    s9_control = load_experiment_metrics("S9_control_s5_retrain", results_dir)

    for exp_name in exp_names:
        m = load_experiment_metrics(exp_name, results_dir)
        if m is None:
            print(f"[WARN] Metrics not found for {exp_name}, skipping")
            continue

        delta_s5 = m["test_top1"] - s5["test_top1"]
        delta_control_test = m["test_top1"] - s9_control["test_top1"] if s9_control else None
        delta_control_val = m["val_top1"] - s9_control["val_top1"] if s9_control else None

        # Classification per task criteria
        test_top1_delta = delta_control_test if s9_control else delta_s5
        test_top5_drop_s5 = m["test_top5"] - s5["test_top5"]
        train_val_gap_change = (m["train_val_gap_top1"] - s9_control["train_val_gap_top1"]) if s9_control else 0

        if test_top1_delta is not None and test_top1_delta >= 0.010 and test_top5_drop_s5 > -0.005 and train_val_gap_change <= 0:
            verdict = "strong_positive"
        elif test_top1_delta is not None and test_top1_delta >= 0.005 and test_top5_drop_s5 > -0.010:
            verdict = "acceptable_positive"
        elif test_top1_delta is not None and test_top1_delta < 0:
            verdict = "negative"
        elif test_top5_drop_s5 <= -0.010:
            verdict = "negative"
        else:
            verdict = "neutral"

        row = {
            "experiment_name": exp_name,
            "lambda_signer_loss": m.get("lambda_signer_loss", ""),
            "dropout": m.get("dropout", ""),
            "label_smoothing": m.get("label_smoothing", ""),
            "classifier_type": m.get("classifier_type", ""),
            "weight_decay": m.get("weight_decay", ""),
            "train_top1": m["train_top1"],
            "val_top1": m["val_top1"],
            "test_top1": m["test_top1"],
            "test_top3": m["test_top3"],
            "test_top5": m["test_top5"],
            "train_val_gap_top1": m["train_val_gap_top1"],
            "val_test_gap_top1": m["val_test_gap_top1"],
            "rank2_ratio": m.get("test_rank_distribution_prop", {}).get("rank=2", 0),
            "rank_gt5_ratio": m.get("test_rank_distribution_prop", {}).get("rank>5", 0),
            "gate_mean": m.get("channel_gate_mean", 0),
            "gate_std": m.get("channel_gate_std", 0),
            "best_epoch": m.get("best_epoch", -1),
            "delta_test_top1_vs_S5_historical": delta_s5,
            "delta_test_top1_vs_S9_control": delta_control_test,
            "delta_val_top1_vs_S9_control": delta_control_val,
            "verdict": verdict,
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Save CSV
    csv_path = os.path.join(output_dir, "ablation_summary_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"[evaluate_topk] Summary saved to {csv_path}")

    # Save JSON
    json_path = os.path.join(output_dir, "ablation_summary_metrics.json")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"[evaluate_topk] Summary saved to {json_path}")

    return df


def compile_rank_distribution(exp_names, results_dir="S9_softmax_ablation/results",
                              output_dir="S9_softmax_ablation/results"):
    """Compile rank distribution across all experiments."""
    rows = []
    # S5 historical
    s5_row = {"experiment_name": "S5_historical"}
    s5_row.update({f"rank_{k}": v if k != "rank>5" else v for k, v in S5_HISTORICAL["test_rank_distribution"].items()})
    s5_row["rank>5"] = S5_HISTORICAL["test_rank_distribution"]["rank>5"]
    rows.append(s5_row)

    for exp_name in exp_names:
        m = load_experiment_metrics(exp_name, results_dir)
        if m is None:
            continue
        row = {"experiment_name": exp_name}
        rd = m.get("test_rank_distribution", {})
        total = sum(rd.values()) or 1
        row["rank=1"] = rd.get("rank=1", 0) / total
        row["rank=2"] = rd.get("rank=2", 0) / total
        row["rank=3"] = rd.get("rank=3", 0) / total
        row["rank=4"] = rd.get("rank=4", 0) / total
        row["rank=5"] = rd.get("rank=5", 0) / total
        row["rank>5"] = rd.get("rank>5", 0) / total
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "rank_distribution_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"[evaluate_topk] Rank distribution saved to {csv_path}")
    return df


def compile_per_gloss(exp_names, results_dir="S9_softmax_ablation/results",
                      predictions_dir="S9_softmax_ablation/predictions",
                      output_dir="S9_softmax_ablation/results"):
    """Compile per-gloss metrics from prediction CSVs."""
    all_per_gloss = {}

    for exp_name in exp_names:
        pred_path = os.path.join(predictions_dir, f"{exp_name}_test_predictions_topk.csv")
        if not os.path.exists(pred_path):
            continue
        df = pd.read_csv(pred_path)
        per_gloss_rows = []
        for gloss_name, group in df.groupby("true_gloss"):
            n = len(group)
            top1 = (group["pred_1_gloss"] == gloss_name).mean()
            top3 = ((group["pred_1_gloss"] == gloss_name) | (group["pred_2_gloss"] == gloss_name) | (group["pred_3_gloss"] == gloss_name)).mean()
            top5 = ((group["pred_1_gloss"] == gloss_name) | (group["pred_2_gloss"] == gloss_name) | (group["pred_3_gloss"] == gloss_name) | (group["pred_4_gloss"] == gloss_name) | (group["pred_5_gloss"] == gloss_name)).mean()
            per_gloss_rows.append({
                "gloss_name": gloss_name,
                "num_samples": n,
                "top1_acc": top1,
                "top3_acc": top3,
                "top5_acc": top5,
                "top5_minus_top1": top5 - top1,
            })

        per_gloss_df = pd.DataFrame(per_gloss_rows)
        csv_path = os.path.join(output_dir, f"per_gloss_metrics_{exp_name}.csv")
        per_gloss_df.to_csv(csv_path, index=False)
        all_per_gloss[exp_name] = per_gloss_df

    # Compile comparison
    if all_per_gloss:
        glosses = sorted(set().union(*[set(df["gloss_name"]) for df in all_per_gloss.values()]))
        comp_rows = []
        s5_metrics = load_experiment_metrics("S9_control_s5_retrain", results_dir)
        for gloss in glosses:
            row = {"gloss_name": gloss}
            for exp_name in exp_names:
                df = all_per_gloss.get(exp_name)
                if df is not None:
                    gdf = df[df["gloss_name"] == gloss]
                    if len(gdf) > 0:
                        row[f"{exp_name}_top1"] = gdf["top1_acc"].values[0]
            # Delta vs S5 historical (using S5 per-class from S6 if available)
            if "S9_control_s5_retrain_top1" in row:
                row["S9_control_delta_vs_S5"] = None  # Placeholder
            comp_rows.append(row)

        comp_df = pd.DataFrame(comp_rows)
        comp_path = os.path.join(output_dir, "per_gloss_comparison.csv")
        comp_df.to_csv(comp_path, index=False)
        print(f"[evaluate_topk] Per-gloss comparison saved to {comp_path}")

    return all_per_gloss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="S9_softmax_ablation/results")
    parser.add_argument("--predictions_dir", type=str, default="S9_softmax_ablation/predictions")
    parser.add_argument("--output_dir", type=str, default="S9_softmax_ablation/results")
    args = parser.parse_args()

    # Discover experiments with metrics
    exp_names = []
    for f in sorted(os.listdir(args.results_dir)):
        if f.endswith("_metrics.json"):
            exp_names.append(f.replace("_metrics.json", ""))

    if not exp_names:
        print("[evaluate_topk] No experiment metrics found.")
        return

    print(f"[evaluate_topk] Found {len(exp_names)} experiments: {exp_names}")

    compile_summary(exp_names, args.results_dir, args.output_dir)
    compile_rank_distribution(exp_names, args.results_dir, args.output_dir)
    compile_per_gloss(exp_names, args.results_dir, args.predictions_dir, args.output_dir)


if __name__ == "__main__":
    main()
