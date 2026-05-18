"""
Visualization for S9 softmax ablation experiments.
Generates all 10 required figures.
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


S5_HISTORICAL = {
    "train_top1": 0.8766, "train_top3": 0.9817, "train_top5": 0.9908,
    "val_top1": 0.7421, "val_top3": 0.9233, "val_top5": 0.9553,
    "test_top1": 0.7288, "test_top3": 0.9042, "test_top5": 0.9386,
    "train_val_gap_top1": 0.1345,
}

EXP_NAMES_ORDERED = [
    "S5_historical", "S9_control_s5_retrain",
    "S9a_lambda_0.05", "S9b_lambda_0.2",
    "S9c_dropout_0.3", "S9d_dropout_0.4",
    "S9e_label_smoothing_0.05", "S9f_label_smoothing_0.1",
    "S9g_norm_softmax", "S9h_norm_softmax_label_smoothing_0.05",
    "S9i_dropout_0.3_label_smoothing_0.05", "S9j_weight_decay_5e-4",
]

SHORT_NAMES = {
    "S5_historical": "S5_hist",
    "S9_control_s5_retrain": "ctrl",
    "S9a_lambda_0.05": "λ.05",
    "S9b_lambda_0.2": "λ.2",
    "S9c_dropout_0.3": "d.3",
    "S9d_dropout_0.4": "d.4",
    "S9e_label_smoothing_0.05": "ls.05",
    "S9f_label_smoothing_0.1": "ls.1",
    "S9g_norm_softmax": "norm",
    "S9h_norm_softmax_label_smoothing_0.05": "n+ls",
    "S9i_dropout_0.3_label_smoothing_0.05": "d+ls",
    "S9j_weight_decay_5e-4": "wd5e-4",
}


def load_metrics(exp_name, results_dir):
    if exp_name == "S5_historical":
        return S5_HISTORICAL
    path = os.path.join(results_dir, f"{exp_name}_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def get_available_experiments(results_dir):
    exps = ["S5_historical"]
    for f in sorted(os.listdir(results_dir)):
        if f.endswith("_metrics.json"):
            name = f.replace("_metrics.json", "")
            exps.append(name)
    return [e for e in EXP_NAMES_ORDERED if e in exps]


def plot_topk_accuracy_comparison(exps, results_dir, output_path):
    """Figure 1: Top-k accuracy comparison across all experiments."""
    metrics_list = []
    for exp in exps:
        m = load_metrics(exp, results_dir)
        if m:
            m["experiment_name"] = exp
            metrics_list.append(m)

    if not metrics_list:
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    splits = ["train", "val", "test"]
    ks = ["top1", "top3", "top5"]

    for col, split in enumerate(splits):
        for row, k in enumerate(ks):
            ax = axes[row, col] if row < 2 else None
            if ax is None:
                continue
            labels = [SHORT_NAMES.get(m["experiment_name"], m["experiment_name"]) for m in metrics_list]
            values = [m.get(f"{split}_{k}", 0) for m in metrics_list]
            colors = ["gray" if m["experiment_name"] == "S5_historical" else "steelblue" for m in metrics_list]

            bars = ax.bar(range(len(labels)), values, color=colors)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
            ax.set_title(f"{split} {k.upper()}")
            ax.set_ylim(0.5, 1.0)
            ax.axhline(y=values[0] if values else 0, color="gray", linestyle="--", alpha=0.5, label="S5 baseline")
            ax.grid(axis="y", alpha=0.3)

    plt.suptitle("S9 Top-K Accuracy Comparison: Train / Val / Test", fontsize=14, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def plot_test_top1_bar(exps, results_dir, output_path):
    """Figure 2: Test Top-1 bar chart."""
    labels = []
    values = []
    for exp in exps:
        m = load_metrics(exp, results_dir)
        if m:
            labels.append(SHORT_NAMES.get(exp, exp))
            values.append(m.get("test_top1", 0))

    fig, ax = plt.subplots(figsize=(14, 5))
    colors = ["gray" if labels[i] == "S5_hist" else "steelblue" for i in range(len(labels))]
    bars = ax.bar(range(len(labels)), values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Test Top-1 Accuracy")
    ax.set_title("S9 Test Top-1 Accuracy by Experiment")
    ax.axhline(y=values[0] if values else 0.7288, color="gray", linestyle="--", alpha=0.5, label="S5 baseline")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f"{val:.4f}", ha="center", fontsize=7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def plot_test_top5_bar(exps, results_dir, output_path):
    """Figure 3: Test Top-5 bar chart."""
    labels = []
    values = []
    for exp in exps:
        m = load_metrics(exp, results_dir)
        if m:
            labels.append(SHORT_NAMES.get(exp, exp))
            values.append(m.get("test_top5", 0))

    fig, ax = plt.subplots(figsize=(14, 5))
    colors = ["gray" if labels[i] == "S5_hist" else "seagreen" for i in range(len(labels))]
    bars = ax.bar(range(len(labels)), values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Test Top-5 Accuracy")
    ax.set_title("S9 Test Top-5 Accuracy by Experiment")
    ax.axhline(y=values[0] if values else 0.9386, color="gray", linestyle="--", alpha=0.5, label="S5 baseline")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f"{val:.4f}", ha="center", fontsize=7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def plot_top1_gap_comparison(exps, results_dir, output_path):
    """Figure 4: Top-1 gap comparison."""
    labels = []
    train_val_gaps = []
    val_test_gaps = []
    for exp in exps:
        m = load_metrics(exp, results_dir)
        if m:
            labels.append(SHORT_NAMES.get(exp, exp))
            train_val_gaps.append(m.get("train_val_gap_top1", m.get("train_val_gloss_gap", 0)))
            val_test_gaps.append(m.get("val_test_gap_top1", 0))

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 5))
    bars1 = ax.bar(x - width / 2, train_val_gaps, width, label="Train-Val Gap", color="coral")
    bars2 = ax.bar(x + width / 2, val_test_gaps, width, label="Val-Test Gap", color="skyblue")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Gap")
    ax.set_title("S9 Top-1 Gap Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def plot_rank_distribution(exps, results_dir, output_path):
    """Figure 5: Rank distribution comparison."""
    rank_buckets = ["rank=1", "rank=2", "rank=3", "rank=4", "rank=5", "rank>5"]
    data = {}
    for exp in exps:
        m = load_metrics(exp, results_dir)
        if m:
            if exp == "S5_historical":
                rd = S5_HISTORICAL["test_rank_distribution"]
                data[SHORT_NAMES.get(exp, exp)] = [rd[k] for k in rank_buckets]
            else:
                rd = m.get("test_rank_distribution", {})
                total = sum(rd.values()) or 1
                data[SHORT_NAMES.get(exp, exp)] = [rd.get(k, 0) / total for k in rank_buckets]

    if not data:
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(rank_buckets))
    n = len(data)
    width = 0.8 / n

    for i, (label, values) in enumerate(data.items()):
        bars = ax.bar(x + i * width, values, width, label=label, alpha=0.85)

    ax.set_xticks(x + width * (n - 1) / 2)
    ax.set_xticklabels(rank_buckets)
    ax.set_ylabel("Proportion")
    ax.set_title("S9 Test Rank Distribution Comparison")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def plot_rank2_rankgt5(exps, results_dir, output_path):
    """Figure 6: Rank=2 and Rank>5 comparison."""
    labels = []
    rank2_vals = []
    rankgt5_vals = []
    for exp in exps:
        m = load_metrics(exp, results_dir)
        if m:
            labels.append(SHORT_NAMES.get(exp, exp))
            if exp == "S5_historical":
                rd = S5_HISTORICAL["test_rank_distribution"]
                rank2_vals.append(rd["rank=2"])
                rankgt5_vals.append(rd["rank>5"])
            else:
                rd = m.get("test_rank_distribution", {})
                total = sum(rd.values()) or 1
                rank2_vals.append(rd.get("rank=2", 0) / total)
                rankgt5_vals.append(rd.get("rank>5", 0) / total)

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 5))
    bars1 = ax.bar(x - width / 2, rank2_vals, width, label="rank=2", color="orange")
    bars2 = ax.bar(x + width / 2, rankgt5_vals, width, label="rank>5", color="red", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Proportion")
    ax.set_title("S9 Rank=2 and Rank>5 Comparison (lower is better)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def plot_gate_mean_std(exps, results_dir, output_path):
    """Figure 7: Channel gate mean/std comparison."""
    labels = []
    gate_means = []
    gate_stds = []
    for exp in exps:
        if exp == "S5_historical":
            continue  # Skip S5 historical for gate stats
        m = load_metrics(exp, results_dir)
        if m and "channel_gate_mean" in m:
            labels.append(SHORT_NAMES.get(exp, exp))
            gate_means.append(m["channel_gate_mean"])
            gate_stds.append(m["channel_gate_std"])

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 5))
    bars1 = ax.bar(x - width / 2, gate_means, width, label="Gate Mean", color="mediumpurple")
    bars2 = ax.bar(x + width / 2, gate_stds, width, label="Gate Std", color="plum")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Value")
    ax.set_title("S9 Channel Gate Mean & Std by Experiment")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def plot_hard_pair_delta(exps, results_dir, output_path):
    """Figure 8: Hard pair delta top 20."""
    hard_pair_path = os.path.join(results_dir, "hard_pair_comparison.csv")
    if not os.path.exists(hard_pair_path):
        print(f"[visualize] Hard pair comparison not found, skipping")
        return

    df = pd.read_csv(hard_pair_path)
    if df.empty:
        return

    # Use first available non-control experiment for deltas
    delta_cols = [c for c in df.columns if c.endswith("_delta_vs_S5")]
    if not delta_cols:
        return

    # Average absolute delta across experiments
    df["mean_abs_delta"] = df[delta_cols].abs().mean(axis=1)
    top20 = df.nlargest(20, "mean_abs_delta")

    fig, ax = plt.subplots(figsize=(14, 7))
    pair_labels = [f"{r['true_gloss']}→{r['pred_gloss']}" for _, r in top20.iterrows()]

    # Plot deltas for first few experiments
    for col in delta_cols[:6]:
        exp_label = col.replace("_delta_vs_S5", "")
        ax.scatter(pair_labels, top20[col].values, label=SHORT_NAMES.get(exp_label, exp_label), alpha=0.7)

    ax.set_xticks(range(len(pair_labels)))
    ax.set_xticklabels(pair_labels, rotation=45, ha="right", fontsize=7)
    ax.axhline(y=0, color="black", linestyle="-", alpha=0.3)
    ax.set_ylabel("Delta confusion count vs S5")
    ax.set_title("S9 Hard Pair Confusion Delta (Top 20)")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def plot_per_gloss_heatmap(exps, results_dir, output_path):
    """Figure 9: Per-gloss delta heatmap."""
    per_gloss_path = os.path.join(results_dir, "per_gloss_comparison.csv")
    if not os.path.exists(per_gloss_path):
        print(f"[visualize] Per-gloss comparison not found, skipping")
        return

    df = pd.read_csv(per_gloss_path)
    if df.empty:
        return

    # Get Top-1 columns
    top1_cols = [c for c in df.columns if c.endswith("_top1") and c != "gloss_name"]
    if len(top1_cols) < 2:
        return

    # Compute deltas vs control
    ctrl_col = [c for c in top1_cols if "control" in c]
    if ctrl_col:
        base_col = ctrl_col[0]
        for col in top1_cols:
            if col != base_col:
                df[f"{col}_delta"] = df[col] - df[base_col]

    delta_cols = [c for c in df.columns if c.endswith("_delta")]
    if not delta_cols:
        return

    # Select top glosses with largest variance
    gloss_variance = df[delta_cols].var(axis=1)
    top_glosses = gloss_variance.nlargest(30).index
    plot_df = df.loc[top_glosses].set_index("gloss_name")[delta_cols]

    fig, ax = plt.subplots(figsize=(14, 10))
    im = ax.imshow(plot_df.values, cmap="RdBu_r", aspect="auto", vmin=-0.3, vmax=0.3)
    ax.set_xticks(range(len(delta_cols)))
    ax.set_xticklabels([c.replace("_top1_delta", "") for c in delta_cols], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(plot_df.index)))
    ax.set_yticklabels(plot_df.index, fontsize=7)
    ax.set_title("S9 Per-Gloss Test Top-1 Delta Heatmap")
    plt.colorbar(im, ax=ax, label="Delta Top-1")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def plot_train_val_curves(exps, results_dir, logs_dir, output_path):
    """Figure 10: Train/val curves for top 3 candidate experiments."""
    # Find best candidates by val_top1
    best_exps = []
    for exp in exps:
        if exp == "S5_historical":
            continue
        m = load_metrics(exp, results_dir)
        if m:
            best_exps.append((m.get("val_top1", 0), exp))
    best_exps.sort(reverse=True)
    top3 = [e for _, e in best_exps[:3]]

    if not top3:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for i, exp in enumerate(top3):
        ax = axes[i]
        log_path = os.path.join(logs_dir, f"{exp}_train_log.csv")
        if not os.path.exists(log_path):
            ax.set_title(f"{SHORT_NAMES.get(exp, exp)} (no log)")
            continue

        log_df = pd.read_csv(log_path)
        epochs = log_df["epoch"]
        ax.plot(epochs, log_df["train_gloss_accuracy"], label="Train Acc", color="steelblue")
        ax.plot(epochs, log_df["val_gloss_accuracy"], label="Val Acc", color="coral")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title(SHORT_NAMES.get(exp, exp))
        ax.legend()
        ax.grid(alpha=0.3)

    plt.suptitle("S9 Top 3 Candidates (by Val Top-1): Train/Val Curves", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize] Saved {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="S9_softmax_ablation/results")
    parser.add_argument("--logs_dir", type=str, default="S9_softmax_ablation/logs")
    parser.add_argument("--output_dir", type=str, default="S9_softmax_ablation/figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    exps = get_available_experiments(args.results_dir)
    print(f"[visualize] Found {len(exps)} experiments: {exps}")

    plot_topk_accuracy_comparison(exps, args.results_dir,
                                  os.path.join(args.output_dir, "topk_accuracy_comparison_all.png"))
    plot_test_top1_bar(exps, args.results_dir,
                       os.path.join(args.output_dir, "test_top1_bar.png"))
    plot_test_top5_bar(exps, args.results_dir,
                       os.path.join(args.output_dir, "test_top5_bar.png"))
    plot_top1_gap_comparison(exps, args.results_dir,
                             os.path.join(args.output_dir, "top1_gap_comparison.png"))
    plot_rank_distribution(exps, args.results_dir,
                           os.path.join(args.output_dir, "rank_distribution_comparison.png"))
    plot_rank2_rankgt5(exps, args.results_dir,
                       os.path.join(args.output_dir, "rank2_rankgt5_comparison.png"))
    plot_gate_mean_std(exps, args.results_dir,
                       os.path.join(args.output_dir, "channel_gate_mean_std_comparison.png"))
    plot_hard_pair_delta(exps, args.results_dir,
                         os.path.join(args.output_dir, "hard_pair_delta_top20.png"))
    plot_per_gloss_heatmap(exps, args.results_dir,
                           os.path.join(args.output_dir, "per_gloss_delta_heatmap.png"))
    plot_train_val_curves(exps, args.results_dir, args.logs_dir,
                          os.path.join(args.output_dir, "train_val_curve_best_candidates.png"))


if __name__ == "__main__":
    main()
