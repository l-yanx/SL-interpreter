"""
Run all S9 ablation experiments with skip/overwrite logic.
"""
import sys
import os
import json
import csv
import argparse
import yaml
import traceback
import torch

from S9_softmax_ablation.src.train_one_experiment import run_experiment
from S9_softmax_ablation.src.utils import run_preflight_check


def check_experiment_complete(exp_name, output_dir="S9_softmax_ablation"):
    """Check if an experiment has completed (checkpoint + metrics exist)."""
    ckpt_path = os.path.join(output_dir, "checkpoints", f"{exp_name}_best.pth")
    metrics_path = os.path.join(output_dir, "results", f"{exp_name}_metrics.json")
    return os.path.exists(ckpt_path) and os.path.exists(metrics_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=str, default="S9_softmax_ablation/configs/S9_ablation_matrix.yaml")
    parser.add_argument("--output_dir", type=str, default="S9_softmax_ablation")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true", help="Re-run already completed experiments")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated list of experiment names to run")
    parser.add_argument("--skip_preflight", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "results"), exist_ok=True)

    # Load ablation matrix
    with open(args.matrix, "r") as f:
        matrix = yaml.safe_load(f)

    experiments = matrix["experiments"]
    exp_names = list(experiments.keys())

    if args.only:
        only_names = set(args.only.split(","))
        exp_names = [n for n in exp_names if n in only_names]
        if not exp_names:
            print(f"[ERROR] No matching experiments for --only={args.only}")
            sys.exit(1)

    print(f"[run_ablation] {len(exp_names)} experiments to run")
    for n in exp_names:
        print(f"  - {n}")

    # Preflight check
    if not args.skip_preflight:
        print("\n[run_ablation] Running preflight check...")
        train_csv = "S3_train/splits/train.csv"
        val_csv = "S3_train/splits/val.csv"
        test_csv = "S3_train/splits/test.csv"
        npz_base = "data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences"
        errors, num_gloss, num_signers = run_preflight_check(train_csv, val_csv, test_csv, npz_base)
        if errors:
            print("[ERROR] Preflight check failed. Fix errors or use --skip_preflight.")
            for e in errors:
                print(f"  - {e}")
            sys.exit(1)
        print(f"[run_ablation] Preflight OK: num_gloss={num_gloss}, num_train_signers={num_signers}")

    # Run experiments
    failed = []
    for exp_name in exp_names:
        print(f"\n{'='*60}")
        print(f"[run_ablation] Experiment: {exp_name}")
        print(f"{'='*60}")

        if check_experiment_complete(exp_name, output_dir) and not args.overwrite:
            print(f"[run_ablation] {exp_name} already complete, skipping. Use --overwrite to re-run.")
            continue

        config = experiments[exp_name]
        config["experiment_name"] = exp_name

        try:
            run_experiment(config, output_dir=output_dir, device=args.device)
            print(f"[run_ablation] {exp_name} completed successfully.")
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            traceback_str = traceback.format_exc()
            print(f"[run_ablation] {exp_name} FAILED: {error_msg}")
            print(traceback_str)
            failed.append({
                "experiment_name": exp_name,
                "error": error_msg,
                "traceback": traceback_str,
            })

    # Save failed experiments
    failed_path = os.path.join(output_dir, "results", "failed_experiments.csv")
    if failed:
        with open(failed_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["experiment_name", "error"])
            writer.writeheader()
            for item in failed:
                writer.writerow({"experiment_name": item["experiment_name"], "error": item["error"]})
    else:
        with open(failed_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["experiment_name", "error"])
    print(f"\n[run_ablation] Failed experiments saved to {failed_path}")

    # Summary
    completed = [n for n in exp_names if n not in {f["experiment_name"] for f in failed}]
    print(f"\n[run_ablation] Summary: {len(completed)}/{len(exp_names)} completed, {len(failed)} failed")
    if failed:
        print("Failures:")
        for item in failed:
            print(f"  - {item['experiment_name']}: {item['error']}")


if __name__ == "__main__":
    main()
