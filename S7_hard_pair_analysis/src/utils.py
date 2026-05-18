"""
S7 utilities: preflight check and shared helpers.
"""
import os
import json
import numpy as np
import pandas as pd
import torch


def run_s7_preflight(s6_predictions_dir, s6_results_dir, checkpoint_path, config_path,
                     train_csv, val_csv, test_csv):
    errors = []

    # 1. S6 predictions exist
    for split in ["train", "val", "test"]:
        p = os.path.join(s6_predictions_dir, f"{split}_predictions_topk.csv")
        if not os.path.exists(p):
            errors.append(f"S6 predictions missing: {p}")

    # 2. S6 results exist
    s6_json = os.path.join(s6_results_dir, "topk_summary_metrics.json")
    if not os.path.exists(s6_json):
        errors.append(f"S6 topk_summary_metrics.json missing: {s6_json}")

    s6_cp = os.path.join(s6_results_dir, "test_top1_confusion_pairs.csv")
    if not os.path.exists(s6_cp):
        errors.append(f"S6 test_top1_confusion_pairs.csv missing: {s6_cp}")

    # 3. S5 checkpoint
    if not os.path.exists(checkpoint_path):
        errors.append(f"S5 checkpoint missing: {checkpoint_path}")

    # 4. S5 config
    if not os.path.exists(config_path):
        errors.append(f"S5 config missing: {config_path}")

    # 5. S3 splits
    for label, path in [("train", train_csv), ("val", val_csv), ("test", test_csv)]:
        if not os.path.exists(path):
            errors.append(f"{label} CSV missing: {path}")

    if errors:
        print(f"[S7 Preflight] FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
        return errors

    # 6. S6 predictions content checks
    for split in ["train", "val", "test"]:
        p = os.path.join(s6_predictions_dir, f"{split}_predictions_topk.csv")
        df = pd.read_csv(p)

        if "sample_id" not in df.columns:
            errors.append(f"{split} predictions missing sample_id column")
        if "rank_of_true_gloss" not in df.columns:
            errors.append(f"{split} predictions missing rank_of_true_gloss column")
        if "top5_pred_glosses" not in df.columns:
            errors.append(f"{split} predictions missing top5_pred_glosses column")
        if "top5_probs" not in df.columns:
            errors.append(f"{split} predictions missing top5_probs column")
        if "top5_correct" not in df.columns:
            errors.append(f"{split} predictions missing top5_correct column")
        if "gloss_name" not in df.columns:
            errors.append(f"{split} predictions missing gloss_name column")

        if errors:
            continue

        # Check top5_pred_glosses is valid JSON list of length 5
        for i, val in enumerate(df["top5_pred_glosses"].head(10)):
            try:
                parsed = json.loads(val)
                if not isinstance(parsed, list) or len(parsed) != 5:
                    errors.append(f"{split} row {i}: top5_pred_glosses not length-5 list: {val}")
                    break
            except json.JSONDecodeError:
                errors.append(f"{split} row {i}: top5_pred_glosses invalid JSON: {val}")
                break

        # Check top5_probs length
        for i, val in enumerate(df["top5_probs"].head(10)):
            try:
                parsed = json.loads(val)
                if not isinstance(parsed, list) or len(parsed) != 5:
                    errors.append(f"{split} row {i}: top5_probs not length-5 list")
                    break
            except json.JSONDecodeError:
                errors.append(f"{split} row {i}: top5_probs invalid JSON")
                break

        # Check top5_correct consistency
        for i, row in df.iterrows():
            if row["top5_correct"] == 1:
                top5_pred_glosses = json.loads(row["top5_pred_glosses"])
                if row["gloss_name"] not in top5_pred_glosses:
                    errors.append(f"{split} row {i}: top5_correct=1 but gloss_name "
                                  f"'{row['gloss_name']}' not in top5_pred_glosses {top5_pred_glosses}")
                    break
        if any("top5_correct=1" in e for e in errors):
            break

    # 7. match S6 predictions to S3 CSV
    if not any("S6 predictions missing" in e for e in errors):
        for split, csv_path in [("train", train_csv), ("val", val_csv), ("test", test_csv)]:
            pred_path = os.path.join(s6_predictions_dir, f"{split}_predictions_topk.csv")
            pred_df = pd.read_csv(pred_path)
            split_df = pd.read_csv(csv_path)
            pred_ids = set(pred_df["sample_id"].astype(str))
            split_ids = set(split_df["sequence_id"].astype(str))
            if pred_ids != split_ids:
                errors.append(f"{split}: S6 sample_ids don't match S3 sequence_ids "
                              f"(diff size: {len(pred_ids ^ split_ids)})")

    # 8. S5 checkpoint checks
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        label_to_idx = ckpt.get("label_to_idx", {})
        ckpt_config = ckpt.get("config", {})
        ckpt_num_gloss = ckpt_config.get("num_gloss", len(label_to_idx))

        if len(label_to_idx) != 80:
            errors.append(f"S5 checkpoint label_to_idx count = {len(label_to_idx)}, expected 80")
        if ckpt_num_gloss != 80:
            errors.append(f"S5 checkpoint config.num_gloss = {ckpt_num_gloss}, expected 80")

        state_dict = ckpt.get("model_state_dict", {})
        classifier_weight = state_dict.get("classifier.weight")
        if classifier_weight is not None:
            if list(classifier_weight.shape) != [80, 256]:
                errors.append(f"S5 classifier.weight shape = {list(classifier_weight.shape)}, expected [80, 256]")
        else:
            errors.append("S5 checkpoint missing classifier.weight")

        # final_embedding dim check: the classifier input dim is the embedding dim
        if classifier_weight is not None:
            emb_dim = classifier_weight.shape[1]
            if emb_dim != 256:
                errors.append(f"S5 final_embedding dim = {emb_dim}, expected 256")

    if errors:
        print(f"[S7 Preflight] FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
    else:
        print("[S7 Preflight] All checks passed.")
    return errors
