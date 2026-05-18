"""
S6 utilities: preflight check for Top-k analysis task.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch


def run_s6_preflight(train_csv, val_csv, test_csv, checkpoint_path, config_path):
    errors = []

    # 1. Check S5 checkpoint exists
    if not os.path.exists(checkpoint_path):
        errors.append(f"S5 checkpoint not found: {checkpoint_path}")

    # 2. Check S5 config exists
    if not os.path.exists(config_path):
        errors.append(f"S5 config not found: {config_path}")

    # 3. Check CSV files exist
    for label, path in [("train", train_csv), ("val", val_csv), ("test", test_csv)]:
        if not os.path.exists(path):
            errors.append(f"{label} CSV not found: {path}")

    if any("CSV not found" in e for e in errors):
        return errors

    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)

    print(f"[S6 Preflight] Loaded CSVs: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")

    # 4. Check all npz files exist and have correct shapes
    for label, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        missing = []
        bad_shape_seq = []
        bad_shape_mask = []
        for _, row in df.iterrows():
            npz_path = row["processed_path"]
            if not os.path.exists(npz_path):
                missing.append(npz_path)
                continue
            try:
                data = np.load(npz_path)
                seq = data["sequence"]
                mask = data["valid_mask"]
                if seq.shape != (64, 124, 3):
                    bad_shape_seq.append((npz_path, seq.shape))
                if mask.shape != (64, 124):
                    bad_shape_mask.append((npz_path, mask.shape))
            except Exception as e:
                errors.append(f"{label}: Failed to load {npz_path}: {e}")
        if missing:
            errors.append(f"{label}: {len(missing)} npz missing")
        if bad_shape_seq:
            errors.append(f"{label}: {len(bad_shape_seq)} npz wrong seq shape")
        if bad_shape_mask:
            errors.append(f"{label}: {len(bad_shape_mask)} npz wrong mask shape")

    # 5. Check signer disjointness
    train_signers = set(df_train["participant_id"].unique())
    val_signers = set(df_val["participant_id"].unique())
    test_signers = set(df_test["participant_id"].unique())

    if train_signers & val_signers:
        errors.append(f"train ∩ val signers: {train_signers & val_signers}")
    if train_signers & test_signers:
        errors.append(f"train ∩ test signers: {train_signers & test_signers}")
    if val_signers & test_signers:
        errors.append(f"val ∩ test signers: {val_signers & test_signers}")

    # 6. Check no unseen glosses in val/test
    train_glosses = set(df_train["sign"].unique())
    val_glosses = set(df_val["sign"].unique())
    test_glosses = set(df_test["sign"].unique())

    val_unknown = val_glosses - train_glosses
    test_unknown = test_glosses - train_glosses
    if val_unknown:
        errors.append(f"val unseen glosses: {val_unknown}")
    if test_unknown:
        errors.append(f"test unseen glosses: {test_unknown}")

    print(f"[S6 Preflight] Signers: train={len(train_signers)}, val={len(val_signers)}, test={len(test_signers)}, disjoint OK")
    print(f"[S6 Preflight] Glosses: train={len(train_glosses)}, val={len(val_glosses)}, test={len(test_glosses)}, subset OK")

    # 7. Check checkpoint contents
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        ckpt_label_to_idx = ckpt.get("label_to_idx", {})
        ckpt_config = ckpt.get("config", {})
        ckpt_num_gloss = ckpt_config.get("num_gloss", len(ckpt_label_to_idx))
        ckpt_num_signers = ckpt_config.get("num_signers", 0)

        signer_to_idx = ckpt.get("signer_to_idx", {})

        if len(ckpt_label_to_idx) != 80:
            errors.append(f"S5 checkpoint label_to_idx count = {len(ckpt_label_to_idx)}, expected 80")
        if ckpt_num_gloss != 80:
            errors.append(f"S5 checkpoint config.num_gloss = {ckpt_num_gloss}, expected 80")
        if len(signer_to_idx) != 17:
            errors.append(f"S5 checkpoint signer_to_idx count = {len(signer_to_idx)}, expected 17")

        state_dict = ckpt.get("model_state_dict", {})
        classifier_weight = state_dict.get("classifier.weight")
        signer_classifier_weight = state_dict.get("signer_classifier.weight")

        if classifier_weight is not None:
            if list(classifier_weight.shape) != [80, 256]:
                errors.append(f"S5 checkpoint classifier.weight shape = {list(classifier_weight.shape)}, expected [80, 256]")
        else:
            errors.append("S5 checkpoint missing classifier.weight")

        if signer_classifier_weight is not None:
            if list(signer_classifier_weight.shape) != [17, 256]:
                errors.append(f"S5 checkpoint signer_classifier.weight shape = {list(signer_classifier_weight.shape)}, expected [17, 256]")
        else:
            errors.append("S5 checkpoint missing signer_classifier.weight")

        print(f"[S6 Preflight] Checkpoint: label_to_idx={len(ckpt_label_to_idx)}, num_gloss={ckpt_num_gloss}, "
              f"signer_to_idx={len(signer_to_idx)}, classifier.weight={list(classifier_weight.shape) if classifier_weight is not None else 'MISSING'}, "
              f"signer_classifier.weight={list(signer_classifier_weight.shape) if signer_classifier_weight is not None else 'MISSING'}")

    if errors:
        print(f"[S6 Preflight] FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
    else:
        print("[S6 Preflight] All checks passed.")
    return errors
