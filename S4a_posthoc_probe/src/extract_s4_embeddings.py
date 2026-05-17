"""
Extract cnn_output_pooled and final_embedding from frozen S4 model
for all samples, organized by S3b probe split.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src.utils import (
    set_seed, masked_mean_pool, build_path,
    S4_CKPT_PATH, S3_SPLIT_DIR, S3B_SPLIT_DIR, S4A_EMB_DIR, NPZ_BASE_DIR,
)


class ExtractionDataset(Dataset):
    """Dataset for extracting embeddings from all S3 samples."""

    def __init__(self, csv_path, label_to_idx, signer_to_idx):
        self.df = pd.read_csv(csv_path)
        self.label_to_idx = label_to_idx
        self.signer_to_idx = signer_to_idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        npz_path = row["processed_path"]
        data = np.load(npz_path)
        sequence = data["sequence"]  # [64, 124, 3]
        valid_mask = data["valid_mask"]  # [64, 124]

        x = torch.from_numpy(sequence.reshape(64, -1).astype(np.float32))
        valid_mask_t = torch.from_numpy(valid_mask.astype(np.float32))
        frame_mask = (valid_mask_t.sum(dim=1) > 0).float()

        gloss = row["sign"]
        signer_id = int(row["participant_id"])
        sample_id = str(row["sequence_id"])

        gloss_label = self.label_to_idx.get(gloss, -1)
        signer_label = self.signer_to_idx.get(signer_id, -1)

        return {
            "x": x,
            "frame_mask": frame_mask,
            "gloss_label": gloss_label,
            "gloss_name": gloss,
            "signer_id": signer_id,
            "signer_label": signer_label,
            "sample_id": sample_id,
            "npz_path": npz_path,
        }


def extract_all_embeddings():
    set_seed(42)

    # Load S4 model, freeze
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    from S4_cnn_grl.src.models import S4Model
    from S4_cnn_grl.src.dataset import S4Dataset

    ckpt = torch.load(S4_CKPT_PATH, map_location="cpu", weights_only=False)
    model_config = ckpt.get("config", {})
    label_to_idx = ckpt["label_to_idx"]
    num_gloss = len(label_to_idx)
    num_signers_model = model_config.get("num_signers", 17)
    if num_signers_model != 17:
        raise RuntimeError(
            f"S4 checkpoint model signer head is {num_signers_model}, expected 17. "
            "Checkpoint config may be corrupted or from a different experiment."
        )

    print(f"Loaded S4 checkpoint: epoch={ckpt.get('epoch')}, best_val_gloss={ckpt.get('best_val_gloss_accuracy', 'N/A')}")
    print(f"  num_gloss={num_gloss}, num_signers(model head)={num_signers_model}")

    model = S4Model(
        input_dim=model_config.get("input_dim", 372),
        cnn_channels=model_config.get("cnn_channels", [128, 256, 256]),
        kernel_size=model_config.get("kernel_size", 5),
        transformer_hidden_dim=model_config.get("transformer_hidden_dim", 256),
        transformer_heads=model_config.get("transformer_heads", 4),
        transformer_layers=model_config.get("transformer_layers", 2),
        transformer_ffn_dim=model_config.get("transformer_ffn_dim", 512),
        dropout=model_config.get("dropout", 0.2),
        num_gloss=num_gloss,
        num_signers=num_signers_model,
    )
    model.load_state_dict(ckpt["model_state_dict"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"Model frozen on {device}")

    # Load probe split CSVs to build (signer_id, sample_id) → probe_split lookup
    probe_train = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_train.csv"))
    probe_val = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_val.csv"))
    probe_test = pd.read_csv(os.path.join(S3B_SPLIT_DIR, "probe_test.csv"))

    # Load probe signer_to_idx from summary
    import json
    with open(os.path.join(S3B_SPLIT_DIR, "probe_split_summary.json")) as f:
        summary = json.load(f)
    probe_signer_to_idx = {int(k): v for k, v in summary["signer_to_idx"].items()}
    idx_to_signer = {v: k for k, v in probe_signer_to_idx.items()}
    num_probe_signers = len(probe_signer_to_idx)
    if num_probe_signers != 21:
        raise RuntimeError(
            f"S4a probe signer count is {num_probe_signers}, expected 21. "
            "Probe split may be inconsistent with S3b baseline."
        )
    print(f"Probe signer_to_idx: {num_probe_signers} signers")

    # Build probe split lookup
    probe_split_lookup = {}
    for df, split_name in [(probe_train, "train"), (probe_val, "val"), (probe_test, "test")]:
        for _, row in df.iterrows():
            key = (int(row["participant_id"]), str(row["sequence_id"]))
            probe_split_lookup[key] = split_name

    print(f"Probe split lookup: {len(probe_split_lookup)} entries")

    # Process all S3 splits
    os.makedirs(S4A_EMB_DIR, exist_ok=True)

    # Accumulators: {embedding_name: {probe_split: {field: list}}}
    accum = {}
    for emb_name in ["cnn_output_pooled", "final_embedding"]:
        accum[emb_name] = {"train": {}, "val": {}, "test": {}}

    field_names = ["embedding", "signer_id", "signer_label", "gloss_name",
                   "gloss_label", "sample_id", "probe_split", "original_split", "npz_path"]

    batch_size = 64
    for s3_split in ["train", "val", "test"]:
        csv_path = os.path.join(S3_SPLIT_DIR, f"{s3_split}.csv")
        print(f"\nProcessing {s3_split} split from {csv_path}...")

        ds = ExtractionDataset(csv_path, label_to_idx, probe_signer_to_idx)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

        missing_probe = 0
        for batch in loader:
            x = batch["x"].to(device)
            frame_mask = batch["frame_mask"].to(device)

            with torch.no_grad():
                outputs = model(x, frame_mask=frame_mask)

            # cnn_output_pooled: [B, 256]
            cnn_pooled = masked_mean_pool(outputs["cnn_output"], frame_mask)
            cnn_pooled_np = cnn_pooled.cpu().numpy()

            # final_embedding: [B, 256]
            final_emb_np = outputs["final_embedding"].cpu().numpy()

            for i in range(len(cnn_pooled_np)):
                signer_id = batch["signer_id"][i].item()
                sample_id = batch["sample_id"][i]
                probe_key = (signer_id, sample_id)
                probe_split = probe_split_lookup.get(probe_key, None)

                if probe_split is None:
                    missing_probe += 1
                    continue

                # cnn_output_pooled
                acc_cnn = accum["cnn_output_pooled"][probe_split]
                acc_cnn.setdefault("embedding", []).append(cnn_pooled_np[i])
                acc_cnn.setdefault("signer_id", []).append(signer_id)
                acc_cnn.setdefault("signer_label", []).append(batch["signer_label"][i].item())
                acc_cnn.setdefault("gloss_name", []).append(batch["gloss_name"][i])
                acc_cnn.setdefault("gloss_label", []).append(batch["gloss_label"][i].item())
                acc_cnn.setdefault("sample_id", []).append(sample_id)
                acc_cnn.setdefault("probe_split", []).append(probe_split)
                acc_cnn.setdefault("original_split", []).append(s3_split)
                acc_cnn.setdefault("npz_path", []).append(batch["npz_path"][i])

                # final_embedding
                acc_final = accum["final_embedding"][probe_split]
                acc_final.setdefault("embedding", []).append(final_emb_np[i])
                acc_final.setdefault("signer_id", []).append(signer_id)
                acc_final.setdefault("signer_label", []).append(batch["signer_label"][i].item())
                acc_final.setdefault("gloss_name", []).append(batch["gloss_name"][i])
                acc_final.setdefault("gloss_label", []).append(batch["gloss_label"][i].item())
                acc_final.setdefault("sample_id", []).append(sample_id)
                acc_final.setdefault("probe_split", []).append(probe_split)
                acc_final.setdefault("original_split", []).append(s3_split)
                acc_final.setdefault("npz_path", []).append(batch["npz_path"][i])

        if missing_probe > 0:
            print(f"  {missing_probe} samples not found in probe split lookup")

    # Save npz files
    for emb_name in ["cnn_output_pooled", "final_embedding"]:
        for probe_split in ["train", "val", "test"]:
            acc = accum[emb_name][probe_split]
            if not acc.get("embedding"):
                print(f"  WARNING: No {emb_name} {probe_split} samples")
                continue
            save_dict = {}
            for field in field_names:
                if field in acc:
                    arr = acc[field]
                    if field == "embedding":
                        save_dict[field] = np.stack(arr, axis=0).astype(np.float32)
                    elif field in ("signer_id", "signer_label", "gloss_label"):
                        save_dict[field] = np.array(arr, dtype=np.int64)
                    else:
                        save_dict[field] = np.array(arr)

            out_path = os.path.join(S4A_EMB_DIR, f"{emb_name}_probe_{probe_split}.npz")
            np.savez(out_path, **save_dict)
            print(f"Saved: {out_path} ({save_dict['embedding'].shape[0]} samples, dim={save_dict['embedding'].shape[1]})")

    # Print summary
    print("\n--- Embedding extraction summary ---")
    for emb_name in ["cnn_output_pooled", "final_embedding"]:
        total = 0
        for probe_split in ["train", "val", "test"]:
            n = len(accum[emb_name][probe_split].get("embedding", []))
            total += n
            print(f"  {emb_name} {probe_split}: {n} samples")
        print(f"  {emb_name} total: {total}")

    print("\nEmbedding extraction complete.")


if __name__ == "__main__":
    extract_all_embeddings()
