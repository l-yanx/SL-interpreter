"""
S7: Embedding distance analysis — class centers, distances, error sample margins.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import json
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

from S5_channel_attn_grl.src.dataset import S5Dataset
from S5_channel_attn_grl.src.models import S5Model


def normalize(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def compute_logits_from_checkpoint(embeddings, checkpoint_path, label_to_idx, device="cpu"):
    """Extract classifier weights from checkpoint and compute logits."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", {})
    classifier_weight = state_dict["classifier.weight"].cpu().numpy()  # [80, 256]
    classifier_bias = state_dict["classifier.bias"].cpu().numpy()       # [80]
    logits = embeddings @ classifier_weight.T + classifier_bias
    return logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_dir", type=str, default="S6_topk_analysis/predictions")
    parser.add_argument("--results_dir", type=str, default="S7_hard_pair_analysis/results")
    parser.add_argument("--embeddings_dir", type=str, default="S7_hard_pair_analysis/embeddings")
    parser.add_argument("--checkpoint_path", type=str,
                        default="S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth")
    parser.add_argument("--train_csv", type=str, default="S3_train/splits/train.csv")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    # Load embeddings
    train_npz = np.load(os.path.join(args.embeddings_dir, "train_final_embedding.npz"), allow_pickle=True)
    train_emb = train_npz["embedding"]
    train_glosses = train_npz["gloss_name"]

    test_npz = np.load(os.path.join(args.embeddings_dir, "test_final_embedding.npz"), allow_pickle=True)
    test_emb = test_npz["embedding"]
    test_glosses = test_npz["gloss_name"]

    # Load predictions
    test_pred = pd.read_csv(os.path.join(args.predictions_dir, "test_predictions_topk.csv"))

    # Load label mapping
    _, num_gloss = S5Dataset.build_label_mapping(args.train_csv)
    label_to_idx, _ = S5Dataset.build_label_mapping(args.train_csv)
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    gloss_list = sorted(label_to_idx.keys())
    print(f"[S7] num_gloss={num_gloss}, embedding_dim={train_emb.shape[1]}")

    # --- 9.1 Class centers from train ---
    center_embs = np.zeros((num_gloss, train_emb.shape[1]))
    num_train_per_gloss = np.zeros(num_gloss, dtype=int)

    for i, g in enumerate(train_glosses):
        g = str(g)
        lbl = label_to_idx.get(g, -1)
        if lbl >= 0:
            center_embs[lbl] += train_emb[i]
            num_train_per_gloss[lbl] += 1

    for lbl in range(num_gloss):
        if num_train_per_gloss[lbl] > 0:
            center_embs[lbl] /= num_train_per_gloss[lbl]

    np.savez_compressed(
        os.path.join(args.results_dir, "train_class_centers.npz"),
        center_embeddings=center_embs,
        gloss_labels=np.arange(num_gloss),
        gloss_names=np.array(gloss_list),
        num_train_samples_per_gloss=num_train_per_gloss,
    )
    print(f"[S7] Saved train_class_centers.npz: {center_embs.shape}")

    # --- 9.2 Center distance matrix ---
    center_norm = normalize(center_embs)
    cos_sim = cosine_similarity(center_norm)
    cos_dist = 1.0 - cos_sim
    euc_dist = euclidean_distances(center_embs)

    # Save distance matrix
    dist_rows = []
    for i in range(num_gloss):
        for j in range(num_gloss):
            if i >= j:
                continue
            dist_rows.append({
                "gloss_a": gloss_list[i],
                "gloss_b": gloss_list[j],
                "cosine_distance": round(float(cos_dist[i, j]), 6),
                "euclidean_distance": round(float(euc_dist[i, j]), 4),
            })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(os.path.join(args.results_dir, "class_center_distance_matrix.csv"), index=False)
    print(f"[S7] Saved class_center_distance_matrix.csv: {len(dist_df)} pairs")

    # Nearest neighbors
    hard_pair_list = pd.read_csv(os.path.join(args.results_dir, "hard_pair_list.csv"))
    confusion_set = set()
    for _, row in hard_pair_list.iterrows():
        confusion_set.add((row["true_gloss"], row["pred_gloss"]))
    confusion_counts = {}
    for (a, b) in confusion_set:
        confusion_counts[(a, b)] = int(hard_pair_list[(hard_pair_list["true_gloss"] == a) & (hard_pair_list["pred_gloss"] == b)]["count"].sum())

    nn_rows = []
    for i, g in enumerate(gloss_list):
        # Skip self
        neighbor_indices = np.argsort(cos_dist[i])
        rank = 0
        for j in neighbor_indices:
            if i == j:
                continue
            rank += 1
            neighbor_g = gloss_list[j]
            is_cp = (g, neighbor_g) in confusion_set
            cp_count = confusion_counts.get((g, neighbor_g), 0)
            nn_rows.append({
                "gloss_name": g,
                "neighbor_rank": rank,
                "neighbor_gloss": neighbor_g,
                "cosine_distance": round(float(cos_dist[i, j]), 6),
                "euclidean_distance": round(float(euc_dist[i, j]), 4),
                "is_confusion_pair": int(is_cp),
                "confusion_count": cp_count,
            })
            if rank >= 10:
                break

    nn_df = pd.DataFrame(nn_rows)
    nn_df.to_csv(os.path.join(args.results_dir, "class_center_nearest_neighbors.csv"), index=False)
    print(f"[S7] Saved class_center_nearest_neighbors.csv: {len(nn_df)} rows")

    # --- 9.3 Hard pair center distance ---
    hp_center_rows = []
    for _, row in hard_pair_list.iterrows():
        true_g = row["true_gloss"]
        pred_g = row["pred_gloss"]
        ti = label_to_idx.get(true_g, -1)
        pi = label_to_idx.get(pred_g, -1)
        if ti < 0 or pi < 0:
            continue
        cd = float(cos_dist[ti, pi])
        ed = float(euc_dist[ti, pi])

        # true_center_neighbor_rank_of_pred
        nn_of_true = nn_df[nn_df["gloss_name"] == true_g].sort_values("neighbor_rank")
        true_nn_rank_of_pred = int(nn_of_true[nn_of_true["neighbor_gloss"] == pred_g]["neighbor_rank"].iloc[0]) if len(nn_of_true[nn_of_true["neighbor_gloss"] == pred_g]) > 0 else -1

        nn_of_pred = nn_df[nn_df["gloss_name"] == pred_g].sort_values("neighbor_rank")
        pred_nn_rank_of_true = int(nn_of_pred[nn_of_pred["neighbor_gloss"] == true_g]["neighbor_rank"].iloc[0]) if len(nn_of_pred[nn_of_pred["neighbor_gloss"] == true_g]) > 0 else -1

        hp_center_rows.append({
            "true_gloss": true_g,
            "pred_gloss": pred_g,
            "confusion_count": int(row["count"]),
            "top5_contains_true_ratio": float(row["top5_contains_true_ratio"]),
            "mean_true_rank": float(row["mean_true_rank"]),
            "cosine_distance": round(cd, 6),
            "euclidean_distance": round(ed, 4),
            "true_center_neighbor_rank_of_pred": true_nn_rank_of_pred,
            "pred_center_neighbor_rank_of_true": pred_nn_rank_of_true,
        })

    hp_center_df = pd.DataFrame(hp_center_rows)
    hp_center_df.to_csv(os.path.join(args.results_dir, "hard_pair_center_distance.csv"), index=False)
    print(f"[S7] Saved hard_pair_center_distance.csv: {len(hp_center_df)} rows")

    # --- 9.4 Error sample center distance ---
    test_errors = test_pred[test_pred["top1_correct"] == 0].copy()
    error_indices = test_errors.index.tolist()

    test_emb_norm = normalize(test_emb)
    center_norm_emb = normalize(center_embs)

    # Compute logits for all test samples via classifier weights
    print("[S7] Computing logits for test samples...")
    all_logits = compute_logits_from_checkpoint(test_emb, args.checkpoint_path, label_to_idx)

    error_sample_rows = []
    for idx in error_indices:
        row = test_pred.iloc[idx]
        emb = test_emb[idx]
        emb_n = test_emb_norm[idx]
        true_g = str(row["gloss_name"])
        pred_g = str(row["top1_pred_gloss"])
        tl = int(row["gloss_label"])
        pl = int(row["top1_pred_label"])

        # Cosine distances to centers
        d_true_cos = float(1.0 - np.dot(emb_n, center_norm_emb[tl]))
        d_pred_cos = float(1.0 - np.dot(emb_n, center_norm_emb[pl]))
        margin_cos = d_true_cos - d_pred_cos

        # Euclidean distances
        d_true_euc = float(np.linalg.norm(emb - center_embs[tl]))
        d_pred_euc = float(np.linalg.norm(emb - center_embs[pl]))
        margin_euc = d_true_euc - d_pred_euc

        # Logits
        true_logit = float(all_logits[idx, tl])
        pred_logit = float(all_logits[idx, pl])
        logit_margin = pred_logit - true_logit

        error_sample_rows.append({
            "sample_id": str(row["sample_id"]),
            "participant_id": int(row["participant_id"]),
            "true_gloss": true_g,
            "top1_pred_gloss": pred_g,
            "rank_of_true_gloss": int(row["rank_of_true_gloss"]),
            "top5_correct": int(row["top5_correct"]),
            "dist_to_true_center_cosine": round(d_true_cos, 6),
            "dist_to_pred_center_cosine": round(d_pred_cos, 6),
            "cosine_margin_true_minus_pred": round(margin_cos, 6),
            "dist_to_true_center_euclidean": round(d_true_euc, 4),
            "dist_to_pred_center_euclidean": round(d_pred_euc, 4),
            "euclidean_margin_true_minus_pred": round(margin_euc, 4),
            "true_logit": round(true_logit, 4),
            "pred_logit": round(pred_logit, 4),
            "logit_margin_pred_minus_true": round(logit_margin, 4),
            "npz_path": str(row["npz_path"]),
        })

    error_dist_df = pd.DataFrame(error_sample_rows)
    error_dist_df.to_csv(os.path.join(args.results_dir, "test_error_sample_center_distance.csv"), index=False)
    print(f"[S7] Saved test_error_sample_center_distance.csv: {len(error_dist_df)} rows")

    # Print margin statistics
    margin_positive = (error_dist_df["cosine_margin_true_minus_pred"] > 0).sum()
    margin_negative = (error_dist_df["cosine_margin_true_minus_pred"] < 0).sum()
    print(f"[S7] Error margin stats: cosine_margin > 0: {margin_positive}, < 0: {margin_negative}")
    print(f"[S7]   ratio margin>0: {margin_positive/len(error_dist_df):.4f}")
    top5_wrong_mask = error_dist_df["top5_correct"] == 0
    tw_mask = error_dist_df["top5_correct"] == 1
    print(f"[S7]   Top5 wrong avg margin: {error_dist_df[top5_wrong_mask]['cosine_margin_true_minus_pred'].mean():.4f}")
    print(f"[S7]   Top-1 wrong Top-5 correct avg margin: {error_dist_df[tw_mask]['cosine_margin_true_minus_pred'].mean():.4f}")
    print(f"[S7]   logit_margin_pred_minus_true mean: {error_dist_df['logit_margin_pred_minus_true'].mean():.4f}, median: {error_dist_df['logit_margin_pred_minus_true'].median():.4f}")

    # --- Top 10 hard pair samples ---
    top10_pairs = hard_pair_list.head(10)
    top10_sample_rows = []
    for pair_idx, (_, hp_row) in enumerate(top10_pairs.iterrows()):
        true_g = hp_row["true_gloss"]
        pred_g = hp_row["pred_gloss"]
        pair_samples = test_errors[(test_errors["gloss_name"] == true_g) & (test_errors["top1_pred_gloss"] == pred_g)]
        for _, s_row in pair_samples.iterrows():
            sid = str(s_row["sample_id"])
            err_row = error_dist_df[error_dist_df["sample_id"] == sid]
            if len(err_row) == 0:
                continue
            er = err_row.iloc[0]
            top10_sample_rows.append({
                "pair_id": pair_idx + 1,
                "true_gloss": true_g,
                "pred_gloss": pred_g,
                "sample_id": sid,
                "participant_id": int(s_row["participant_id"]),
                "rank_of_true_gloss": int(s_row["rank_of_true_gloss"]),
                "top5_correct": int(s_row["top5_correct"]),
                "top5_pred_glosses": s_row["top5_pred_glosses"],
                "top5_probs": s_row["top5_probs"],
                "dist_to_true_center_cosine": er["dist_to_true_center_cosine"],
                "dist_to_pred_center_cosine": er["dist_to_pred_center_cosine"],
                "cosine_margin_true_minus_pred": er["cosine_margin_true_minus_pred"],
                "npz_path": s_row["npz_path"],
                "true_logit": er["true_logit"],
                "pred_logit": er["pred_logit"],
                "logit_margin_pred_minus_true": er["logit_margin_pred_minus_true"],
            })

    top10_df = pd.DataFrame(top10_sample_rows)
    top10_csv = os.path.join(args.results_dir, "top10_hard_pair_samples.csv")
    top10_df.to_csv(top10_csv, index=False)
    print(f"[S7] Saved top10_hard_pair_samples.csv: {len(top10_df)} samples from {len(top10_pairs)} pairs")


if __name__ == "__main__":
    main()
