"""S1 Part 1 - Same Gloss Cross-Signer Visualization.

Visualizes landmark trajectories for the same gloss performed by different signers,
to assess signer style bias vs. gloss semantic consistency.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import (
    TRAIN_CSV, SELECTED_SIGNS, S1_ROOT, LANDMARK_GROUPS,
    load_parquet, safe_stats_with_missing,
)


def select_cross_signer_samples(meta, missingness, min_signers=5, min_samples=3, top_n=10):
    """Select glosses with good cross-signer coverage for visualization."""
    merged = meta.merge(missingness[["path", "quality_bucket", "num_frames"]], on="path")
    good_usable = merged[merged["quality_bucket"].isin(["good", "usable"])]

    gloss_stats = good_usable.groupby("sign").agg(
        num_samples=("path", "count"),
        num_signers=("participant_id", "nunique"),
    ).reset_index()

    candidates = gloss_stats[
        (gloss_stats["num_signers"] >= min_signers) &
        (gloss_stats["num_samples"] >= min_signers * 5)
    ].nlargest(top_n, "num_signers")

    samples = []
    for _, crow in candidates.iterrows():
        gloss = crow["sign"]
        gloss_data = good_usable[good_usable["sign"] == gloss]
        signers = gloss_data["participant_id"].unique()
        selected_signers = signers[:min(min_signers, len(signers))]
        for signer in selected_signers:
            signer_data = gloss_data[gloss_data["participant_id"] == signer]
            picks = signer_data.head(min(min_samples, len(signer_data)))
            for _, srow in picks.iterrows():
                samples.append({
                    "gloss": gloss,
                    "signer": signer,
                    "file_path": srow["file_path"],
                    "sequence_id": srow["sequence_id"],
                    "num_frames": srow["num_frames"],
                })

    result = pd.DataFrame(samples)
    return result


def load_landmark_sequence(file_path):
    """Load a parquet file and return frame-indexed landmark arrays by group."""
    df = load_parquet(file_path)
    frames = sorted(df["frame"].unique())

    result = {"frames": frames}
    for group_name, lm_indices in LANDMARK_GROUPS.items():
        group_data = df[(df["type"] == group_name) & (df["landmark_index"].isin(lm_indices))]
        n_frames = len(frames)
        arr = np.full((n_frames, len(lm_indices), 3), np.nan)
        for fi, frame in enumerate(frames):
            fd = group_data[group_data["frame"] == frame]
            for _, row in fd.iterrows():
                try:
                    li = lm_indices.index(row["landmark_index"])
                    arr[fi, li, 0] = row["x"]
                    arr[fi, li, 1] = row["y"]
                    arr[fi, li, 2] = row["z"]
                except ValueError:
                    pass
        result[group_name] = arr
        result[f"{group_name}_valid"] = np.isfinite(arr).all(axis=2)

    return result


def get_hand_trajectory(seq, hand_name):
    """Get the centroid trajectory of a hand."""
    arr = seq[hand_name]
    valid = seq[f"{hand_name}_valid"]
    centroid = np.full((arr.shape[0], 3), np.nan)
    for fi in range(arr.shape[0]):
        if valid[fi].any():
            centroid[fi] = np.nanmean(arr[fi][valid[fi]], axis=0)
    return centroid


def get_wrist_trajectory(seq, side="left"):
    """Get wrist trajectory from pose landmarks."""
    pose = seq["pose"]
    # POSE_LANDMARKS = [11, 12, 13, 14, 15, 16]
    wrist_col = 4 if side == "left" else 5
    if pose.shape[1] > wrist_col:
        return pose[:, wrist_col, :]
    return np.full((pose.shape[0], 3), np.nan)


def plot_hand_trajectory(ax, seq, color, label, hand_name="left_hand"):
    """Plot hand centroid trajectory on given axes."""
    traj = get_hand_trajectory(seq, hand_name)
    valid_mask = np.isfinite(traj).all(axis=1)
    if valid_mask.sum() > 0:
        ax.plot(traj[valid_mask, 0], traj[valid_mask, 1], color=color, alpha=0.7, linewidth=1)
        ax.scatter(traj[valid_mask, 0], traj[valid_mask, 1], color=color, s=8, alpha=0.5)
        ax.scatter(traj[valid_mask, 0][0], traj[valid_mask, 1][0], color=color, s=30, marker="o", label=f"{label} start")
        ax.scatter(traj[valid_mask, 0][-1], traj[valid_mask, 1][-1], color=color, s=30, marker="s", label=f"{label} end")
    else:
        ax.text(0.5, 0.5, f"{label}: all NaN", transform=ax.transAxes, ha="center")


def plot_motion_energy(ax, seq, color, label):
    """Plot motion energy curve."""
    all_coords = []
    for group_name in LANDMARK_GROUPS:
        arr = seq[group_name]
        if arr.size > 0:
            reshaped = arr.reshape(arr.shape[0], -1)
            all_coords.append(reshaped)
    if all_coords:
        combined = np.concatenate(all_coords, axis=1)
        if combined.shape[0] > 1:
            diffs = np.diff(combined, axis=0)
            energy = np.sqrt((diffs ** 2).sum(axis=1))
            valid_mask = np.isfinite(energy)
            if valid_mask.sum() > 0:
                ax.plot(np.arange(len(energy)), energy, color=color, alpha=0.7, linewidth=1, label=label)


def main():
    meta = pd.read_csv(TRAIN_CSV)
    meta["file_path"] = meta["path"].apply(lambda p: str(SELECTED_SIGNS / p))
    missingness = pd.read_csv(S1_ROOT / "tables" / "missingness_report.csv")

    print("Selecting cross-signer samples...")
    samples = select_cross_signer_samples(meta, missingness)
    out_table = S1_ROOT / "tables" / "same_gloss_cross_signer_samples.csv"
    samples.to_csv(out_table, index=False)
    print(f"Saved: {out_table} ({len(samples)} samples)")

    glosses = samples["gloss"].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for gloss in glosses:
        gloss_samples = samples[samples["gloss"] == gloss]
        signers = gloss_samples["signer"].unique()
        signer_colors = {s: colors[i % len(colors)] for i, s in enumerate(signers)}

        print(f"  Processing gloss: {gloss} ({len(gloss_samples)} samples, {len(signers)} signers)")

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f"Gloss: {gloss} — Cross-Signer Landmark Analysis", fontsize=14)

        for _, srow in gloss_samples.iterrows():
            seq = load_landmark_sequence(srow["file_path"])
            c = signer_colors[srow["signer"]]
            label = f"signer_{srow['signer']}"

            # Left hand trajectory
            plot_hand_trajectory(axes[0, 0], seq, c, label, "left_hand")
            # Right hand trajectory
            plot_hand_trajectory(axes[0, 1], seq, c, label, "right_hand")
            # Motion energy
            plot_motion_energy(axes[0, 2], seq, c, label)

            # Wrist trajectory
            for side_idx, side in enumerate(["left", "right"]):
                wrist = get_wrist_trajectory(seq, side)
                valid = np.isfinite(wrist).all(axis=1)
                if valid.sum() > 0:
                    axes[1, side_idx].plot(wrist[valid, 0], wrist[valid, 1], color=c, alpha=0.7, linewidth=1)

            # Face landmark trajectory (nose tip as proxy)
            face_arr = seq["face"]
            if face_arr.size > 0:
                nose_idx = 0
                nose_traj = face_arr[:, nose_idx, :]
                valid = np.isfinite(nose_traj).all(axis=1)
                if valid.sum() > 0:
                    axes[1, 2].plot(nose_traj[valid, 0], nose_traj[valid, 1], color=c, alpha=0.7, linewidth=1, label=label)

        axes[0, 0].set_title("Left Hand Centroid Trajectory (XY)")
        axes[0, 0].set_xlabel("X"); axes[0, 0].set_ylabel("Y")
        axes[0, 1].set_title("Right Hand Centroid Trajectory (XY)")
        axes[0, 1].set_xlabel("X"); axes[0, 1].set_ylabel("Y")
        axes[0, 2].set_title("Motion Energy")
        axes[0, 2].set_xlabel("Frame"); axes[0, 2].set_ylabel("Energy")
        axes[1, 0].set_title("Left Wrist Trajectory (XY)")
        axes[1, 1].set_title("Right Wrist Trajectory (XY)")
        axes[1, 2].set_title("Nose Tip Trajectory (XY)")

        handles, labels = axes[1, 2].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="lower center", ncol=min(6, len(handles)), fontsize=8)

        fig.tight_layout(rect=[0, 0.06, 1, 0.96])

        out_dir = S1_ROOT / "figures" / "same_gloss_cross_signer"
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{gloss}_cross_signer.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved figure: {gloss}_cross_signer.png")


if __name__ == "__main__":
    main()
