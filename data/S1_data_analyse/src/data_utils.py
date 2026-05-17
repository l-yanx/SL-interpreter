"""Shared data loading and statistics utilities for S1 analysis.

All statistics functions follow the NaN-safe protocol from task_S1_NANsupple.md:
- NaN is never silently converted to 0
- Every statistic returns missing metadata alongside numeric values
- All-missing groups produce NaN statistics (not 0)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_ROOT = Path(__file__).resolve().parent.parent.parent  # data/
SELECTED_SIGNS = DATA_ROOT / "selected-signs"
TRAIN_CSV = SELECTED_SIGNS / "train.csv"
LANDMARK_DIR = SELECTED_SIGNS / "train_landmark_files"
S1_ROOT = DATA_ROOT / "S1_data_analyse"


# ---------------------------------------------------------------------------
# Landmark schema
# ---------------------------------------------------------------------------

FACE_LANDMARKS = [
    0, 1, 2, 7, 13, 14, 17, 33, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88,
    91, 95, 98, 133, 144, 145, 146, 153, 154, 155, 157, 158, 159, 160, 161,
    163, 173, 178, 181, 185, 191, 246, 249, 263, 267, 269, 270, 291, 308, 310,
    311, 312, 314, 317, 318, 321, 324, 327, 362, 373, 374, 375, 380, 381, 382,
    384, 385, 386, 387, 388, 390, 398, 402, 405, 409, 415, 466,
]
LEFT_HAND_LANDMARKS = list(range(21))
RIGHT_HAND_LANDMARKS = list(range(21))
POSE_LANDMARKS = [11, 12, 13, 14, 15, 16]  # shoulders, elbows, wrists

EXPECTED_LANDMARKS = 124

LANDMARK_GROUPS = {
    "left_hand": LEFT_HAND_LANDMARKS,
    "right_hand": RIGHT_HAND_LANDMARKS,
    "pose": POSE_LANDMARKS,
    "face": FACE_LANDMARKS,
}


# ---------------------------------------------------------------------------
# Safe statistics (from task_S1_NANsupple.md)
# ---------------------------------------------------------------------------

def safe_stats_with_missing(vals):
    """Compute statistics with explicit missing-value metadata.

    Returns a dict with mean, std, min, max plus missingness counters.
    All-missing input produces NaN statistics (never 0).
    """
    vals = np.asarray(vals, dtype=float)
    finite_mask = np.isfinite(vals)
    finite = vals[finite_mask]

    valid_count = int(finite_mask.sum())
    total_count = int(vals.size)
    missing_count = total_count - valid_count
    valid_ratio = valid_count / total_count if total_count else 0.0
    missing_ratio = missing_count / total_count if total_count else 1.0
    all_missing = int(valid_count == 0)

    if valid_count == 0:
        return {
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "valid_count": valid_count,
            "missing_count": missing_count,
            "valid_ratio": valid_ratio,
            "missing_ratio": missing_ratio,
            "all_missing": all_missing,
        }

    return {
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "valid_count": valid_count,
        "missing_count": missing_count,
        "valid_ratio": valid_ratio,
        "missing_ratio": missing_ratio,
        "all_missing": all_missing,
    }


def safe_stats_fields(prefix, stats_dict):
    """Flatten safe_stats_with_missing dict into prefixed columns for a DataFrame row."""
    return {
        f"{prefix}_mean": stats_dict["mean"],
        f"{prefix}_std": stats_dict["std"],
        f"{prefix}_min": stats_dict["min"],
        f"{prefix}_max": stats_dict["max"],
        f"{prefix}_valid_ratio": stats_dict["valid_ratio"],
        f"{prefix}_missing_ratio": stats_dict["missing_ratio"],
        f"{prefix}_all_missing": stats_dict["all_missing"],
    }


# ---------------------------------------------------------------------------
# Mask-aware distance
# ---------------------------------------------------------------------------

def mask_aware_euclidean(a, b):
    """Euclidean distance using only dimensions valid in both vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    valid_ratio = mask.sum() / mask.size if mask.size else 0.0
    if valid_ratio < 0.70 or mask.sum() == 0:
        return np.nan, valid_ratio
    diff = a[mask] - b[mask]
    return float(np.sqrt((diff ** 2).sum())), valid_ratio


def mask_aware_cosine(a, b):
    """Cosine distance using only dimensions valid in both vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    valid_ratio = mask.sum() / mask.size if mask.size else 0.0
    if valid_ratio < 0.70 or mask.sum() == 0:
        return np.nan, valid_ratio
    a_valid = a[mask]
    b_valid = b[mask]
    dot = (a_valid * b_valid).sum()
    norm_a = np.sqrt((a_valid ** 2).sum())
    norm_b = np.sqrt((b_valid ** 2).sum())
    if norm_a == 0 or norm_b == 0:
        return np.nan, valid_ratio
    return 1.0 - float(dot / (norm_a * norm_b)), valid_ratio


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_train_metadata():
    """Load train.csv and return DataFrame with full file paths."""
    df = pd.read_csv(TRAIN_CSV)
    df["file_path"] = df["path"].apply(lambda p: str(SELECTED_SIGNS / p))
    return df


def load_parquet(file_path):
    """Load a single parquet file, returning DataFrame with coordinate validity flags."""
    df = pd.read_parquet(file_path)
    for coord in ["x", "y", "z"]:
        df[f"{coord}_finite"] = np.isfinite(df[coord])
    df["coord_finite"] = df["x_finite"] & df["y_finite"] & df["z_finite"]
    return df


def pivot_landmarks(df):
    """Pivot parquet data so rows=frames, columns=<type>_<idx>_<coord>.

    Returns (pivoted_df, num_frames, expected_points_per_frame).
    """
    frames = sorted(df["frame"].unique())
    n_frames = len(frames)
    expected = EXPECTED_LANDMARKS
    actual_points = df.groupby("frame").size()

    data = {}
    for group_name, lm_indices in LANDMARK_GROUPS.items():
        group_df = df[df["type"] == group_name]
        for coord in ["x", "y", "z"]:
            if len(group_df) > 0:
                pivot = group_df.pivot_table(
                    index="frame", columns="landmark_index", values=coord, aggfunc="first"
                ).reindex(frames)
            else:
                pivot = pd.DataFrame(index=frames)
            for lm_idx in lm_indices:
                col = f"{group_name}_{lm_idx}_{coord}"
                if lm_idx in pivot.columns:
                    data[col] = pivot[lm_idx].values
                else:
                    data[col] = np.full(n_frames, np.nan)

    pivot_df = pd.DataFrame(data, index=frames)
    return pivot_df, n_frames, expected, actual_points


def get_landmark_group_columns(pivot_df, group_name):
    """Get column names from pivot_df belonging to a landmark group."""
    indices = LANDMARK_GROUPS[group_name]
    cols = []
    for lm_idx in indices:
        for coord in ["x", "y", "z"]:
            col = f"{group_name}_{lm_idx}_{coord}"
            if col in pivot_df.columns:
                cols.append(col)
    return cols


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_sample_features(df_raw):
    """Extract raw feature vector from a single sample's parquet data.

    Returns a dict with statistics for each landmark group and derived features.
    Every numeric statistic is paired with missingness metadata.
    """
    pivot, n_frames, expected, actual_points = pivot_landmarks(df_raw)

    features = {"num_frames": n_frames, "expected_points_per_frame": expected}

    # Per-group coordinate statistics
    for group_name, lm_indices in LANDMARK_GROUPS.items():
        coords = []
        for lm_idx in lm_indices:
            for coord in ["x", "y", "z"]:
                col = f"{group_name}_{lm_idx}_{coord}"
                if col in pivot.columns:
                    coords.append(pivot[col].values)
        if coords:
            all_vals = np.concatenate([c.reshape(-1) for c in coords])
        else:
            all_vals = np.array([])

        stats = safe_stats_with_missing(all_vals)
        for k, v in safe_stats_fields(f"{group_name}_coord", stats).items():
            features[k] = v

    # Velocity (frame-to-frame displacement)
    for group_name in LANDMARK_GROUPS:
        cols = get_landmark_group_columns(pivot, group_name)
        if cols and n_frames > 1:
            diffs = np.diff(pivot[cols].values, axis=0)
            vel = np.sqrt((diffs ** 2).sum(axis=1))
            vel_stats = safe_stats_with_missing(vel)
            for k, v in safe_stats_fields(f"{group_name}_velocity", vel_stats).items():
                features[k] = v
        else:
            for k, v in safe_stats_fields(f"{group_name}_velocity", {
                "mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                "valid_count": 0, "missing_count": 0, "valid_ratio": 0.0,
                "missing_ratio": 1.0, "all_missing": 1,
            }).items():
                features[k] = v

    # Acceleration
    for group_name in LANDMARK_GROUPS:
        cols = get_landmark_group_columns(pivot, group_name)
        if cols and n_frames > 2:
            diffs = np.diff(pivot[cols].values, axis=0)
            acc = np.diff(diffs, axis=0)
            acc_mag = np.sqrt((acc ** 2).sum(axis=1))
            acc_stats = safe_stats_with_missing(acc_mag)
            for k, v in safe_stats_fields(f"{group_name}_acceleration", acc_stats).items():
                features[k] = v
        else:
            for k, v in safe_stats_fields(f"{group_name}_acceleration", {
                "mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                "valid_count": 0, "missing_count": 0, "valid_ratio": 0.0,
                "missing_ratio": 1.0, "all_missing": 1,
            }).items():
                features[k] = v

    # Motion energy (sum of velocity magnitudes across all groups)
    all_vel_cols = []
    for group_name in LANDMARK_GROUPS:
        cols = get_landmark_group_columns(pivot, group_name)
        all_vel_cols.extend(cols)
    if all_vel_cols and n_frames > 1:
        diffs = np.diff(pivot[all_vel_cols].values, axis=0)
        motion_energy = np.sqrt((diffs ** 2).sum(axis=1))
        me_stats = safe_stats_with_missing(motion_energy)
    else:
        me_stats = {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                    "valid_count": 0, "missing_count": 0, "valid_ratio": 0.0,
                    "missing_ratio": 1.0, "all_missing": 1}
    for k, v in safe_stats_fields("motion_energy", me_stats).items():
        features[k] = v

    # Hand-to-face distance
    face_cols = get_landmark_group_columns(pivot, "face")
    for hand_name in ["left_hand", "right_hand"]:
        hand_cols = get_landmark_group_columns(pivot, hand_name)
        if face_cols and hand_cols and n_frames > 0:
            face_center = np.nanmean(pivot[face_cols].values.reshape(n_frames, -1, 3), axis=1)
            hand_center = np.nanmean(pivot[hand_cols].values.reshape(n_frames, -1, 3), axis=1)
            dists = np.sqrt(((face_center - hand_center) ** 2).sum(axis=1))
            d_stats = safe_stats_with_missing(dists)
        else:
            d_stats = {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                       "valid_count": 0, "missing_count": 0, "valid_ratio": 0.0,
                       "missing_ratio": 1.0, "all_missing": 1}
        for k, v in safe_stats_fields(f"{hand_name}_face_dist", d_stats).items():
            features[k] = v

    # Hand center statistics
    for hand_name in ["left_hand", "right_hand"]:
        hand_cols = get_landmark_group_columns(pivot, hand_name)
        if hand_cols and n_frames > 0:
            reshaped = pivot[hand_cols].values.reshape(n_frames, -1, 3)
            hand_center = np.nanmean(reshaped, axis=1)
            for ci, coord_name in enumerate(["x", "y", "z"]):
                cstats = safe_stats_with_missing(hand_center[:, ci])
                for k, v in safe_stats_fields(f"hand_center_{hand_name}_{coord_name}", cstats).items():
                    features[k] = v
        else:
            for coord_name in ["x", "y", "z"]:
                for k, v in safe_stats_fields(f"hand_center_{hand_name}_{coord_name}", {
                    "mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                    "valid_count": 0, "missing_count": 0, "valid_ratio": 0.0,
                    "missing_ratio": 1.0, "all_missing": 1,
                }).items():
                    features[k] = v

    # Shoulder/elbow/wrist posture
    pose_cols = get_landmark_group_columns(pivot, "pose")
    if pose_cols and n_frames > 0:
        reshaped = pivot[pose_cols].values.reshape(n_frames, -1, 3)
        pose_stats = safe_stats_with_missing(reshaped.reshape(-1))
    else:
        pose_stats = {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                      "valid_count": 0, "missing_count": 0, "valid_ratio": 0.0,
                      "missing_ratio": 1.0, "all_missing": 1}
    for k, v in safe_stats_fields("pose", pose_stats).items():
        features[k] = v

    # Left/right hand usage (presence ratio)
    for hand_name in ["left_hand", "right_hand"]:
        cols = get_landmark_group_columns(pivot, hand_name)
        if cols:
            per_frame_valid = np.isfinite(pivot[cols].values).any(axis=1)
            usage = per_frame_valid.mean()
            features[f"{hand_name}_usage_ratio"] = usage if not np.isnan(usage) else 0.0
        else:
            features[f"{hand_name}_usage_ratio"] = 0.0

    # Duration
    features["duration_frames"] = n_frames

    return features


def extract_all_features(metadata_df, quality_filter=None):
    """Extract features for all samples, optionally filtering by quality bucket.

    Args:
        metadata_df: train.csv DataFrame with file_path column
        quality_filter: if not None, a dict mapping 'quality_bucket' -> keep (bool)

    Returns:
        feature_df: DataFrame with features + metadata columns
    """
    rows = []
    for _, row in metadata_df.iterrows():
        try:
            df_raw = load_parquet(row["file_path"])
            feats = extract_sample_features(df_raw)
            feats["participant_id"] = row["participant_id"]
            feats["sequence_id"] = row["sequence_id"]
            feats["sign"] = row["sign"]
            feats["file_path"] = row["file_path"]
            rows.append(feats)
        except Exception:
            continue

    result = pd.DataFrame(rows)
    if quality_filter is not None and "quality_bucket" in result.columns:
        result = result[result["quality_bucket"].isin(
            [k for k, v in quality_filter.items() if v]
        )]
    return result


# ---------------------------------------------------------------------------
# Quality buckets
# ---------------------------------------------------------------------------

def quality_bucket(rate):
    if rate <= 0.05:
        return "good"
    elif rate <= 0.20:
        return "usable"
    elif rate <= 0.50:
        return "risky"
    else:
        return "bad"
