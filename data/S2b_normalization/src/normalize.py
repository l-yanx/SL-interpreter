"""Core geometry / spatial normalization module for S2b task.

Provides Robust Shoulder Anchor Normalization: estimates stable ref_center
and ref_width from non-outlier shoulder frames, then applies uniform
translation and scale normalization to all frames.
"""

import numpy as np
from pathlib import Path

# Canonical landmark indices in the 124-point order
LEFT_SHOULDER_IDX = 42
RIGHT_SHOULDER_IDX = 43
LEFT_ELBOW_IDX = 44
RIGHT_ELBOW_IDX = 45
LEFT_WRIST_IDX = 46
RIGHT_WRIST_IDX = 47


# ---------------------------------------------------------------------------
# S2a input integrity check
# ---------------------------------------------------------------------------

def check_s2a_input_integrity(s2a_train_csv, s2a_processed_dir, target_len=64):
    """Validate S2a processed data before starting normalization.

    Checks:
      1. train.csv row count matches .npz file count
      2. Each .npz contains required arrays with correct shapes
      3. valid_mask == observed_support_mask | gap_interpolated_mask
      4. No NaN / Inf in sequence
      5. valid_mask == 0 positions have sequence == [0, 0, 0]

    Returns:
        errors: list of error strings (empty if all checks pass)
        train_df: pandas DataFrame
    """
    import pandas as pd

    errors = []
    train_df = pd.read_csv(s2a_train_csv)
    processed_dir = Path(s2a_processed_dir)
    seq_dir = processed_dir / "sequences"

    # Check 1: row count vs .npz count
    npz_files = sorted(seq_dir.glob("*/*.npz"))
    if len(train_df) != len(npz_files):
        errors.append(
            f"train.csv has {len(train_df)} rows but found {len(npz_files)} .npz files"
        )

    # Check 2-5: validate each .npz
    for i, (_, row) in enumerate(train_df.iterrows()):
        participant_id = str(int(row["participant_id"]))
        sequence_id = str(int(row["sequence_id"]))
        npz_path = seq_dir / participant_id / f"{sequence_id}.npz"

        if not npz_path.exists():
            errors.append(f"[{i}] Missing .npz: {npz_path}")
            continue

        try:
            data = np.load(npz_path)

            required = ["sequence", "valid_mask", "observed_support_mask",
                       "gap_interpolated_mask"]
            for key in required:
                if key not in data:
                    errors.append(f"[{i}] {npz_path}: missing key '{key}'")
                    break
            else:
                seq = data["sequence"]
                vmask = data["valid_mask"]
                obs = data["observed_support_mask"]
                gap = data["gap_interpolated_mask"]

                if seq.shape != (target_len, 124, 3):
                    errors.append(
                        f"[{i}] {npz_path}: sequence shape {seq.shape} != ({target_len}, 124, 3)"
                    )

                expected_mask_shape = (target_len, 124)
                if vmask.shape != expected_mask_shape:
                    errors.append(
                        f"[{i}] {npz_path}: valid_mask shape {vmask.shape} != {expected_mask_shape}"
                    )
                if obs.shape != expected_mask_shape:
                    errors.append(
                        f"[{i}] {npz_path}: observed_support_mask shape {obs.shape} != {expected_mask_shape}"
                    )
                if gap.shape != expected_mask_shape:
                    errors.append(
                        f"[{i}] {npz_path}: gap_interpolated_mask shape {gap.shape} != {expected_mask_shape}"
                    )

                # Check valid_mask == observed_support_mask | gap_interpolated_mask
                expected_mask = (obs.astype(bool) | gap.astype(bool)).astype(np.uint8)
                if not np.array_equal(vmask, expected_mask):
                    errors.append(
                        f"[{i}] {npz_path}: valid_mask != observed | gap_interpolated"
                    )

                # Check NaN / Inf
                if np.isnan(seq).any():
                    errors.append(f"[{i}] {npz_path}: sequence contains NaN")
                if np.isinf(seq).any():
                    errors.append(f"[{i}] {npz_path}: sequence contains Inf")

                # Check invalid positions are zero
                invalid_positions = vmask == 0
                if not np.allclose(seq[invalid_positions], 0.0):
                    errors.append(
                        f"[{i}] {npz_path}: valid_mask==0 positions are not all [0,0,0]"
                    )
        except Exception as e:
            errors.append(f"[{i}] {npz_path}: error loading: {e}")

        if len(errors) > 100:
            errors.append("... (truncated after 100 errors)")
            break

    return errors, train_df


# ---------------------------------------------------------------------------
# Robust outlier detection
# ---------------------------------------------------------------------------

def robust_outlier_mask_1d(x, threshold=3.5, eps=1e-6):
    """Return True for reliable values and False for outliers or invalid values."""
    x = np.asarray(x, dtype=np.float32)
    valid = np.isfinite(x)

    if valid.sum() < 3:
        return valid

    xv = x[valid]
    med = np.median(xv)
    mad = np.median(np.abs(xv - med))

    robust_z = np.full_like(x, np.inf, dtype=np.float32)
    robust_z[valid] = np.abs(x[valid] - med) / (1.4826 * mad + eps)

    keep = valid & (robust_z <= threshold)
    return keep


def robust_jump_mask(points, valid_mask=None, threshold=3.5, eps=1e-6):
    """Return True for frames without abnormal shoulder-center jumps.

    points: [T, 2]
    valid_mask: optional [T] bool
    """
    points = np.asarray(points, dtype=np.float32)
    T = points.shape[0]
    valid = np.isfinite(points).all(axis=1)
    if valid_mask is not None:
        valid = valid & np.asarray(valid_mask).astype(bool)

    if T <= 1:
        return valid

    jump = np.full(T, np.nan, dtype=np.float32)
    diff = points[1:] - points[:-1]
    adjacent_valid = valid[1:] & valid[:-1]
    jump_idx = np.where(adjacent_valid)[0] + 1
    jump[jump_idx] = np.linalg.norm(diff[adjacent_valid], axis=1)

    jump_keep = robust_outlier_mask_1d(jump, threshold=threshold, eps=eps)
    jump_keep[0] = valid[0]

    return valid & jump_keep


# ---------------------------------------------------------------------------
# Shoulder anchor estimation
# ---------------------------------------------------------------------------

def estimate_robust_shoulder_anchor(
    sequence,
    valid_mask,
    left_shoulder_idx=42,
    right_shoulder_idx=43,
    mad_threshold=3.5,
    eps=1e-6,
    min_kept_frames=3,
):
    """Estimate robust shoulder anchor (ref_center, ref_width) from sequence.

    sequence: [T, 124, 3]
    valid_mask: [T, 124], True/1 for valid coordinates

    Returns:
        ref_center: [2] or None
        ref_width: float or None
        keep_mask: [T] bool
        info: dict
    """
    seq = np.asarray(sequence, dtype=np.float32)
    valid = np.asarray(valid_mask).astype(bool)
    if seq.shape[:2] != valid.shape:
        raise ValueError(
            f"valid_mask shape {valid.shape} does not match sequence shape {seq.shape[:2]}"
        )

    LS = seq[:, left_shoulder_idx, :2]
    RS = seq[:, right_shoulder_idx, :2]
    shoulder_valid = valid[:, left_shoulder_idx] & valid[:, right_shoulder_idx]

    shoulder_center = (LS + RS) / 2.0
    shoulder_width = np.linalg.norm(LS - RS, axis=1)

    finite_keep = (
        shoulder_valid
        & np.isfinite(LS).all(axis=1)
        & np.isfinite(RS).all(axis=1)
        & np.isfinite(shoulder_width)
        & (shoulder_width > eps)
    )

    shoulder_width_for_outlier = np.where(finite_keep, shoulder_width, np.nan)
    shoulder_center_for_outlier = shoulder_center.copy()
    shoulder_center_for_outlier[~finite_keep] = np.nan

    width_keep = robust_outlier_mask_1d(
        shoulder_width_for_outlier, threshold=mad_threshold, eps=eps
    )
    center_x_keep = robust_outlier_mask_1d(
        shoulder_center_for_outlier[:, 0], threshold=mad_threshold, eps=eps
    )
    center_y_keep = robust_outlier_mask_1d(
        shoulder_center_for_outlier[:, 1], threshold=mad_threshold, eps=eps
    )
    jump_keep = robust_jump_mask(
        shoulder_center, valid_mask=finite_keep, threshold=mad_threshold, eps=eps
    )

    keep_mask = finite_keep & width_keep & center_x_keep & center_y_keep & jump_keep

    fallback_used = False
    fallback_reason = ""

    if keep_mask.sum() < min_kept_frames:
        fallback_used = True
        fallback_reason = "too_few_kept_frames_use_all_finite"
        keep_mask = finite_keep

    if keep_mask.sum() < 1:
        info = {
            "anchor_valid": False,
            "fallback_used": True,
            "fallback_reason": "no_valid_shoulder_frame",
            "num_frames": int(seq.shape[0]),
            "num_valid_shoulder_frames": int(shoulder_valid.sum()),
            "num_kept_shoulder_frames": int(keep_mask.sum()),
        }
        return None, None, keep_mask, info

    ref_center = np.median(shoulder_center[keep_mask], axis=0)
    ref_width = float(np.median(shoulder_width[keep_mask]))

    if not np.isfinite(ref_width) or ref_width <= eps:
        info = {
            "anchor_valid": False,
            "fallback_used": fallback_used,
            "fallback_reason": "invalid_ref_width",
            "num_frames": int(seq.shape[0]),
            "num_valid_shoulder_frames": int(shoulder_valid.sum()),
            "num_kept_shoulder_frames": int(keep_mask.sum()),
        }
        return None, None, keep_mask, info

    info = {
        "anchor_valid": True,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "num_frames": int(seq.shape[0]),
        "num_valid_shoulder_frames": int(shoulder_valid.sum()),
        "num_kept_shoulder_frames": int(keep_mask.sum()),
        "shoulder_outlier_ratio": float(
            1.0 - keep_mask.sum() / max(finite_keep.sum(), 1)
        ),
        "ref_center_x": float(ref_center[0]),
        "ref_center_y": float(ref_center[1]),
        "ref_width": float(ref_width),
        "scale_factor": float(1.0 / ref_width),
        "shoulder_width_median_kept": float(np.median(shoulder_width[keep_mask])),
        "shoulder_width_mean_kept": float(np.mean(shoulder_width[keep_mask])),
        "shoulder_width_std_kept": float(np.std(shoulder_width[keep_mask])),
    }

    return ref_center, ref_width, keep_mask, info


# ---------------------------------------------------------------------------
# Sequence normalization
# ---------------------------------------------------------------------------

def normalize_sequence_by_robust_shoulder(
    sequence,
    valid_mask,
    left_shoulder_idx=42,
    right_shoulder_idx=43,
    mad_threshold=3.5,
    eps=1e-6,
):
    """Apply Robust Shoulder Anchor Normalization to a single sequence.

    sequence: [T, 124, 3]
    valid_mask: [T, 124], True/1 for valid coordinates

    Returns:
        norm_sequence: [T, 124, 3]
        shoulder_keep_mask: [T] uint8
        info: dict
    """
    seq = np.asarray(sequence, dtype=np.float32)
    valid = np.asarray(valid_mask).astype(bool)
    norm_seq = seq.copy()

    if seq.shape[:2] != valid.shape:
        raise ValueError(
            f"valid_mask shape {valid.shape} does not match sequence shape {seq.shape[:2]}"
        )

    ref_center, ref_width, keep_mask, info = estimate_robust_shoulder_anchor(
        seq,
        valid,
        left_shoulder_idx=left_shoulder_idx,
        right_shoulder_idx=right_shoulder_idx,
        mad_threshold=mad_threshold,
        eps=eps,
    )

    if not info.get("anchor_valid", False):
        info["normalization_applied"] = False
        norm_seq[~valid] = 0.0
        return norm_seq, keep_mask.astype(np.uint8), info

    # Normalize valid points only
    xy = norm_seq[..., :2]
    z = norm_seq[..., 2]
    xy[valid] = (xy[valid] - ref_center[None, :]) / ref_width
    z[valid] = z[valid] / ref_width
    norm_seq[..., :2] = xy
    norm_seq[..., 2] = z
    norm_seq[~valid] = 0.0

    # Final safety
    has_nan_final = bool(np.isnan(norm_seq).any())
    has_inf_final = bool(np.isinf(norm_seq).any())

    norm_seq = np.nan_to_num(norm_seq, nan=0.0, posinf=0.0, neginf=0.0)
    norm_seq[~valid] = 0.0

    info["normalization_applied"] = True
    info["has_nan_before_final_fill"] = has_nan_final
    info["has_inf_before_final_fill"] = has_inf_final
    info["invalid_positions_zero_after_norm"] = bool(np.all(norm_seq[~valid] == 0.0))
    info["coord_min_after_norm"] = float(np.min(norm_seq))
    info["coord_max_after_norm"] = float(np.max(norm_seq))

    return norm_seq.astype(np.float32), keep_mask.astype(np.uint8), info


# ---------------------------------------------------------------------------
# Anchor estimation only (for N0 statistics, without applying normalization)
# ---------------------------------------------------------------------------

def estimate_shoulder_anchor_stats(
    sequence,
    valid_mask,
    left_shoulder_idx=42,
    right_shoulder_idx=43,
    mad_threshold=3.5,
    eps=1e-6,
):
    """Estimate shoulder anchor stats without applying normalization.

    Used for N0 (S2a-only) diagnostic statistics.
    """
    _, _, _, info = estimate_robust_shoulder_anchor(
        sequence,
        valid_mask,
        left_shoulder_idx=left_shoulder_idx,
        right_shoulder_idx=right_shoulder_idx,
        mad_threshold=mad_threshold,
        eps=eps,
    )
    return info
