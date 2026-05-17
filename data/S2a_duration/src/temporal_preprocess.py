"""Core temporal preprocessing module for S2a duration task.

Provides the full pipeline: NaN check → empty-frame trim → gap interpolation →
motion-energy trim → temporal resample → final validation.
"""

import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Landmark schema — canonical 124-point order
# ---------------------------------------------------------------------------

FACE_LANDMARKS = sorted([
    0, 1, 2, 7, 13, 14, 17, 33, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88,
    91, 95, 98, 133, 144, 145, 146, 153, 154, 155, 157, 158, 159, 160, 161,
    163, 173, 178, 181, 185, 191, 246, 249, 263, 267, 269, 270, 291, 308, 310,
    311, 312, 314, 317, 318, 321, 324, 327, 362, 373, 374, 375, 380, 381, 382,
    384, 385, 386, 387, 388, 390, 398, 402, 405, 409, 415, 466,
])

LEFT_HAND_INDICES = list(range(21))
RIGHT_HAND_INDICES = list(range(21))
POSE_INDICES = [11, 12, 13, 14, 15, 16]

NUM_LANDMARKS = 124
NUM_COORDS = 3

# V-index ranges for each group in the assembled [T, 124, 3] array
V_LEFT_HAND = slice(0, 21)
V_RIGHT_HAND = slice(21, 42)
V_POSE = slice(42, 48)
V_FACE = slice(48, 124)

# Keypoint indices for motion energy: all hand + pose landmarks
MOTION_KEYPOINT_INDICES = list(range(0, 48))


# ---------------------------------------------------------------------------
# Sequence assembly
# ---------------------------------------------------------------------------

def assemble_sequence_from_parquet(df):
    """Build a [L, 124, 3] float32 array from raw parquet data.

    Canonical V order:
      0-20:  left_hand  landmark_index 0-20
      21-41: right_hand landmark_index 0-20
      42-47: pose       landmark_index 11,12,13,14,15,16
      48-123: face      selected indices, sorted ascending

    Returns:
        seq: [L, 124, 3] float32 (NaN where missing)
        observed_mask: [L, 124] bool
        frames: sorted frame indices
    """
    frames = sorted(df["frame"].unique())
    frame_to_idx = {int(frame): idx for idx, frame in enumerate(frames)}
    L = len(frames)
    seq = np.full((L, NUM_LANDMARKS, NUM_COORDS), np.nan, dtype=np.float32)
    observed_mask = np.zeros((L, NUM_LANDMARKS), dtype=bool)

    # Build lookup: {(frame, type, landmark_index): (x, y, z)}
    for _, row in df.iterrows():
        f = int(row["frame"])
        t = row["type"]
        li = row["landmark_index"]
        x, y, z = row["x"], row["y"], row["z"]
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
            v_idx = _landmark_to_v_index(t, li)
            if v_idx is not None:
                f_idx = frame_to_idx[f]
                seq[f_idx, v_idx, 0] = x
                seq[f_idx, v_idx, 1] = y
                seq[f_idx, v_idx, 2] = z
                observed_mask[f_idx, v_idx] = True

    return seq, observed_mask, frames


def _landmark_to_v_index(typ, landmark_index):
    """Map (type, landmark_index) to flat V index in [0, 123]."""
    if typ == "left_hand":
        if 0 <= landmark_index <= 20:
            return landmark_index
    elif typ == "right_hand":
        if 0 <= landmark_index <= 20:
            return 21 + landmark_index
    elif typ == "pose":
        try:
            return 42 + POSE_INDICES.index(landmark_index)
        except ValueError:
            return None
    elif typ == "face":
        try:
            return 48 + FACE_LANDMARKS.index(landmark_index)
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Valid ratio computation
# ---------------------------------------------------------------------------

def compute_valid_ratios(valid_mask):
    """Compute per-frame and per-group valid keypoint ratios.

    Args:
        valid_mask: [L, V] bool array

    Returns:
        dict with per-frame ratios and per-group ratios.
    """
    L = valid_mask.shape[0]
    total_per_frame = valid_mask.mean(axis=1)  # [L]

    left = valid_mask[:, V_LEFT_HAND].mean(axis=1)  # [L]
    right = valid_mask[:, V_RIGHT_HAND].mean(axis=1)
    pose = valid_mask[:, V_POSE].mean(axis=1)
    face = valid_mask[:, V_FACE].mean(axis=1)
    hand_either = np.maximum(left, right)  # [L]
    hand_both = np.minimum(left, right)  # [L]

    return {
        "valid_keypoint_ratio": total_per_frame,
        "left_hand_valid_ratio": left,
        "right_hand_valid_ratio": right,
        "pose_valid_ratio": pose,
        "face_valid_ratio": face,
        "either_hand_valid_ratio": hand_either,
        "both_hands_valid_ratio": hand_both,
    }


def _is_empty_frame(ratios, empty_frame_threshold, hand_empty_threshold):
    """Identify empty frames: overall valid ratio < threshold."""
    return ratios["valid_keypoint_ratio"] < empty_frame_threshold


def _is_hand_empty_frame(ratios, hand_empty_threshold):
    """Identify hand-empty frames: either hand valid ratio < threshold."""
    return ratios["either_hand_valid_ratio"] < hand_empty_threshold


# ---------------------------------------------------------------------------
# Empty frame trimming
# ---------------------------------------------------------------------------

def trim_empty_frames(seq, valid_mask, empty_frame_threshold=0.2):
    """Trim leading and trailing consecutive empty frames.

    An empty frame is defined as valid_keypoint_ratio < empty_frame_threshold.

    Returns:
        seq_trimmed: [L', V, C]
        valid_mask_trimmed: [L', V]
        trim_start: int (number of frames trimmed from front)
        trim_end: int (number of frames trimmed from back)
        stats: dict with empty frame counts
    """
    L = seq.shape[0]
    if L == 0:
        return seq, valid_mask, 0, 0, {"empty_frames_trimmed_front": 0, "empty_frames_trimmed_back": 0}

    ratios = compute_valid_ratios(valid_mask)
    is_empty = _is_empty_frame(ratios, empty_frame_threshold, empty_frame_threshold)

    # Find first non-empty frame
    non_empty = np.where(~is_empty)[0]
    if len(non_empty) == 0:
        return (seq[:0], valid_mask[:0], L, 0,
                {"empty_frames_trimmed_front": L, "empty_frames_trimmed_back": 0})

    start = non_empty[0]
    end = non_empty[-1] + 1

    return (seq[start:end], valid_mask[start:end], start, L - end,
            {"empty_frames_trimmed_front": start, "empty_frames_trimmed_back": L - end})


# ---------------------------------------------------------------------------
# Gap interpolation
# ---------------------------------------------------------------------------

def interpolate_gaps(seq, valid_mask, max_interp_gap=5):
    """Linearly interpolate short NaN gaps in the original timeline.

    Gaps ≤ max_interp_gap consecutive empty frames are filled via linear
    interpolation. Longer gaps are left as-is (NaN).

    IMPORTANT: This only marks gaps filled BEFORE temporal resampling.
    Temporal resampling itself is NOT considered interpolation for mask
    purposes — otherwise nearly every resampled point would be flagged.

    Returns:
        seq_filled: [L, V, C] with short gaps interpolated
        gap_interpolated_mask: [L, V] bool — points filled by gap interpolation only
    """
    L, V, C = seq.shape
    seq_filled = seq.copy()
    gap_interpolated_mask = np.zeros((L, V), dtype=bool)

    for v in range(V):
        for c in range(C):
            y = seq[:, v, c].copy()
            valid = np.isfinite(y)

            if valid.sum() <= 1:
                continue

            invalid_runs = _find_runs(~valid)
            for run_start, run_len in invalid_runs:
                if run_len == 0:
                    continue
                if run_len <= max_interp_gap:
                    prev_idx = run_start - 1
                    next_idx = run_start + run_len

                    if prev_idx >= 0 and next_idx < L and np.isfinite(y[prev_idx]) and np.isfinite(y[next_idx]):
                        y_prev = y[prev_idx]
                        y_next = y[next_idx]
                        for k in range(run_len):
                            frac = (k + 1) / (run_len + 1)
                            y[run_start + k] = y_prev + frac * (y_next - y_prev)
                        seq_filled[run_start:run_start + run_len, v, c] = y[run_start:run_start + run_len]

    # A point is gap-interpolated if it was entirely NaN before and is now finite
    for v in range(V):
        was_any_nan = ~np.isfinite(seq[:, v, :]).all(axis=1)
        is_all_finite = np.isfinite(seq_filled[:, v, :]).all(axis=1)
        gap_interpolated_mask[:, v] = was_any_nan & is_all_finite

    return seq_filled, gap_interpolated_mask


def _find_runs(mask):
    """Find consecutive runs of True values in a boolean array.

    Returns list of (start_index, length) tuples.
    """
    runs = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            start = i
            while i < n and mask[i]:
                i += 1
            runs.append((start, i - start))
        else:
            i += 1
    return runs


# ---------------------------------------------------------------------------
# Motion energy
# ---------------------------------------------------------------------------

def compute_motion_energy(seq, keypoint_indices=None):
    """Compute per-frame motion energy.

    Args:
        seq: [L, V, C] float32
        keypoint_indices: list of V indices to use. None = use all.

    Returns:
        energy: [L-1] float32 — frame-to-frame displacement magnitude
    """
    x = np.asarray(seq, dtype=np.float32)
    if keypoint_indices is not None:
        x = x[:, keypoint_indices, :]

    diff = x[1:] - x[:-1]
    energy = np.nanmean(np.sqrt(np.nansum(diff ** 2, axis=-1)), axis=-1)
    energy = np.nan_to_num(energy, nan=0.0, posinf=0.0, neginf=0.0)
    return energy.astype(np.float32)


def trim_by_motion(seq, valid_mask=None, keypoint_indices=None,
                   threshold_ratio=0.15, margin=3):
    """Trim leading/trailing low-motion regions.

    Returns:
        seq_trimmed: [L', V, C]
        valid_mask_trimmed: [L', V] (or None)
        start: int — frames trimmed from front
        end: int — first frame AFTER the trimmed region
        energy: [L-1] motion energy
    """
    L = seq.shape[0]
    if L <= 2:
        return seq, valid_mask, 0, L, np.zeros(max(L - 1, 0), dtype=np.float32)

    energy = compute_motion_energy(seq, keypoint_indices)
    if energy.max() <= 1e-8:
        return seq, valid_mask, 0, L, energy

    threshold = energy.max() * threshold_ratio
    active = np.where(energy > threshold)[0]

    if len(active) == 0:
        return seq, valid_mask, 0, L, energy

    start = max(0, int(active[0]) - margin)
    end = min(L, int(active[-1]) + 1 + margin)

    seq_trimmed = seq[start:end]
    vmask_trimmed = valid_mask[start:end] if valid_mask is not None else None
    return seq_trimmed, vmask_trimmed, start, end, energy


# ---------------------------------------------------------------------------
# Temporal resampling
# ---------------------------------------------------------------------------

def temporal_resample(seq, target_len=64):
    """Resample a sequence to a fixed number of frames via linear interpolation.

    Args:
        seq: [L, D] or [L, V, C] float32

    Returns:
        resampled: [target_len, ...] float32
    """
    seq = np.asarray(seq, dtype=np.float32)
    L = seq.shape[0]

    if L == target_len:
        return seq.copy()

    old_t = np.linspace(0, 1, L)
    new_t = np.linspace(0, 1, target_len)

    flat = seq.reshape(L, -1)
    out = np.zeros((target_len, flat.shape[1]), dtype=np.float32)

    for d in range(flat.shape[1]):
        y = flat[:, d]
        valid = ~np.isnan(y)

        if valid.sum() == 0:
            out[:, d] = np.nan
        elif valid.sum() == 1:
            out[:, d] = float(y[valid][0])
        else:
            out[:, d] = np.interp(new_t, old_t[valid], y[valid]).astype(np.float32)

    return out.reshape((target_len,) + seq.shape[1:])


def resample_mask(mask, target_len=64):
    """Resample a binary mask via nearest-neighbor (thresholded linear interp).

    Args:
        mask: [L, V] float or bool

    Returns:
        resampled: [target_len, V] bool
    """
    mask_f = np.asarray(mask, dtype=np.float32)
    L, V = mask_f.shape

    if L == target_len:
        return mask_f >= 0.5

    old_t = np.linspace(0, 1, L)
    new_t = np.linspace(0, 1, target_len)
    out = np.zeros((target_len, V), dtype=np.float32)

    for v in range(V):
        y = mask_f[:, v]
        if L == 1:
            out[:, v] = y[0]
        else:
            out[:, v] = np.interp(new_t, old_t, y)

    return out >= 0.5


# ---------------------------------------------------------------------------
# Post-resample validation
# ---------------------------------------------------------------------------

def check_nan_inf(seq):
    """Check for NaN and Inf values in the sequence."""
    has_nan = bool(np.isnan(seq).any())
    has_inf = bool(np.isinf(seq).any())
    return has_nan, has_inf


def fill_remaining_nan(seq, valid_mask):
    """Fill remaining NaN/Inf with 0 and mark those positions invalid.

    Returns:
        seq_filled: [T, V, C] with NaN/Inf replaced by 0
        valid_mask_updated: [T, V] with bad positions set to False
    """
    seq_filled = seq.copy()
    vmask = valid_mask.copy()

    # Any position where a coordinate is non-finite gets masked out
    bad = ~np.isfinite(seq_filled).all(axis=2)  # [T, V]
    vmask[bad] = False
    seq_filled = np.nan_to_num(seq_filled, nan=0.0, posinf=0.0, neginf=0.0)

    return seq_filled, vmask


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess_sequence_temporal(
    seq,
    target_len=64,
    keypoint_indices_for_motion=None,
    empty_frame_threshold=0.2,
    max_interp_gap=5,
    min_hand_valid_ratio=0.3,
    motion_threshold_ratio=0.15,
    motion_margin=3,
):
    """Full temporal preprocessing pipeline.

    Args:
        seq: [L, V, C] float32 raw keypoint sequence (NaN for missing)
        target_len: fixed output length
        keypoint_indices_for_motion: V indices for motion energy computation
        empty_frame_threshold: valid ratio below which a frame is "empty"
        max_interp_gap: max consecutive empty frames to interpolate
        min_hand_valid_ratio: threshold for low_quality flag (either_hand)
        motion_threshold_ratio: fraction of max energy for motion trim
        motion_margin: frames to keep beyond motion boundaries

    Returns:
        processed_seq: [target_len, V, C] float32, no NaN/Inf
        valid_mask: [target_len, V] bool — final usable points
        observed_support_mask: [target_len, V] bool — resampled positions
            backed by original detector observations (pre-resample observed
            points carried through resampling)
        gap_interpolated_mask: [target_len, V] bool — resampled positions
            that were filled by short-gap interpolation in the original
            timeline (NOT including temporal resampling itself)
        quality_info: dict
    """
    if keypoint_indices_for_motion is None:
        keypoint_indices_for_motion = MOTION_KEYPOINT_INDICES

    L_raw = seq.shape[0]
    quality_info = {
        "num_frames_raw": L_raw,
        "num_frames_after_empty_trim": L_raw,
        "num_frames_after_motion_trim": L_raw,
        "empty_frame_ratio_raw": 0.0,
        "empty_frame_ratio_after_resample": 0.0,
        "max_empty_run_raw": 0,
        "max_empty_run_after_resample": 0,
        "left_hand_valid_ratio": 0.0,
        "right_hand_valid_ratio": 0.0,
        "either_hand_valid_ratio": 0.0,
        "both_hands_valid_ratio": 0.0,
        "pose_valid_ratio": 0.0,
        "face_valid_ratio": 0.0,
        "has_nan_final": False,
        "has_inf_final": False,
        "low_quality": False,
        "low_quality_reason": [],
    }

    # Step 1: Compute initial observed mask and valid ratios
    observed_mask = np.isfinite(seq).all(axis=2)  # [L, V]

    # Step 2: Compute raw quality metrics
    ratios_raw = compute_valid_ratios(observed_mask)
    quality_info["empty_frame_ratio_raw"] = float(
        (_is_empty_frame(ratios_raw, empty_frame_threshold, empty_frame_threshold)).mean()
    )
    quality_info["left_hand_valid_ratio"] = float(ratios_raw["left_hand_valid_ratio"].mean())
    quality_info["right_hand_valid_ratio"] = float(ratios_raw["right_hand_valid_ratio"].mean())
    quality_info["either_hand_valid_ratio"] = float(ratios_raw["either_hand_valid_ratio"].mean())
    quality_info["both_hands_valid_ratio"] = float(ratios_raw["both_hands_valid_ratio"].mean())
    quality_info["pose_valid_ratio"] = float(ratios_raw["pose_valid_ratio"].mean())
    quality_info["face_valid_ratio"] = float(ratios_raw["face_valid_ratio"].mean())

    # Max empty run in raw
    is_empty_raw = _is_empty_frame(ratios_raw, empty_frame_threshold, empty_frame_threshold)
    empty_runs_raw = _find_runs(is_empty_raw)
    quality_info["max_empty_run_raw"] = max((r[1] for r in empty_runs_raw), default=0)

    # Step 3: Trim leading/trailing empty frames
    seq_t, valid_mask_t, trim_front, trim_back, _ = trim_empty_frames(
        seq, observed_mask, empty_frame_threshold
    )
    if seq_t.shape[0] == 0:
        quality_info["low_quality"] = True
        quality_info["low_quality_reason"].append("all_frames_empty")
        # Return zero-filled sequence
        processed_seq = np.zeros((target_len, seq.shape[1], seq.shape[2]), dtype=np.float32)
        valid_mask = np.zeros((target_len, seq.shape[1]), dtype=bool)
        observed_support_mask = np.zeros((target_len, seq.shape[1]), dtype=bool)
        gap_interpolated_mask = np.zeros((target_len, seq.shape[1]), dtype=bool)
        quality_info["has_nan_final"] = False
        quality_info["has_inf_final"] = False
        quality_info["num_frames_after_empty_trim"] = 0
        quality_info["num_frames_after_motion_trim"] = 0
        return processed_seq, valid_mask, observed_support_mask, gap_interpolated_mask, quality_info

    quality_info["num_frames_after_empty_trim"] = seq_t.shape[0]

    # Step 4: Interpolate short NaN gaps (original timeline, before resample)
    seq_i, gap_interpolated_mask = interpolate_gaps(seq_t, valid_mask_t, max_interp_gap)

    # valid_mask after gap filling: observed OR gap-interpolated
    valid_mask_i = valid_mask_t | gap_interpolated_mask

    # Step 5: Check hand valid ratio and mark low_quality
    ratios_i = compute_valid_ratios(valid_mask_i)
    either_hand = float(ratios_i["either_hand_valid_ratio"].mean())
    if either_hand < min_hand_valid_ratio:
        quality_info["low_quality"] = True
        quality_info["low_quality_reason"].append("hand_valid_ratio_below_threshold")

    # Step 6: Compute motion energy and trim
    seq_m, valid_mask_m, motion_start, motion_end, energy = trim_by_motion(
        seq_i, valid_mask_i, keypoint_indices_for_motion,
        motion_threshold_ratio, motion_margin
    )

    if seq_m.shape[0] == 0:
        seq_m = seq_i
        valid_mask_m = valid_mask_i
        motion_start = 0
        motion_end = seq_i.shape[0]

    quality_info["num_frames_after_motion_trim"] = seq_m.shape[0]
    quality_info["motion_energy_mean"] = float(energy.mean()) if len(energy) > 0 else 0.0
    quality_info["motion_energy_max"] = float(energy.max()) if len(energy) > 0 else 0.0
    quality_info["motion_trim_start"] = int(motion_start)
    quality_info["motion_trim_end"] = int(motion_end)

    # Also trim gap_interpolated_mask to match motion trim
    gap_interpolated_mask_m = gap_interpolated_mask[motion_start:motion_end] if gap_interpolated_mask.shape[0] > 0 else gap_interpolated_mask

    # Step 7: Temporal resample — coordinates and all masks
    seq_r = temporal_resample(seq_m, target_len)
    valid_mask_r = resample_mask(valid_mask_m, target_len)
    # observed_support_mask: resampled positions backed by original detector observations
    observed_support_mask = resample_mask(valid_mask_t[motion_start:motion_end], target_len)
    # gap_interpolated_mask in the resampled space (gap-fill only, NOT resampling itself)
    gap_interpolated_mask_r = resample_mask(gap_interpolated_mask_m, target_len)

    # Fill remaining NaN/Inf, then zero out mask=0 positions
    seq_final, valid_mask_final = fill_remaining_nan(seq_r, valid_mask_r)
    seq_final[~valid_mask_final] = 0.0

    # Re-check after fill (should always be clean)
    has_nan_final, has_inf_final = check_nan_inf(seq_final)
    quality_info["has_nan_final"] = has_nan_final
    quality_info["has_inf_final"] = has_inf_final

    # Post-resample empty frame ratio
    ratios_final = compute_valid_ratios(valid_mask_final)
    is_empty_final = _is_empty_frame(ratios_final, empty_frame_threshold, empty_frame_threshold)
    quality_info["empty_frame_ratio_after_resample"] = float(is_empty_final.mean())

    # Max empty run after resample
    empty_runs_final = _find_runs(is_empty_final)
    quality_info["max_empty_run_after_resample"] = max((r[1] for r in empty_runs_final), default=0)

    if quality_info["max_empty_run_after_resample"] > max_interp_gap:
        quality_info["low_quality"] = True
        quality_info["low_quality_reason"].append("empty_frames_after_resample")

    # Coordinate range
    quality_info["coord_min"] = float(seq_final[valid_mask_final].min()) if valid_mask_final.any() else 0.0
    quality_info["coord_max"] = float(seq_final[valid_mask_final].max()) if valid_mask_final.any() else 0.0

    return seq_final, valid_mask_final, observed_support_mask, gap_interpolated_mask_r, quality_info
