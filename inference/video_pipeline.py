from __future__ import annotations

"""Pipeline: video → MediaPipe 124-point extraction → S2a temporal → S2b spatial → S5-ready .npz.

Reuses existing importable functions from S2a and S2b rather than duplicating logic.
"""

import sys
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Ensure S2a and S2b sources are on sys.path
_repo_root = Path(__file__).resolve().parent.parent
_s2a_src = str(_repo_root / "data" / "S2a_duration" / "src")
_s2b_src = str(_repo_root / "data" / "S2b_normalization" / "src")
for _p in (_s2a_src, _s2b_src):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from temporal_preprocess import preprocess_sequence_temporal  # noqa: E402
from normalize import normalize_sequence_by_robust_shoulder  # noqa: E402

from inference.mediapipe_extractor import extract_landmarks  # noqa: E402

# S2a config defaults (matching S2a_duration.yaml)
_S2A_DEFAULTS = {
    "target_len": 64,
    "empty_frame_threshold": 0.20,
    "max_interp_gap": 5,
    "min_hand_valid_ratio": 0.30,
    "motion_threshold_ratio": 0.15,
    "motion_margin": 3,
}


@dataclass
class PipelineOutput:
    raw_npz: Path
    processed_npz: Path
    quality: dict


def process_video_for_s5(
    video_path: str | Path,
    work_dir: str | Path,
    keep_intermediate: bool = False,
) -> PipelineOutput:
    """Convert one video into one S5-compatible processed .npz.

    Pipeline: MediaPipe extraction → S2a temporal → S2b spatial normalization.

    Args:
        video_path: Path to input video.
        work_dir: Working directory for intermediate outputs.
        keep_intermediate: If True, keep raw .npz even on success.

    Returns:
        PipelineOutput with paths to raw and processed .npz, plus quality dict.
    """
    video_path = Path(video_path)
    work_dir = Path(work_dir)
    video_name = video_path.stem
    video_work_dir = work_dir / video_name
    video_work_dir.mkdir(parents=True, exist_ok=True)

    # --- Step 1: MediaPipe extraction ---
    seq_raw, meta = extract_landmarks(video_path)  # [L, 124, 3]
    if seq_raw.shape[0] == 0:
        raise RuntimeError("MediaPipe produced zero landmarks")

    # Save raw
    raw_npz = video_work_dir / "raw.npz"
    _save_raw_npz(raw_npz, seq_raw, meta)

    # --- Step 2: S2a temporal preprocessing ---
    seq_temp, vmask, obs_mask, gap_mask, quality_info = preprocess_sequence_temporal(
        seq_raw,
        target_len=_S2A_DEFAULTS["target_len"],
        empty_frame_threshold=_S2A_DEFAULTS["empty_frame_threshold"],
        max_interp_gap=_S2A_DEFAULTS["max_interp_gap"],
        min_hand_valid_ratio=_S2A_DEFAULTS["min_hand_valid_ratio"],
        motion_threshold_ratio=_S2A_DEFAULTS["motion_threshold_ratio"],
        motion_margin=_S2A_DEFAULTS["motion_margin"],
    )

    if seq_temp.shape[:2] != (64, 124):
        raise RuntimeError(
            f"After temporal preprocessing, expected shape (64,124,3), got {seq_temp.shape}"
        )

    # --- Step 3: S2b spatial normalization ---
    seq_norm, shoulder_keep_mask, norm_info = normalize_sequence_by_robust_shoulder(
        seq_temp, vmask,
    )

    # --- Step 4: Save processed .npz ---
    processed_npz = video_work_dir / "processed.npz"
    np.savez_compressed(
        processed_npz,
        sequence=seq_norm.astype(np.float32),
        valid_mask=vmask.astype(np.uint8),
        observed_support_mask=obs_mask.astype(np.uint8),
        gap_interpolated_mask=gap_mask.astype(np.uint8),
        shoulder_keep_mask=shoulder_keep_mask.astype(np.uint8),
    )

    # --- Step 5: Build quality dict ---
    quality = {
        "num_frames_raw": quality_info["num_frames_raw"],
        "num_frames_after_preprocess": _S2A_DEFAULTS["target_len"],
        "pose_valid_ratio": meta.get("pose_valid_ratio", quality_info.get("pose_valid_ratio", 0)),
        "left_hand_valid_ratio": meta.get("left_hand_valid_ratio", quality_info.get("left_hand_valid_ratio", 0)),
        "right_hand_valid_ratio": meta.get("right_hand_valid_ratio", quality_info.get("right_hand_valid_ratio", 0)),
        "face_valid_ratio": meta.get("face_valid_ratio", 0),
        "low_quality": quality_info.get("low_quality", False),
        "low_quality_reason": quality_info.get("low_quality_reason", []),
        "anchor_valid": norm_info.get("anchor_valid", False),
        "normalization_applied": norm_info.get("normalization_applied", False),
    }

    # Cleanup raw if not keeping intermediate
    if not keep_intermediate:
        raw_npz.unlink(missing_ok=True)

    return PipelineOutput(raw_npz=raw_npz, processed_npz=processed_npz, quality=quality)


def _save_raw_npz(path: Path, seq: np.ndarray, meta: dict) -> None:
    """Save raw MediaPipe extraction to .npz."""
    observed = np.isfinite(seq).all(axis=2)
    np.savez_compressed(
        path,
        sequence_raw=seq.astype(np.float32),
        observed_mask_raw=observed,
        num_frames=np.array(meta.get("num_frames", seq.shape[0])),
        fps=np.array(meta.get("fps", 0.0)),
        width=np.array(meta.get("width", 0)),
        height=np.array(meta.get("height", 0)),
    )
