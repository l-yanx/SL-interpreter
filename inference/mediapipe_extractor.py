from __future__ import annotations

"""Extract 124-point MediaPipe Holistic landmarks from video.

Produces raw [L, 124, 3] sequences in the canonical S2a 124-point schema:
  0-20:  left_hand   (21)
  21-41: right_hand  (21)
  42-47: pose        (6: shoulders, elbows, wrists)
  48-123: face       (76 selected face-mesh indices)

Missing landmarks are left as NaN.
"""

import sys
import os
from pathlib import Path
from typing import Optional

import numpy as np
import cv2

# Re-use the canonical 124-point constants from S2a
_s2a_src = os.path.join(os.path.dirname(__file__), "..", "data", "S2a_duration", "src")
if _s2a_src not in sys.path:
    sys.path.insert(0, _s2a_src)

from temporal_preprocess import (  # noqa: E402
    FACE_LANDMARKS,
    POSE_INDICES,
    LEFT_HAND_INDICES,
    RIGHT_HAND_INDICES,
    NUM_LANDMARKS,
    NUM_COORDS,
    V_LEFT_HAND,
    V_RIGHT_HAND,
    V_POSE,
    V_FACE,
)

_ALL_FACE_INDICES = FACE_LANDMARKS  # 76 selected face mesh indices, sorted
_ALL_POSE_INDICES = POSE_INDICES    # [11, 12, 13, 14, 15, 16]


def extract_landmarks(video_path: str | Path) -> tuple[np.ndarray, dict]:
    """Extract 124-point landmarks from a single video using MediaPipe Holistic.

    Args:
        video_path: Path to input video file.

    Returns:
        sequence: [L, 124, 3] float32, NaN where landmarks are missing.
        meta: dict with keys: num_frames, fps, width, height, pose_valid_ratio,
              left_hand_valid_ratio, right_hand_valid_ratio, face_valid_ratio.
    """
    import mediapipe as mp

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=False,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frames_data: list[np.ndarray] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        landmarks_124 = _build_landmark_array(results)
        frames_data.append(landmarks_124)

    cap.release()
    holistic.close()

    if not frames_data:
        raise RuntimeError(f"No frames extracted from video: {video_path}")

    seq = np.stack(frames_data, axis=0).astype(np.float32)  # [L, 124, 3]

    meta = _compute_quality_meta(seq, fps, width, height)

    return seq, meta


def _build_landmark_array(results) -> np.ndarray:
    """Build a [124, 3] array from one frame's MediaPipe results.

    Missing landmarks are left as NaN.
    """
    arr = np.full((NUM_LANDMARKS, NUM_COORDS), np.nan, dtype=np.float32)

    # Left hand: indices 0-20
    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            if i < 21:
                arr[i, 0] = lm.x
                arr[i, 1] = lm.y
                arr[i, 2] = lm.z

    # Right hand: indices 21-41
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            if i < 21:
                arr[21 + i, 0] = lm.x
                arr[21 + i, 1] = lm.y
                arr[21 + i, 2] = lm.z

    # Pose: indices 42-47
    if results.pose_landmarks:
        for vi, pi in enumerate(POSE_INDICES):
            lm = results.pose_landmarks.landmark[pi]
            arr[42 + vi, 0] = lm.x
            arr[42 + vi, 1] = lm.y
            arr[42 + vi, 2] = lm.z

    # Face: indices 48-123
    if results.face_landmarks:
        for vi, fi in enumerate(FACE_LANDMARKS):
            lm = results.face_landmarks.landmark[fi]
            arr[48 + vi, 0] = lm.x
            arr[48 + vi, 1] = lm.y
            arr[48 + vi, 2] = lm.z

    return arr


def _compute_quality_meta(seq: np.ndarray, fps: float, width: int, height: int) -> dict:
    """Compute per-group valid ratios and video metadata."""
    observed = np.isfinite(seq).all(axis=2)  # [L, 124]

    L = seq.shape[0]
    pose_valid = float(observed[:, V_POSE].mean()) if L > 0 else 0.0
    left_hand_valid = float(observed[:, V_LEFT_HAND].mean()) if L > 0 else 0.0
    right_hand_valid = float(observed[:, V_RIGHT_HAND].mean()) if L > 0 else 0.0
    face_valid = float(observed[:, V_FACE].mean()) if L > 0 else 0.0

    return {
        "num_frames": L,
        "fps": fps,
        "width": width,
        "height": height,
        "pose_valid_ratio": round(pose_valid, 4),
        "left_hand_valid_ratio": round(left_hand_valid, 4),
        "right_hand_valid_ratio": round(right_hand_valid, 4),
        "face_valid_ratio": round(face_valid, 4),
    }
