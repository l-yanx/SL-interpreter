#!/usr/bin/env python3
"""CLI entry point: single video → S5 model inference → JSON result.

Usage:
    python3 inference/infer_s5_video.py --video path/to/video.mp4 --device cpu --top-k 5
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure repo root is on sys.path for `inference` package imports
_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from inference.video_pipeline import process_video_for_s5
from inference.s5_predictor import S5Predictor


def main():
    parser = argparse.ArgumentParser(
        description="Run S5 model inference on a single sign language video."
    )
    parser.add_argument("--video", required=True, type=str, help="Path to input video file")
    parser.add_argument(
        "--checkpoint", type=str,
        default="isolated_word_recognition/checkpoints/S5_channel_attn_grl_best.pth",
        help="Path to S5 checkpoint",
    )
    parser.add_argument(
        "--config", type=str,
        default="isolated_word_recognition/configs/s5_channel_attn_grl.yaml",
        help="Path to S5 config YAML",
    )
    parser.add_argument(
        "--work-dir", type=str, default="outputs/step1_inference",
        help="Working directory for intermediate outputs",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        choices=["cpu", "cuda"],
        help="Inference device",
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Number of top predictions to return",
    )
    parser.add_argument(
        "--keep-intermediate", action="store_true",
        help="Keep intermediate raw .npz files",
    )
    args = parser.parse_args()

    # --- Step 1: Validate inputs ---
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: video not found: {args.video}", file=sys.stderr)
        return 1

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1

    # --- Step 2: Video → processed .npz ---
    print(f"[1/2] Processing video: {video_path}", file=sys.stderr)
    try:
        pipeline_out = process_video_for_s5(
            video_path=video_path,
            work_dir=args.work_dir,
            keep_intermediate=args.keep_intermediate,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except RuntimeError as e:
        msg = str(e)
        if "MediaPipe" in msg or "zero landmarks" in msg:
            print(f"Error: MediaPipe failed to produce landmarks: {msg}", file=sys.stderr)
        elif "shape" in msg:
            print(f"Error: processed sequence shape is not (64, 124, 3): {msg}", file=sys.stderr)
        else:
            print(f"Error: {msg}", file=sys.stderr)
        return 1

    # --- Step 3: S5 inference ---
    print(f"[2/2] Running S5 inference on: {pipeline_out.processed_npz}", file=sys.stderr)
    try:
        predictor = S5Predictor(
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            device=args.device,
        )
        prediction = predictor.predict_npz(pipeline_out.processed_npz, top_k=args.top_k)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # --- Step 4: Build result JSON ---
    result = {
        "video_path": str(video_path.resolve()),
        "model": "S5_channel_attn_grl",
        "checkpoint": str(checkpoint_path.resolve()),
        "predicted_class": prediction.predicted_class,
        "confidence": prediction.confidence,
        "top_k": prediction.top_k,
        "quality": pipeline_out.quality,
        "intermediate": {
            "raw_npz": str(pipeline_out.raw_npz)
            if args.keep_intermediate else "(cleaned)",
            "processed_npz": str(pipeline_out.processed_npz),
        },
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
