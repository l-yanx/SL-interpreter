from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp


def draw_skeleton_video(input_video: Path, output_video: Path, summary_path: Path) -> None:
    if not input_video.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {output_video}")

    drawing = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles
    holistic = mp.solutions.holistic

    detected = {
        "pose_frames": 0,
        "face_frames": 0,
        "left_hand_frames": 0,
        "right_hand_frames": 0,
    }
    processed = 0

    with holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as model:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = model.process(rgb)
            rgb.flags.writeable = True

            annotated = frame.copy()

            if results.face_landmarks:
                detected["face_frames"] += 1
                drawing.draw_landmarks(
                    annotated,
                    results.face_landmarks,
                    holistic.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=styles.get_default_face_mesh_contours_style(),
                )

            if results.pose_landmarks:
                detected["pose_frames"] += 1
                drawing.draw_landmarks(
                    annotated,
                    results.pose_landmarks,
                    holistic.POSE_CONNECTIONS,
                    landmark_drawing_spec=styles.get_default_pose_landmarks_style(),
                )

            if results.left_hand_landmarks:
                detected["left_hand_frames"] += 1
                drawing.draw_landmarks(
                    annotated,
                    results.left_hand_landmarks,
                    holistic.HAND_CONNECTIONS,
                    landmark_drawing_spec=styles.get_default_hand_landmarks_style(),
                    connection_drawing_spec=styles.get_default_hand_connections_style(),
                )

            if results.right_hand_landmarks:
                detected["right_hand_frames"] += 1
                drawing.draw_landmarks(
                    annotated,
                    results.right_hand_landmarks,
                    holistic.HAND_CONNECTIONS,
                    landmark_drawing_spec=styles.get_default_hand_landmarks_style(),
                    connection_drawing_spec=styles.get_default_hand_connections_style(),
                )

            writer.write(annotated)
            processed += 1

    cap.release()
    writer.release()

    summary = {
        "input_video": str(input_video),
        "output_video": str(output_video),
        "fps": fps,
        "width": width,
        "height": height,
        "source_frame_count": frame_count,
        "processed_frame_count": processed,
        **detected,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/hello.mp4"))
    parser.add_argument("--output", type=Path, default=Path("data/hello/hello_mediapipe_skeleton.mp4"))
    parser.add_argument("--summary", type=Path, default=Path("data/hello/mediapipe_summary.json"))
    args = parser.parse_args()

    draw_skeleton_video(args.input, args.output, args.summary)
    print(args.output)
    print(args.summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
