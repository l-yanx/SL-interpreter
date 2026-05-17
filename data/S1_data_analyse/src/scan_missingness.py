"""Scan all parquet files and produce missingness reports.

Outputs:
  tables/missingness_report.csv     - per-sample missingness
  tables/missingness_by_gloss.csv   - aggregated by gloss
  tables/missingness_by_signer.csv  - aggregated by signer
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import (
    SELECTED_SIGNS, TRAIN_CSV, S1_ROOT, EXPECTED_LANDMARKS,
    LANDMARK_GROUPS, load_parquet,
)


def quality_bucket(rate):
    if rate <= 0.05:
        return "good"
    elif rate <= 0.20:
        return "usable"
    elif rate <= 0.50:
        return "risky"
    else:
        return "bad"


def scan_sample(file_path):
    """Scan a single parquet file and return missingness statistics."""
    df = load_parquet(file_path)

    num_frames = df["frame"].nunique()
    expected_points = EXPECTED_LANDMARKS
    total_expected = num_frames * expected_points * 3  # x, y, z per point

    # Count finite values across x/y/z
    finite_count = df["coord_finite"].sum()
    total_values = len(df) * 3
    missing_count = total_values - (df["x_finite"].sum() + df["y_finite"].sum() + df["z_finite"].sum())

    # Per-type missing rates
    per_type = {}
    for typ in ["left_hand", "right_hand", "pose", "face"]:
        sub = df[df["type"] == typ]
        if len(sub) > 0:
            missing = (~sub["coord_finite"]).sum()
            total = len(sub)
            per_type[f"{typ}_missing_rate"] = missing / total if total > 0 else 0.0
        else:
            per_type[f"{typ}_missing_rate"] = 1.0

    # Coordinate NaN count
    coord_nan = df[["x", "y", "z"]].isna().sum().sum()
    coord_inf = np.isinf(df[["x", "y", "z"]].values).sum()
    coordinate_nan_count = int(coord_nan + coord_inf)

    # Structural missing: check expected rows per frame
    actual_per_frame = df.groupby("frame").size()
    expected_per_frame = expected_points
    structural_missing = 0
    frames_with_issues = 0
    for f in df["frame"].unique():
        actual = actual_per_frame.get(f, 0)
        if actual < expected_per_frame:
            structural_missing += expected_per_frame - actual
            frames_with_issues += 1

    # Full missing frames (frames where all landmarks have issues)
    frame_validity = df.groupby("frame")["coord_finite"].mean()
    full_missing_frames = int((frame_validity < 0.5).sum())

    # Max consecutive missing frames
    frame_valid_ratio = df.groupby("frame")["coord_finite"].mean()
    frame_ok = (frame_valid_ratio >= 0.5).astype(int)
    max_consecutive = 0
    current = 0
    for ok in frame_ok:
        if ok == 0:
            current += 1
            max_consecutive = max(max_consecutive, current)
        else:
            current = 0

    # Overall rates
    missing_value_rate = missing_count / total_values if total_values > 0 else 1.0
    valid_landmark_rate = 1.0 - missing_value_rate

    finite_value_count = df["x_finite"].sum() + df["y_finite"].sum() + df["z_finite"].sum()

    return {
        "num_frames": num_frames,
        "expected_points_per_frame": expected_points,
        "total_expected_values": total_expected,
        "finite_value_count": int(finite_value_count),
        "missing_value_count": int(missing_count),
        "missing_value_rate": round(missing_value_rate, 6),
        "valid_landmark_rate": round(valid_landmark_rate, 6),
        "full_missing_frame_count": full_missing_frames,
        "max_consecutive_missing_frames": max_consecutive,
        "left_hand_missing_rate": round(per_type.get("left_hand_missing_rate", 1.0), 6),
        "right_hand_missing_rate": round(per_type.get("right_hand_missing_rate", 1.0), 6),
        "pose_missing_rate": round(per_type.get("pose_missing_rate", 1.0), 6),
        "face_missing_rate": round(per_type.get("face_missing_rate", 1.0), 6),
        "structural_missing_row_count": int(structural_missing),
        "coordinate_nan_count": int(coordinate_nan_count),
        "quality_bucket": quality_bucket(missing_value_rate),
    }


def main():
    print("Loading metadata...")
    meta = pd.read_csv(TRAIN_CSV)
    meta["file_path"] = meta["path"].apply(lambda p: str(SELECTED_SIGNS / p))
    print(f"Total samples: {len(meta)}")

    results = []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Scanning files"):
        try:
            stats = scan_sample(row["file_path"])
            stats["path"] = row["path"]
            stats["participant_id"] = row["participant_id"]
            stats["sequence_id"] = row["sequence_id"]
            stats["sign"] = row["sign"]
            results.append(stats)
        except Exception as e:
            print(f"  ERROR scanning {row['path']}: {e}")

    report = pd.DataFrame(results)

    # Set column order
    col_order = [
        "path", "participant_id", "sequence_id", "sign",
        "num_frames", "expected_points_per_frame", "total_expected_values",
        "finite_value_count", "missing_value_count", "missing_value_rate",
        "valid_landmark_rate", "full_missing_frame_count",
        "max_consecutive_missing_frames",
        "left_hand_missing_rate", "right_hand_missing_rate",
        "pose_missing_rate", "face_missing_rate",
        "structural_missing_row_count", "coordinate_nan_count",
        "quality_bucket",
    ]
    report = report[col_order]

    tables_dir = S1_ROOT / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    out = tables_dir / "missingness_report.csv"
    report.to_csv(out, index=False)
    print(f"Saved: {out}  ({len(report)} samples)")

    # Summary
    print("\n=== Missingness Summary ===")
    print(f"Overall mean missing_value_rate: {report['missing_value_rate'].mean():.4f}")
    print(f"Overall median missing_value_rate: {report['missing_value_rate'].median():.4f}")
    print("\nQuality bucket distribution:")
    bucket_counts = report["quality_bucket"].value_counts()
    for b in ["good", "usable", "risky", "bad"]:
        cnt = bucket_counts.get(b, 0)
        print(f"  {b}: {cnt} ({cnt/len(report)*100:.1f}%)")

    print(f"\nPer-type mean missing rates:")
    for typ in ["left_hand", "right_hand", "pose", "face"]:
        col = f"{typ}_missing_rate"
        print(f"  {typ}: {report[col].mean():.4f}")

    # Aggregate by gloss
    gloss_agg = report.groupby("sign").agg(
        num_samples=("path", "count"),
        mean_missing_rate=("missing_value_rate", "mean"),
        median_missing_rate=("missing_value_rate", "median"),
        std_missing_rate=("missing_value_rate", "std"),
        good_count=("quality_bucket", lambda x: (x == "good").sum()),
        usable_count=("quality_bucket", lambda x: (x == "usable").sum()),
        risky_count=("quality_bucket", lambda x: (x == "risky").sum()),
        bad_count=("quality_bucket", lambda x: (x == "bad").sum()),
        mean_left_hand_missing=("left_hand_missing_rate", "mean"),
        mean_right_hand_missing=("right_hand_missing_rate", "mean"),
        mean_pose_missing=("pose_missing_rate", "mean"),
        mean_face_missing=("face_missing_rate", "mean"),
        mean_duration=("num_frames", "mean"),
    ).reset_index()
    gloss_agg.to_csv(tables_dir / "missingness_by_gloss.csv", index=False)
    print(f"\nSaved: missingness_by_gloss.csv")

    # Aggregate by signer
    signer_agg = report.groupby("participant_id").agg(
        num_samples=("path", "count"),
        mean_missing_rate=("missing_value_rate", "mean"),
        median_missing_rate=("missing_value_rate", "median"),
        std_missing_rate=("missing_value_rate", "std"),
        good_count=("quality_bucket", lambda x: (x == "good").sum()),
        usable_count=("quality_bucket", lambda x: (x == "usable").sum()),
        risky_count=("quality_bucket", lambda x: (x == "risky").sum()),
        bad_count=("quality_bucket", lambda x: (x == "bad").sum()),
        mean_left_hand_missing=("left_hand_missing_rate", "mean"),
        mean_right_hand_missing=("right_hand_missing_rate", "mean"),
        mean_pose_missing=("pose_missing_rate", "mean"),
        mean_face_missing=("face_missing_rate", "mean"),
        mean_duration=("num_frames", "mean"),
    ).reset_index()
    signer_agg.to_csv(tables_dir / "missingness_by_signer.csv", index=False)
    print(f"Saved: missingness_by_signer.csv")

    # Top-10 worst glosses
    print("\n=== Top-10 worst glosses by mean missing rate ===")
    top_worst = gloss_agg.nlargest(10, "mean_missing_rate")
    for _, r in top_worst.iterrows():
        print(f"  {r['sign']}: mean_missing={r['mean_missing_rate']:.4f}, "
              f"good={r['good_count']}, usable={r['usable_count']}, "
              f"risky={r['risky_count']}, bad={r['bad_count']}")

    # Top-10 worst signers
    print("\n=== Top-10 worst signers by mean missing rate ===")
    top_worst_signer = signer_agg.nlargest(10, "mean_missing_rate")
    for _, r in top_worst_signer.iterrows():
        print(f"  signer={r['participant_id']}: mean_missing={r['mean_missing_rate']:.4f}, "
              f"bad={r['bad_count']}")


if __name__ == "__main__":
    main()
