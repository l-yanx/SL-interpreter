"""Batch preprocessing pipeline for S2a duration task.

Processes all samples from selected-signs through the temporal preprocessing
pipeline and outputs processed .npz files plus quality reports.
"""

import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import argparse
import time
import logging
import json
from multiprocessing import Pool, cpu_count

sys.path.insert(0, str(Path(__file__).resolve().parent))
from temporal_preprocess import (
    assemble_sequence_from_parquet,
    preprocess_sequence_temporal,
    MOTION_KEYPOINT_INDICES,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_ROOT = Path(__file__).resolve().parent.parent.parent  # data/
SELECTED_SIGNS = DATA_ROOT / "selected-signs"
TRAIN_CSV = SELECTED_SIGNS / "train.csv"
S2A_ROOT = Path(__file__).resolve().parent.parent  # S2a_duration/


# ---------------------------------------------------------------------------
# Multiprocessing worker
# ---------------------------------------------------------------------------

def _process_one(args_tuple):
    """Worker function for multiprocessing pool.

    Args:
        args_tuple: (file_path, participant_id, sequence_id, cfg_dict, processed_dir_str)

    Returns:
        (participant_id, sequence_id, quality_info, error_msg)
    """
    file_path, participant_id, sequence_id, cfg_dict, processed_dir_str = args_tuple
    try:
        # Re-import inside worker (needed for spawned processes)
        from temporal_preprocess import (
            assemble_sequence_from_parquet,
            preprocess_sequence_temporal,
            MOTION_KEYPOINT_INDICES,
        )

        df = pd.read_parquet(file_path)
        seq, _, _ = assemble_sequence_from_parquet(df)

        processed_seq, valid_mask, observed_support_mask, gap_interp_mask, quality_info = \
            preprocess_sequence_temporal(
                seq,
                target_len=cfg_dict["sequence"]["target_len"],
                keypoint_indices_for_motion=MOTION_KEYPOINT_INDICES,
                empty_frame_threshold=cfg_dict["empty_frame"]["threshold"],
                max_interp_gap=cfg_dict["interpolation"]["max_interp_gap"],
                min_hand_valid_ratio=cfg_dict["quality"]["min_hand_valid_ratio"],
                motion_threshold_ratio=cfg_dict["motion_energy"]["threshold_ratio"],
                motion_margin=cfg_dict["motion_energy"]["margin"],
            )

        # Save to disk
        processed_dir = Path(processed_dir_str)
        sample_dir = processed_dir / "sequences" / str(participant_id)
        sample_dir.mkdir(parents=True, exist_ok=True)
        out_path = sample_dir / f"{sequence_id}.npz"
        np.savez_compressed(
            out_path,
            sequence=processed_seq.astype(np.float32),
            valid_mask=valid_mask.astype(np.uint8),
            observed_support_mask=observed_support_mask.astype(np.uint8),
            gap_interpolated_mask=gap_interp_mask.astype(np.uint8),
        )

        return (participant_id, sequence_id, quality_info, None)
    except Exception as e:
        return (participant_id, sequence_id, {
            "num_frames_raw": 0,
            "num_frames_after_empty_trim": 0,
            "num_frames_after_motion_trim": 0,
            "empty_frame_ratio_raw": 1.0,
            "empty_frame_ratio_after_resample": 1.0,
            "max_empty_run_raw": 0,
            "max_empty_run_after_resample": 0,
            "left_hand_valid_ratio": 0.0,
            "right_hand_valid_ratio": 0.0,
            "either_hand_valid_ratio": 0.0,
            "both_hands_valid_ratio": 0.0,
            "pose_valid_ratio": 0.0,
            "face_valid_ratio": 0.0,
            "motion_energy_mean": 0.0,
            "motion_energy_max": 0.0,
            "motion_trim_start": 0,
            "motion_trim_end": 0,
            "coord_min": 0.0,
            "coord_max": 0.0,
            "has_nan_final": True,
            "has_inf_final": True,
            "low_quality": True,
            "low_quality_reason": [f"processing_error: {e}"],
        }, str(e))


def load_config(config_path=None):
    """Load YAML configuration."""
    if config_path is None:
        config_path = S2A_ROOT / "configs" / "S2a_duration.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_parquet(file_path):
    """Load a single parquet file."""
    return pd.read_parquet(file_path)


def process_sample(file_path, cfg):
    """Process a single sample through the full temporal pipeline.

    Returns:
        processed_seq: [target_len, 124, 3] float32
        valid_mask: [target_len, 124] bool
        observed_support_mask: [target_len, 124] bool
        gap_interpolated_mask: [target_len, 124] bool
        quality_info: dict
    """
    seq_cfg = cfg["sequence"]
    empty_cfg = cfg["empty_frame"]
    interp_cfg = cfg["interpolation"]
    motion_cfg = cfg["motion_energy"]
    quality_cfg = cfg["quality"]

    df = load_parquet(file_path)
    seq, _, _ = assemble_sequence_from_parquet(df)

    return preprocess_sequence_temporal(
        seq,
        target_len=seq_cfg["target_len"],
        keypoint_indices_for_motion=MOTION_KEYPOINT_INDICES,
        empty_frame_threshold=empty_cfg["threshold"],
        max_interp_gap=interp_cfg["max_interp_gap"],
        min_hand_valid_ratio=quality_cfg["min_hand_valid_ratio"],
        motion_threshold_ratio=motion_cfg["threshold_ratio"],
        motion_margin=motion_cfg["margin"],
    )

def build_quality_report(metadata_df, all_quality_infos, cfg):
    """Build the quality report DataFrame."""
    seq_cfg = cfg["sequence"]
    rows = []

    for (_, meta_row), qinfo in zip(metadata_df.iterrows(), all_quality_infos):
        row = {
            "sequence_id": meta_row["sequence_id"],
            "gloss": meta_row["sign"],
            "signer": meta_row["participant_id"],
            "file_path": meta_row["path"],
            "target_len": seq_cfg["target_len"],
            **{k: qinfo.get(k, None) for k in [
                "num_frames_raw",
                "num_frames_after_empty_trim",
                "num_frames_after_motion_trim",
                "empty_frame_ratio_raw",
                "empty_frame_ratio_after_resample",
                "max_empty_run_raw",
                "max_empty_run_after_resample",
                "left_hand_valid_ratio",
                "right_hand_valid_ratio",
                "either_hand_valid_ratio",
                "both_hands_valid_ratio",
                "pose_valid_ratio",
                "motion_energy_mean",
                "motion_energy_max",
                "motion_trim_start",
                "motion_trim_end",
                "coord_min",
                "coord_max",
                "has_nan_final",
                "has_inf_final",
                "low_quality",
            ]},
        }
        # Convert list to JSON string
        row["low_quality_reason"] = json.dumps(qinfo.get("low_quality_reason", []))
        # Add face_valid_ratio from raw stats (computed during preprocessing)
        row["face_valid_ratio"] = qinfo.get("face_valid_ratio", 0.0)
        rows.append(row)

    report = pd.DataFrame(rows)

    # Column order
    col_order = [
        "sequence_id", "gloss", "signer", "file_path",
        "num_frames_raw", "num_frames_after_empty_trim", "num_frames_after_motion_trim",
        "target_len",
        "empty_frame_ratio_raw", "empty_frame_ratio_after_resample",
        "max_empty_run_raw", "max_empty_run_after_resample",
        "left_hand_valid_ratio", "right_hand_valid_ratio",
        "either_hand_valid_ratio", "both_hands_valid_ratio",
        "pose_valid_ratio", "face_valid_ratio",
        "motion_energy_mean", "motion_energy_max",
        "motion_trim_start", "motion_trim_end",
        "coord_min", "coord_max",
        "has_nan_final", "has_inf_final",
        "low_quality", "low_quality_reason",
    ]
    report = report[col_order]
    return report


def build_aggregate_reports(quality_report, tables_dir):
    """Build aggregate quality reports by gloss, signer, and gloss+signer."""

    # By gloss
    gloss_agg = quality_report.groupby("gloss").agg(
        num_samples=("sequence_id", "count"),
        mean_num_frames_raw=("num_frames_raw", "mean"),
        median_num_frames_raw=("num_frames_raw", "median"),
        std_num_frames_raw=("num_frames_raw", "std"),
        mean_num_frames_after_motion=("num_frames_after_motion_trim", "mean"),
        mean_empty_frame_ratio_raw=("empty_frame_ratio_raw", "mean"),
        mean_empty_frame_ratio_after=("empty_frame_ratio_after_resample", "mean"),
        mean_hand_valid_ratio=("either_hand_valid_ratio", "mean"),
        mean_pose_valid_ratio=("pose_valid_ratio", "mean"),
        mean_face_valid_ratio=("face_valid_ratio", "mean"),
        mean_motion_energy=("motion_energy_mean", "mean"),
        low_quality_count=("low_quality", "sum"),
        low_quality_ratio=("low_quality", "mean"),
    ).reset_index()
    gloss_agg.to_csv(tables_dir / "duration_by_gloss.csv", index=False)

    # By signer
    signer_agg = quality_report.groupby("signer").agg(
        num_samples=("sequence_id", "count"),
        mean_num_frames_raw=("num_frames_raw", "mean"),
        median_num_frames_raw=("num_frames_raw", "median"),
        std_num_frames_raw=("num_frames_raw", "std"),
        mean_num_frames_after_motion=("num_frames_after_motion_trim", "mean"),
        mean_empty_frame_ratio_raw=("empty_frame_ratio_raw", "mean"),
        mean_empty_frame_ratio_after=("empty_frame_ratio_after_resample", "mean"),
        mean_hand_valid_ratio=("either_hand_valid_ratio", "mean"),
        mean_pose_valid_ratio=("pose_valid_ratio", "mean"),
        mean_face_valid_ratio=("face_valid_ratio", "mean"),
        mean_motion_energy=("motion_energy_mean", "mean"),
        low_quality_count=("low_quality", "sum"),
        low_quality_ratio=("low_quality", "mean"),
    ).reset_index()
    signer_agg.to_csv(tables_dir / "duration_by_signer.csv", index=False)

    # By gloss + signer
    gs_agg = quality_report.groupby(["gloss", "signer"]).agg(
        num_samples=("sequence_id", "count"),
        mean_num_frames_raw=("num_frames_raw", "mean"),
        mean_hand_valid_ratio=("either_hand_valid_ratio", "mean"),
        low_quality_count=("low_quality", "sum"),
    ).reset_index()
    gs_agg.to_csv(tables_dir / "duration_by_gloss_signer.csv", index=False)

    # Duration stats summary
    duration_stats = pd.DataFrame({
        "statistic": ["mean", "median", "std", "min", "max", "p5", "p25", "p75", "p95"],
        "num_frames_raw": [
            quality_report["num_frames_raw"].mean(),
            quality_report["num_frames_raw"].median(),
            quality_report["num_frames_raw"].std(),
            quality_report["num_frames_raw"].min(),
            quality_report["num_frames_raw"].max(),
            quality_report["num_frames_raw"].quantile(0.05),
            quality_report["num_frames_raw"].quantile(0.25),
            quality_report["num_frames_raw"].quantile(0.75),
            quality_report["num_frames_raw"].quantile(0.95),
        ],
        "num_frames_after_motion_trim": [
            quality_report["num_frames_after_motion_trim"].mean(),
            quality_report["num_frames_after_motion_trim"].median(),
            quality_report["num_frames_after_motion_trim"].std(),
            quality_report["num_frames_after_motion_trim"].min(),
            quality_report["num_frames_after_motion_trim"].max(),
            quality_report["num_frames_after_motion_trim"].quantile(0.05),
            quality_report["num_frames_after_motion_trim"].quantile(0.25),
            quality_report["num_frames_after_motion_trim"].quantile(0.75),
            quality_report["num_frames_after_motion_trim"].quantile(0.95),
        ],
    })
    duration_stats.to_csv(tables_dir / "duration_stats.csv", index=False)

    # Long sequence samples (> 200 frames raw)
    long_seqs = quality_report[quality_report["num_frames_raw"] > 200].sort_values(
        "num_frames_raw", ascending=False
    )
    long_seqs.to_csv(tables_dir / "long_sequence_samples.csv", index=False)

    return gloss_agg, signer_agg, gs_agg, duration_stats


def build_train_csv(metadata_df, output_dir):
    """Build new train.csv for processed data."""
    rows = []
    for _, row in metadata_df.iterrows():
        processed_path = str(
            output_dir / "sequences" / str(row["participant_id"]) / f"{row['sequence_id']}.npz"
        )
        rows.append({
            "path": row["path"],
            "participant_id": row["participant_id"],
            "sequence_id": row["sequence_id"],
            "sign": row["sign"],
            "processed_path": processed_path,
        })

    train_df = pd.DataFrame(rows)

    # Merge with quality report to add low_quality flags
    quality_path = output_dir.parent.parent / "tables" / "quality_report.csv"
    if quality_path.exists():
        qr = pd.read_csv(quality_path)
        train_df = train_df.merge(
            qr[["sequence_id", "low_quality", "low_quality_reason"]],
            on="sequence_id", how="left"
        )
    else:
        train_df["low_quality"] = False
        train_df["low_quality_reason"] = ""

    return train_df


def main():
    parser = argparse.ArgumentParser(description="S2a temporal preprocessing pipeline")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of samples to process (for testing)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip samples that already have .npz outputs")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of worker processes (default: cpu_count - 1)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seq_cfg = cfg["sequence"]
    target_len = seq_cfg["target_len"]

    # Setup output directories
    processed_dir = Path(cfg["output"]["processed_dir"])
    tables_dir = Path(cfg["output"]["tables_dir"])
    logs_dir = Path(cfg["output"]["logs_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    log_file = logs_dir / f"pipeline_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Target length: {target_len}")

    # Load metadata
    meta = pd.read_csv(TRAIN_CSV)
    meta["file_path"] = meta["path"].apply(lambda p: str(SELECTED_SIGNS / p))
    logger.info(f"Total samples in train.csv: {len(meta)}")

    if args.limit:
        meta = meta.head(args.limit)
        logger.info(f"Limited to {args.limit} samples")

    # Build task list
    cfg_dict = cfg  # pass full config dict
    tasks = []
    for _, row in meta.iterrows():
        if args.skip_existing:
            expected_out = processed_dir / "sequences" / str(row["participant_id"]) / f"{row['sequence_id']}.npz"
            if expected_out.exists():
                continue
        tasks.append((
            row["file_path"],
            row["participant_id"],
            row["sequence_id"],
            cfg_dict,
            str(processed_dir),
        ))

    # Run with multiprocessing
    n_workers = args.workers or max(1, cpu_count() - 1)
    logger.info(f"Processing {len(tasks)} samples with {n_workers} workers...")

    all_quality_infos = []
    errors = []
    successful = 0

    t0 = time.time()
    with Pool(processes=n_workers) as pool:
        for participant_id, sequence_id, quality_info, error in tqdm(
            pool.imap_unordered(_process_one, tasks, chunksize=50),
            total=len(tasks),
            desc="Processing",
        ):
            all_quality_infos.append({
                "participant_id": participant_id,
                "sequence_id": sequence_id,
                "quality_info": quality_info,
            })
            if error:
                errors.append({"participant_id": participant_id,
                               "sequence_id": sequence_id, "error": error})
            else:
                successful += 1

    elapsed = time.time() - t0
    logger.info(f"Elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    logger.info(f"Successful: {successful}, Errors: {len(errors)}")

    # Build quality_info lookup keyed by (participant_id, sequence_id)
    qi_lookup = {}
    for entry in all_quality_infos:
        key = (entry["participant_id"], entry["sequence_id"])
        qi_lookup[key] = entry["quality_info"]

    # Align quality_infos with metadata order
    aligned_qis = []
    for _, row in meta.iterrows():
        key = (row["participant_id"], row["sequence_id"])
        if key in qi_lookup:
            aligned_qis.append(qi_lookup[key])
        else:
            aligned_qis.append({
                "num_frames_raw": 0, "num_frames_after_empty_trim": 0,
                "num_frames_after_motion_trim": 0, "empty_frame_ratio_raw": 1.0,
                "empty_frame_ratio_after_resample": 1.0, "max_empty_run_raw": 0,
                "max_empty_run_after_resample": 0, "left_hand_valid_ratio": 0.0,
                "right_hand_valid_ratio": 0.0, "either_hand_valid_ratio": 0.0,
                "both_hands_valid_ratio": 0.0, "pose_valid_ratio": 0.0,
                "face_valid_ratio": 0.0, "motion_energy_mean": 0.0,
                "motion_energy_max": 0.0, "motion_trim_start": 0,
                "motion_trim_end": 0, "coord_min": 0.0, "coord_max": 0.0,
                "has_nan_final": True, "has_inf_final": True,
                "low_quality": True,
                "low_quality_reason": ["skipped_or_missing"],
            })

    # Build and save quality report
    logger.info("Building quality report...")
    quality_report = build_quality_report(meta, aligned_qis, cfg)
    quality_report.to_csv(tables_dir / "quality_report.csv", index=False)
    logger.info(f"Saved quality_report.csv ({len(quality_report)} samples)")

    # Build aggregate reports
    logger.info("Building aggregate reports...")
    build_aggregate_reports(quality_report, tables_dir)
    logger.info(f"Saved aggregate reports to {tables_dir}")

    # Build train.csv
    logger.info("Building processed train.csv...")
    train_df = build_train_csv(meta, processed_dir)
    train_df = train_df.drop(columns=["low_quality", "low_quality_reason"], errors="ignore")
    train_df = train_df.merge(
        quality_report[["sequence_id", "low_quality", "low_quality_reason"]],
        on="sequence_id", how="left"
    )
    train_df.to_csv(processed_dir / "train.csv", index=False)
    logger.info(f"Saved processed train.csv")

    # Summary
    n_low_quality = quality_report["low_quality"].sum()
    n_has_nan = quality_report["has_nan_final"].sum()
    logger.info(f"Total samples: {len(quality_report)}")
    logger.info(f"Low quality samples: {n_low_quality} ({n_low_quality/len(quality_report)*100:.1f}%)")
    logger.info(f"Samples with NaN after processing: {n_has_nan}")

    if errors:
        logger.info(f"Errors ({len(errors)}):")
        for e in errors[:10]:
            logger.info(f"  participant={e['participant_id']}, seq={e['sequence_id']}: {e['error']}")

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
