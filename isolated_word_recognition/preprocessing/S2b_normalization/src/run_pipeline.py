"""Batch processing pipeline for S2b normalization task.

Reads S2a processed .npz files, validates inputs, applies Robust Shoulder
Anchor Normalization, and outputs normalized sequences plus quality reports.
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
from normalize import (
    check_s2a_input_integrity,
    normalize_sequence_by_robust_shoulder,
    estimate_shoulder_anchor_stats,
    LEFT_SHOULDER_IDX,
    RIGHT_SHOULDER_IDX,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_ROOT = Path(__file__).resolve().parent.parent.parent  # data/
S2B_ROOT = Path(__file__).resolve().parent.parent  # S2b_normalization/


def load_config(config_path=None):
    if config_path is None:
        config_path = S2B_ROOT / "configs" / "S2b_normalization.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Multiprocessing worker
# ---------------------------------------------------------------------------

def _process_one(args_tuple):
    """Worker function for multiprocessing pool.

    Args:
        args_tuple: (s2a_npz_path, participant_id, sequence_id, cfg_dict, output_dir_str)

    Returns:
        (participant_id, sequence_id, norm_info, error_msg)
    """
    npz_path, participant_id, sequence_id, cfg_dict, output_dir_str = args_tuple
    try:
        from normalize import (
            normalize_sequence_by_robust_shoulder,
            LEFT_SHOULDER_IDX,
            RIGHT_SHOULDER_IDX,
        )

        data = np.load(npz_path)
        seq = data["sequence"]
        valid_mask = data["valid_mask"]

        anchor_cfg = cfg_dict["shoulder_anchor"]

        norm_seq, shoulder_keep_mask, info = normalize_sequence_by_robust_shoulder(
            seq,
            valid_mask,
            left_shoulder_idx=LEFT_SHOULDER_IDX,
            right_shoulder_idx=RIGHT_SHOULDER_IDX,
            mad_threshold=anchor_cfg["mad_threshold"],
            eps=anchor_cfg["eps"],
        )

        # Save to disk
        output_dir = Path(output_dir_str)
        sample_dir = output_dir / "sequences" / str(participant_id)
        sample_dir.mkdir(parents=True, exist_ok=True)
        out_path = sample_dir / f"{sequence_id}.npz"
        np.savez_compressed(
            out_path,
            sequence=norm_seq.astype(np.float32),
            valid_mask=data["valid_mask"].astype(np.uint8),
            observed_support_mask=data["observed_support_mask"].astype(np.uint8),
            gap_interpolated_mask=data["gap_interpolated_mask"].astype(np.uint8),
            shoulder_keep_mask=shoulder_keep_mask.astype(np.uint8),
        )

        return (participant_id, sequence_id, info, None)
    except Exception as e:
        fallback_info = {
            "anchor_valid": False,
            "normalization_applied": False,
            "fallback_used": True,
            "fallback_reason": f"processing_error: {e}",
            "num_frames": 0,
            "num_valid_shoulder_frames": 0,
            "num_kept_shoulder_frames": 0,
            "shoulder_outlier_ratio": 1.0,
            "ref_center_x": 0.0,
            "ref_center_y": 0.0,
            "ref_width": 0.0,
            "scale_factor": 0.0,
            "shoulder_width_median_kept": 0.0,
            "shoulder_width_mean_kept": 0.0,
            "shoulder_width_std_kept": 0.0,
            "coord_min_after_norm": 0.0,
            "coord_max_after_norm": 0.0,
            "has_nan_before_final_fill": True,
            "has_inf_before_final_fill": True,
            "invalid_positions_zero_after_norm": False,
        }
        return (participant_id, sequence_id, fallback_info, str(e))


# ---------------------------------------------------------------------------
# N0 anchor stats worker (anchor estimation only, no normalization applied)
# ---------------------------------------------------------------------------

def _estimate_n0_anchor(args_tuple):
    """Estimate shoulder anchor stats for N0 (S2a) data without applying normalization."""
    npz_path, participant_id, sequence_id, cfg_dict = args_tuple
    try:
        from normalize import estimate_shoulder_anchor_stats, LEFT_SHOULDER_IDX, RIGHT_SHOULDER_IDX

        data = np.load(npz_path)
        seq = data["sequence"]
        valid_mask = data["valid_mask"]

        anchor_cfg = cfg_dict["shoulder_anchor"]

        info = estimate_shoulder_anchor_stats(
            seq,
            valid_mask,
            left_shoulder_idx=LEFT_SHOULDER_IDX,
            right_shoulder_idx=RIGHT_SHOULDER_IDX,
            mad_threshold=anchor_cfg["mad_threshold"],
            eps=anchor_cfg["eps"],
        )
        return (participant_id, sequence_id, info, None)
    except Exception as e:
        fallback_info = {
            "anchor_valid": False,
            "num_frames": 0,
            "num_valid_shoulder_frames": 0,
            "num_kept_shoulder_frames": 0,
            "shoulder_outlier_ratio": 1.0,
            "ref_center_x": 0.0,
            "ref_center_y": 0.0,
            "ref_width": 0.0,
            "scale_factor": 0.0,
            "shoulder_width_median_kept": 0.0,
            "shoulder_width_mean_kept": 0.0,
            "shoulder_width_std_kept": 0.0,
        }
        return (participant_id, sequence_id, fallback_info, str(e))


# ---------------------------------------------------------------------------
# Quality report builders
# ---------------------------------------------------------------------------

def build_normalization_quality_report(train_df, all_norm_infos):
    """Build normalization_quality_report.csv."""
    rows = []
    qi_lookup = {}
    for entry in all_norm_infos:
        key = (entry["participant_id"], entry["sequence_id"])
        qi_lookup[key] = entry["norm_info"]

    for _, row in train_df.iterrows():
        key = (row["participant_id"], row["sequence_id"])
        info = qi_lookup.get(key, {})

        anchor_valid = info.get("anchor_valid", False)
        normalization_applied = info.get("normalization_applied", False)
        fallback_used = info.get("fallback_used", False)
        fallback_reason = info.get("fallback_reason", "")

        low_quality_anchor = not anchor_valid
        if anchor_valid and fallback_used:
            low_quality_anchor_reason = fallback_reason
        elif not anchor_valid:
            low_quality_anchor_reason = fallback_reason
        else:
            low_quality_anchor_reason = ""

        s2b_path = str(
            S2B_ROOT / "processed" / "selected_signs_T64_norm_shoulder"
            / "sequences" / str(row["participant_id"]) / f"{row['sequence_id']}.npz"
        )

        rows.append({
            "sequence_id": row["sequence_id"],
            "participant_id": row["participant_id"],
            "sign": row["sign"],
            "s2a_processed_path": row["processed_path"],
            "s2b_processed_path": s2b_path,
            "anchor_valid": anchor_valid,
            "normalization_applied": normalization_applied,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "num_frames": info.get("num_frames", 0),
            "num_valid_shoulder_frames": info.get("num_valid_shoulder_frames", 0),
            "num_kept_shoulder_frames": info.get("num_kept_shoulder_frames", 0),
            "shoulder_outlier_ratio": info.get("shoulder_outlier_ratio", 1.0),
            "ref_center_x": info.get("ref_center_x", 0.0),
            "ref_center_y": info.get("ref_center_y", 0.0),
            "ref_width": info.get("ref_width", 0.0),
            "scale_factor": info.get("scale_factor", 0.0),
            "shoulder_width_median_kept": info.get("shoulder_width_median_kept", 0.0),
            "shoulder_width_mean_kept": info.get("shoulder_width_mean_kept", 0.0),
            "shoulder_width_std_kept": info.get("shoulder_width_std_kept", 0.0),
            "coord_min_after_norm": info.get("coord_min_after_norm", 0.0),
            "coord_max_after_norm": info.get("coord_max_after_norm", 0.0),
            "has_nan_before_final_fill": info.get("has_nan_before_final_fill", False),
            "has_inf_before_final_fill": info.get("has_inf_before_final_fill", False),
            "invalid_positions_zero_after_norm": info.get(
                "invalid_positions_zero_after_norm", False
            ),
            "low_quality_anchor": low_quality_anchor,
            "low_quality_anchor_reason": low_quality_anchor_reason,
        })

    return pd.DataFrame(rows)


def build_shoulder_anchor_stats(train_df, n0_infos, n1_infos):
    """Build shoulder_anchor_stats.csv comparing N0 and N1 anchor estimates."""
    n0_lookup = {}
    for entry in n0_infos:
        key = (entry["participant_id"], entry["sequence_id"])
        n0_lookup[key] = entry["norm_info"]

    n1_lookup = {}
    for entry in n1_infos:
        key = (entry["participant_id"], entry["sequence_id"])
        n1_lookup[key] = entry["norm_info"]

    rows = []
    for _, row in train_df.iterrows():
        key = (row["participant_id"], row["sequence_id"])
        n0 = n0_lookup.get(key, {})
        n1 = n1_lookup.get(key, {})

        rows.append({
            "sequence_id": row["sequence_id"],
            "participant_id": row["participant_id"],
            "sign": row["sign"],
            "n0_anchor_valid": n0.get("anchor_valid", False),
            "n0_ref_width": n0.get("ref_width", 0.0),
            "n0_ref_center_x": n0.get("ref_center_x", 0.0),
            "n0_ref_center_y": n0.get("ref_center_y", 0.0),
            "n0_shoulder_outlier_ratio": n0.get("shoulder_outlier_ratio", 1.0),
            "n0_num_kept_shoulder_frames": n0.get("num_kept_shoulder_frames", 0),
            "n1_anchor_valid": n1.get("anchor_valid", False),
            "n1_ref_width": n1.get("ref_width", 0.0),
            "n1_ref_center_x": n1.get("ref_center_x", 0.0),
            "n1_ref_center_y": n1.get("ref_center_y", 0.0),
            "n1_shoulder_outlier_ratio": n1.get("shoulder_outlier_ratio", 1.0),
            "n1_num_kept_shoulder_frames": n1.get("num_kept_shoulder_frames", 0),
            "n1_normalization_applied": n1.get("normalization_applied", False),
            "n1_fallback_used": n1.get("fallback_used", False),
        })

    return pd.DataFrame(rows)


def build_low_quality_anchor_samples(quality_report):
    """Extract samples with low quality anchors."""
    low_q = quality_report[quality_report["low_quality_anchor"] == True].copy()
    return low_q.sort_values("shoulder_outlier_ratio", ascending=False)


def build_train_csv(train_df, quality_report):
    """Build new train.csv for S2b processed data."""
    rows = []
    qr_lookup = {}
    for _, row in quality_report.iterrows():
        qr_lookup[row["sequence_id"]] = row

    for _, row in train_df.iterrows():
        processed_path = str(
            S2B_ROOT / "processed" / "selected_signs_T64_norm_shoulder"
            / "sequences" / str(row["participant_id"]) / f"{row['sequence_id']}.npz"
        )
        qr_row = qr_lookup.get(row["sequence_id"], {})

        row_dict = {
            "path": row["path"],
            "participant_id": row["participant_id"],
            "sequence_id": row["sequence_id"],
            "sign": row["sign"],
            "processed_path": processed_path,
            "s2a_processed_path": row["processed_path"],
            "low_quality": row.get("low_quality", False),
            "low_quality_reason": row.get("low_quality_reason", ""),
            "anchor_valid": qr_row.get("anchor_valid", False),
            "normalization_applied": qr_row.get("normalization_applied", False),
            "fallback_used": qr_row.get("fallback_used", False),
            "fallback_reason": qr_row.get("fallback_reason", ""),
            "shoulder_outlier_ratio": qr_row.get("shoulder_outlier_ratio", 1.0),
            "ref_center_x": qr_row.get("ref_center_x", 0.0),
            "ref_center_y": qr_row.get("ref_center_y", 0.0),
            "ref_width": qr_row.get("ref_width", 0.0),
            "scale_factor": qr_row.get("scale_factor", 0.0),
        }
        rows.append(row_dict)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="S2b normalization pipeline")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of samples (for testing)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip samples with existing S2b .npz outputs")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of worker processes (default: cpu_count - 1)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    anchor_cfg = cfg["shoulder_anchor"]
    target_len = cfg["sequence"]["target_len"]

    # Setup output directories
    processed_dir = Path(cfg["output"]["processed_dir"])
    tables_dir = Path(cfg["output"]["tables_dir"])
    logs_dir = Path(cfg["output"]["logs_dir"])
    reports_dir = Path(cfg["output"]["reports_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    log_file = logs_dir / f"pipeline_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)

    # Step 0: Validate S2a inputs
    s2a_processed_dir = cfg["input"]["s2a_processed_dir"]
    s2a_train_csv = cfg["input"]["s2a_train_csv"]
    logger.info("Checking S2a input integrity...")
    errors, train_df = check_s2a_input_integrity(
        s2a_train_csv, s2a_processed_dir, target_len=target_len
    )
    if errors:
        logger.error(f"S2a input integrity check FAILED: {len(errors)} error(s)")
        for e in errors[:20]:
            logger.error(f"  {e}")
        if len(errors) > 20:
            logger.error(f"  ... and {len(errors) - 20} more errors")
        logger.error("Aborting pipeline due to input integrity check failures.")
        return
    logger.info(f"S2a input integrity check passed ({len(train_df)} samples)")

    if args.limit:
        train_df = train_df.head(args.limit)
        logger.info(f"Limited to {args.limit} samples")

    # Build task list
    cfg_dict = cfg
    tasks = []
    s2a_seq_dir = Path(s2a_processed_dir) / "sequences"
    for _, row in train_df.iterrows():
        participant = str(int(row["participant_id"]))
        seq_id = str(int(row["sequence_id"]))
        npz_path = s2a_seq_dir / participant / f"{seq_id}.npz"

        if args.skip_existing:
            expected_out = (
                processed_dir / "sequences" / participant / f"{seq_id}.npz"
            )
            if expected_out.exists():
                continue

        tasks.append((
            str(npz_path),
            row["participant_id"],
            row["sequence_id"],
            cfg_dict,
            str(processed_dir),
        ))

    # Run N1 normalization
    n_workers = args.workers or max(1, cpu_count() - 1)
    logger.info(f"Processing {len(tasks)} samples with {n_workers} workers...")

    all_norm_infos = []
    errors_list = []
    successful = 0

    t0 = time.time()
    with Pool(processes=n_workers) as pool:
        for participant_id, sequence_id, norm_info, error in tqdm(
            pool.imap_unordered(_process_one, tasks, chunksize=50),
            total=len(tasks),
            desc="Normalizing",
        ):
            all_norm_infos.append({
                "participant_id": participant_id,
                "sequence_id": sequence_id,
                "norm_info": norm_info,
            })
            if error:
                errors_list.append({
                    "participant_id": participant_id,
                    "sequence_id": sequence_id,
                    "error": error,
                })
            else:
                successful += 1

    elapsed = time.time() - t0
    logger.info(f"N1 normalization elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    logger.info(f"Successful: {successful}, Errors: {len(errors_list)}")

    # Run N0 anchor estimation (for comparison metrics)
    logger.info("Estimating N0 shoulder anchor stats...")
    n0_tasks = []
    for _, row in train_df.iterrows():
        participant = str(int(row["participant_id"]))
        seq_id = str(int(row["sequence_id"]))
        npz_path = s2a_seq_dir / participant / f"{seq_id}.npz"
        if npz_path.exists():
            n0_tasks.append((
                str(npz_path),
                row["participant_id"],
                row["sequence_id"],
                cfg_dict,
            ))

    all_n0_infos = []
    t0_n0 = time.time()
    with Pool(processes=n_workers) as pool:
        for participant_id, sequence_id, info, error in tqdm(
            pool.imap_unordered(_estimate_n0_anchor, n0_tasks, chunksize=50),
            total=len(n0_tasks),
            desc="N0 anchor stats",
        ):
            all_n0_infos.append({
                "participant_id": participant_id,
                "sequence_id": sequence_id,
                "norm_info": info,
            })

    elapsed_n0 = time.time() - t0_n0
    logger.info(f"N0 anchor estimation elapsed: {elapsed_n0:.1f}s")

    # Build quality report
    logger.info("Building normalization quality report...")
    quality_report = build_normalization_quality_report(train_df, all_norm_infos)
    quality_report.to_csv(tables_dir / "normalization_quality_report.csv", index=False)
    logger.info(f"Saved normalization_quality_report.csv ({len(quality_report)} samples)")

    # Build shoulder anchor stats
    logger.info("Building shoulder anchor stats...")
    shoulder_stats = build_shoulder_anchor_stats(train_df, all_n0_infos, all_norm_infos)
    shoulder_stats.to_csv(tables_dir / "shoulder_anchor_stats.csv", index=False)
    logger.info(f"Saved shoulder_anchor_stats.csv")

    # Build low quality anchor samples
    low_q = build_low_quality_anchor_samples(quality_report)
    low_q.to_csv(tables_dir / "low_quality_anchor_samples.csv", index=False)
    logger.info(f"Low quality anchor samples: {len(low_q)} / {len(quality_report)}")

    # Build new train.csv
    logger.info("Building processed train.csv...")
    new_train_df = build_train_csv(train_df, quality_report)
    new_train_df.to_csv(processed_dir / "train.csv", index=False)
    logger.info("Saved processed train.csv")

    # Summary statistics
    n_anchor_valid = quality_report["anchor_valid"].sum()
    n_norm_applied = quality_report["normalization_applied"].sum()
    n_fallback = quality_report["fallback_used"].sum()
    median_ref_width = quality_report.loc[
        quality_report["anchor_valid"], "ref_width"
    ].median()

    logger.info(f"Total samples: {len(quality_report)}")
    logger.info(f"Anchor valid: {n_anchor_valid} ({n_anchor_valid/len(quality_report)*100:.1f}%)")
    logger.info(f"Normalization applied: {n_norm_applied}")
    logger.info(f"Fallback used: {n_fallback}")
    logger.info(f"Median ref_width (anchor_valid samples): {median_ref_width:.4f}")

    if errors_list:
        logger.info(f"Processing errors ({len(errors_list)}):")
        for e in errors_list[:10]:
            logger.info(f"  participant={e['participant_id']}, seq={e['sequence_id']}: {e['error']}")

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
