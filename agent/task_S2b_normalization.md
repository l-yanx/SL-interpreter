# task_S2b_normalization：基于 S2a 的 Geometry / Spatial Normalization 任务

## 1. 任务背景

S2a 已经完成 duration / 时序统一与空帧处理：将原始关键点序列统一到固定 `target_len`，并输出 `sequence`、`valid_mask`、`observed_support_mask`、`gap_interpolated_mask` 和 `quality_report`。

当前 S2a 后的可视化结果显示：

1. 原始 PCA 中明显的长尾结构被显著削弱，说明此前长尾主要由 duration / 序列长度差异造成。
2. S2a 后按 gloss 上色时，PCA / t-SNE 中类别仍然高度混杂，说明 gloss 语义结构尚未自然形成。
3. S2a 后按 signer 上色时，局部 signer 聚集更明显，说明在 duration 干扰被削弱后，剩余主要差异更可能来自 geometry 层面的空间位置、身体尺度、相机远近、站位差异或关键点归一化不足。

因此，本任务必须在 **S2a 输出结果的基础上继续进行**，不要重新从原始视频或原始 parquet 开始做时序处理。

---

## 2. 任务目标

实现一个独立的 geometry / spatial normalization 模块，在 S2a 处理后的固定长度序列基础上，对每个样本进行稳定的空间归一化。

核心目标：

1. 消除人物在画面中的整体平移差异。
2. 消除人物距离相机远近、身体尺度差异造成的整体尺度差异。
3. 减弱 signer 相关的空间位置和身体尺度信息。
4. 尽量保留手相对于身体、脸部和另一只手的动作语义。
5. 避免使用异常肩点帧估计归一化参数。
6. 输出 normalization 后的序列、mask 和 normalization quality report。
7. 重新绘制 PCA / t-SNE / cross-signer 可视化，验证 signer 结构是否被削弱、gloss 局部结构是否改善。

---

## 3. 与 S2a 的关系

本任务是 **S2a 的后续阶段**。

输入必须来自：

```text
./data/S2a_duration/processed/selected_signs_T64
```

该目录中应包含：

```text
train.csv
sequences/<participant_id>/<sequence_id>.npz
```

每个 `.npz` 至少包含：

```text
sequence:          [target_len, 124, 3] float32
valid_mask:        [target_len, 124] uint8
observed_support_mask: [target_len, 124] uint8
gap_interpolated_mask: [target_len, 124] uint8
```

启动 S2b 前必须做 S2a 输入完整性检查：

```text
1. S2a train.csv 行数应与 .npz 文件数量一致。
2. 每个 .npz 必须包含 sequence、valid_mask、observed_support_mask、gap_interpolated_mask。
3. sequence.shape == [target_len, 124, 3]。
4. valid_mask.shape == observed_support_mask.shape == gap_interpolated_mask.shape == [target_len, 124]。
5. valid_mask == observed_support_mask | gap_interpolated_mask。
6. sequence 中不得包含 NaN / Inf。
7. valid_mask == 0 的位置，sequence 必须为 [0, 0, 0]。
```

如果检查失败，不要继续 normalization，应先记录错误并修复输入数据。

S2b 不负责：

```text
1. duration 统一
2. 空帧裁剪
3. motion energy 裁剪
4. 重采样到 target_len
5. 原始 parquet 到 [T, V, C] 的组装
```

这些均已由 S2a 完成。

S2b 只负责：

```text
在 S2a 固定长度序列上做空间归一化。
```

---

## 4. 输入与输出目录

输入目录：

```text
./data/S2a_duration/processed/selected_signs_T64
```

输出目录固定为：

```text
./data/S2b_normalization
```

建议目录结构：

```text
S2b_normalization/
  src/
  configs/
    S2b_normalization.yaml
  logs/
  tables/
    normalization_quality_report.csv
    shoulder_anchor_stats.csv
    comparison_metrics.csv
    low_quality_anchor_samples.csv
  figures/
    pca_by_gloss.png
    pca_by_signer.png
    tsne_by_gloss.png
    tsne_by_signer.png
    normalization_comparison_metrics.png
    same_gloss_cross_signer_after_norm/
  reports/
    S2b_normalization_report.md
  processed/
    selected_signs_T64_norm_shoulder/
      train.csv
      sequences/
```

要求：

- 不要修改 `./data/S2a_duration` 中的任何文件。
- 不要覆盖 S2a 的 processed 数据。
- S2b 的所有脚本、配置、日志、图像、统计表、报告和新 processed 数据必须写入 `./data/S2b_normalization`。
- `train.csv` 中必须保留 S2a 的可追踪字段，并新增 S2b 的 processed 路径和 normalization 质量字段。

---

## 5. Canonical 124 点索引要求

S2a 已经将每个样本组装为：

```text
[target_len, 124, 3]
```

点顺序固定为：

```text
left_hand:  0-20
right_hand: 21-41
pose:       42-47
face:       48-123
```

其中 pose 部分固定为：

```text
pose landmark_index 11,12,13,14,15,16
```

因此：

```text
left_shoulder_idx  = 42   # pose 11
right_shoulder_idx = 43   # pose 12
left_elbow_idx     = 44   # pose 13
right_elbow_idx    = 45   # pose 14
left_wrist_idx     = 46   # pose 15
right_wrist_idx    = 47   # pose 16
```

注意：

- 不要重新解释为 MediaPipe 全局索引。
- S2b 只使用 S2a 输出中的 canonical 124 点顺序。
- 读取 `.npz` 后必须检查 `sequence.shape == [target_len, 124, 3]`。

---

## 6. 主方案：Robust Shoulder Anchor Normalization

本任务主方案为：

```text
Robust Shoulder Anchor Normalization
```

核心思想：

1. 对每个样本的连续序列提取 left shoulder 和 right shoulder。
2. 每帧计算 shoulder center 和 shoulder width。
3. 使用 robust outlier detection 去除明显异常肩点帧。
4. 只用非离群肩点帧估计稳定的序列级 shoulder center 和 shoulder width。
5. 得到比例系数：

```text
scale_factor = 1 / robust_shoulder_width
```

6. 将该比例系数应用到整段序列的所有帧和所有点，包括肩点被判定为离群的帧。
7. 离群帧只是不参与归一化参数估计，不从最终序列中删除。

---

## 7. 归一化公式

对第 `t` 帧的所有点 `P[t, v, :]`，设：

```text
LS_t = left_shoulder[t]
RS_t = right_shoulder[t]
```

肩点有效性必须来自 S2a 的 `valid_mask`：

```text
shoulder_valid_t = valid_mask[t, left_shoulder_idx] and valid_mask[t, right_shoulder_idx]
```

只有 `shoulder_valid_t == 1` 的帧才允许进入 shoulder anchor 候选集合。不能只用 `np.isfinite` 判断肩点是否有效，因为 S2a 已经将无效点坐标填为 `[0, 0, 0]`。

每帧肩中心：

```text
shoulder_center_t = (LS_t + RS_t) / 2
```

每帧肩宽：

```text
shoulder_width_t = ||LS_t[:2] - RS_t[:2]||
```

在去除离群帧后，估计序列级参考值：

```text
ref_center = median(shoulder_center_t over kept frames)
ref_width  = median(shoulder_width_t  over kept frames)
```

最终归一化：

```text
P_norm[t, v, x/y] = (P[t, v, x/y] - ref_center[x/y]) / ref_width
P_norm[t, v, z]   = P[t, v, z] / ref_width
```

说明：

- `x/y` 先减去序列级稳定肩中心，再除以序列级稳定肩宽。
- `z` 初版只除以肩宽，不减 `ref_center`。
- 所有帧使用同一个 `ref_center` 和 `ref_width`。
- 所有点使用同一个 `scale_factor`。
- 该归一化同时削弱整体位置差异和相机远近 / 人体尺度差异。

重要约束：

```text
只允许对 valid_mask[t, v] == 1 的点执行 normalization。
valid_mask[t, v] == 0 的点必须始终保持 [0, 0, 0]。
```

原因是 S2a 已经用 0 填充无效点，并用 `valid_mask` 区分真实坐标和缺失值。如果对所有点直接减 `ref_center`，无效点会从 `[0, 0, 0]` 变成非零坐标，破坏 mask 语义。

---

## 8. 为什么离群帧仍然参与最终归一化

离群帧只说明该帧的肩点不适合用于估计人体尺度或中心，但该帧中的手部、脸部或其他 pose 点仍可能包含有效动作信息。

因此：

```text
离群帧不参与 shoulder anchor 参数估计。
离群帧不从最终序列中删除。
离群帧不使用自己的异常肩宽做归一化。
离群帧和正常帧一样，使用同一组 ref_center 和 ref_width 归一化。
```

这可以避免：

1. 异常肩点污染尺度估计。
2. 删除帧破坏时序连续性。
3. 单帧异常 scale 放大整帧噪声。
4. 归一化后序列长度不一致。

---

## 9. 肩点离群检测方法

推荐使用 median + MAD，而不是 mean + std。

MAD 定义：

```text
MAD = median(|x_i - median(x)|)
```

Robust z-score：

```text
robust_z_i = |x_i - median(x)| / (1.4826 * MAD + eps)
```

若：

```text
robust_z_i > threshold
```

则判定为离群点。

初始参数：

```python
mad_threshold = 3.5
eps = 1e-6
```

需要分别对以下量进行离群检测：

```text
1. shoulder_width_t
2. shoulder_center_x_t
3. shoulder_center_y_t
4. shoulder_center_jump_t
```

离群检测的 median / MAD 只能在 `finite_keep == 1` 的候选肩点帧上计算。S2a 的无效点已经被填 0，不能让这些 0 填充值参与 median / MAD，否则会污染 shoulder width、center 和 jump 的离群判断。

其中：

```text
shoulder_center_jump_t = ||shoulder_center_t - shoulder_center_{t-1}||
```

最终可靠肩点帧：

```text
keep_mask = finite_keep
          & width_keep
          & center_x_keep
          & center_y_keep
          & jump_keep
```

---

## 10. 参考实现

```python
import numpy as np


def robust_outlier_mask_1d(x, threshold=3.5, eps=1e-6):
    """
    Return True for reliable values and False for outliers or invalid values.
    """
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
    """
    points: [T, 2]
    valid_mask: optional [T] bool
    Return True for frames without abnormal shoulder-center jumps.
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


def estimate_robust_shoulder_anchor(
    sequence,
    valid_mask,
    left_shoulder_idx=42,
    right_shoulder_idx=43,
    mad_threshold=3.5,
    eps=1e-6,
    min_kept_frames=3,
):
    """
    sequence: [T, 124, 3]
    valid_mask: [T, 124], True/1 for valid coordinates

    Return:
        ref_center: [2]
        ref_width: float
        keep_mask: [T]
        info: dict
    """
    seq = np.asarray(sequence, dtype=np.float32)
    valid = np.asarray(valid_mask).astype(bool)
    if seq.shape[:2] != valid.shape:
        raise ValueError(f"valid_mask shape {valid.shape} does not match sequence shape {seq.shape[:2]}")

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
        shoulder_width_for_outlier,
        threshold=mad_threshold,
        eps=eps,
    )
    center_x_keep = robust_outlier_mask_1d(
        shoulder_center_for_outlier[:, 0],
        threshold=mad_threshold,
        eps=eps,
    )
    center_y_keep = robust_outlier_mask_1d(
        shoulder_center_for_outlier[:, 1],
        threshold=mad_threshold,
        eps=eps,
    )
    jump_keep = robust_jump_mask(
        shoulder_center,
        valid_mask=finite_keep,
        threshold=mad_threshold,
        eps=eps,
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
        "shoulder_outlier_ratio": float(1.0 - keep_mask.sum() / max(finite_keep.sum(), 1)),
        "ref_center_x": float(ref_center[0]),
        "ref_center_y": float(ref_center[1]),
        "ref_width": float(ref_width),
        "scale_factor": float(1.0 / ref_width),
        "shoulder_width_median_kept": float(np.median(shoulder_width[keep_mask])),
        "shoulder_width_mean_kept": float(np.mean(shoulder_width[keep_mask])),
        "shoulder_width_std_kept": float(np.std(shoulder_width[keep_mask])),
    }

    return ref_center, ref_width, keep_mask, info


def normalize_sequence_by_robust_shoulder(
    sequence,
    valid_mask,
    left_shoulder_idx=42,
    right_shoulder_idx=43,
    mad_threshold=3.5,
    eps=1e-6,
):
    """
    sequence: [T, 124, 3]
    valid_mask: [T, 124], True/1 for valid coordinates

    Return:
        norm_sequence: [T, 124, 3]
        shoulder_keep_mask: [T]
        info: dict
    """
    seq = np.asarray(sequence, dtype=np.float32)
    valid = np.asarray(valid_mask).astype(bool)
    norm_seq = seq.copy()

    if seq.shape[:2] != valid.shape:
        raise ValueError(f"valid_mask shape {valid.shape} does not match sequence shape {seq.shape[:2]}")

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
        return norm_seq, keep_mask, info

    # Normalize valid points only. Invalid points are S2a zero-fill placeholders.
    xy = norm_seq[..., :2]
    z = norm_seq[..., 2]
    xy[valid] = (xy[valid] - ref_center[None, :]) / ref_width
    z[valid] = z[valid] / ref_width
    norm_seq[..., :2] = xy
    norm_seq[..., 2] = z
    norm_seq[~valid] = 0.0

    # final safety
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
```

---

## 11. Mask 处理要求

S2b 不应破坏 S2a 输出的 mask。

输入：

```text
valid_mask
observed_support_mask
gap_interpolated_mask
```

输出时必须原样保存：

```text
valid_mask
observed_support_mask
gap_interpolated_mask
```

并新增：

```text
shoulder_keep_mask: [target_len]
```

含义：

```text
shoulder_keep_mask[t] = 1 表示第 t 帧肩点参与了 ref_center / ref_width 估计
shoulder_keep_mask[t] = 0 表示第 t 帧肩点未参与估计
```

注意：

- `shoulder_keep_mask=0` 不代表这一帧被删除。
- `shoulder_keep_mask=0` 不代表该帧所有点无效。
- 它只表示该帧肩点不适合估计 normalization anchor。

---

## 12. Fallback 规则

如果可靠肩点帧过少，需要 fallback。

推荐规则：

```text
如果 keep_mask.sum() < min_kept_frames:
    使用所有 finite shoulder frames 估计 ref_center / ref_width
    fallback_used = True
    fallback_reason = "too_few_kept_frames_use_all_finite"
```

如果所有 shoulder frames 都不可用：

```text
anchor_valid = False
normalization_applied = False
low_quality_anchor = True
fallback_reason = "no_valid_shoulder_frame"
```

该样本可以暂时保留，但必须在 quality report 中标记。

可选 fallback：

```text
使用 sequence-wise bbox scale 或所有有效点 median/std 作为备用 scale
```

但第一版建议不要引入过多 fallback，以免混淆主实验结论。

---

## 13. Processed 数据格式

处理后的样本建议保存为 `.npz`：

```text
./data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences/<participant_id>/<sequence_id>.npz
```

每个 `.npz` 至少包含：

```text
sequence:          [target_len, 124, 3] float32
valid_mask:        [target_len, 124] uint8
observed_support_mask: [target_len, 124] uint8
gap_interpolated_mask: [target_len, 124] uint8
shoulder_keep_mask:[target_len] uint8
```

同时输出新的索引文件：

```text
./data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/train.csv
```

`train.csv` 至少包含：

```text
path
participant_id
sequence_id
sign
processed_path
s2a_processed_path
low_quality
low_quality_reason
anchor_valid
normalization_applied
fallback_used
fallback_reason
shoulder_outlier_ratio
ref_center_x
ref_center_y
ref_width
scale_factor
```

要求：

- `sequence` 最终不得包含 NaN / Inf。
- 不得修改 S2a 的 mask 语义。
- 原始 S2a 输入文件不得被覆盖。

---

## 14. Normalization Quality Report 输出要求

生成：

```text
./data/S2b_normalization/tables/normalization_quality_report.csv
```

至少包含：

```text
sequence_id
participant_id
sign
s2a_processed_path
s2b_processed_path
anchor_valid
normalization_applied
fallback_used
fallback_reason
num_frames
num_valid_shoulder_frames
num_kept_shoulder_frames
shoulder_outlier_ratio
ref_center_x
ref_center_y
ref_width
scale_factor
shoulder_width_median_kept
shoulder_width_mean_kept
shoulder_width_std_kept
coord_min_after_norm
coord_max_after_norm
has_nan_before_final_fill
has_inf_before_final_fill
invalid_positions_zero_after_norm
low_quality_anchor
low_quality_anchor_reason
```

该报告用于分析：

1. signer 聚集是否与 shoulder scale 有关。
2. PCA / t-SNE 离群点是否与 shoulder_outlier_ratio 有关。
3. 模型错误样本是否集中在 anchor_valid=False 或 fallback_used=True 的样本中。
4. 某些 signer 是否存在系统性的肩点不稳定或尺度异常。

---

## 15. 对比实验设置

至少完成以下两个版本：

```text
N0: S2a 输出，不做 geometry normalization
N1: Robust Shoulder Anchor Normalization
```

说明：

```text
N0 使用 ./data/S2a_duration/processed/selected_signs_T64 中的 sequence。
N1 使用 ./data/S2b_normalization/processed/selected_signs_T64_norm_shoulder 中的 sequence。
```

N0 虽然不做 geometry normalization，但为了诊断，应对 N0 输入序列同样估计 shoulder anchor stats，只是不应用到坐标上。这样 N0 和 N1 都可以报告 `ref_width`、`shoulder_outlier_ratio` 与 PCA 主成分之间的相关性。

可选 ablation：

```text
N2: frame-wise shoulder center + sequence-level robust shoulder width
N3: sequence-wise centroid + sequence-wise std
N4: frame-wise centroid + frame-wise std
N5: only xy, drop z
```

第一阶段重点看 N0 vs N1。

---

## 16. 可视化要求

S2b 完成后，必须基于 N1 输出重新绘制：

```text
1. PCA colored by gloss
2. PCA colored by signer
3. t-SNE colored by gloss
4. t-SNE colored by signer
5. PCA / t-SNE colored by shoulder_outlier_ratio
6. PCA / t-SNE colored by ref_width
7. same gloss cross-signer trajectory after normalization
8. top overlap pairs after normalization
```

可视化默认特征定义：

```text
1. PCA / t-SNE 使用 fixed-length flattened feature。
2. 只使用 valid_mask 支撑的点；invalid 点保持 0，但距离计算时应同时参考 valid_mask，避免缺失模式完全主导距离。
3. 默认特征点范围为 124 点全部使用；如需减少噪声，可额外输出 hands+arms 子集版本。
4. PCA / t-SNE 的采样样本、random_seed 和标准化方式应与 S2a 可视化保持一致，便于对比。
```

same gloss cross-signer trajectory 默认画法：

```text
1. 在同一 gloss 内选择不同 signer 的样本。
2. 优先绘制 left_wrist_idx=46、right_wrist_idx=47、left/right hand center 的 x/y 轨迹。
3. 轨迹点仅在对应 valid_mask 有效时绘制；缺失段不要用直线强行连接。
4. 图像文件按 gloss 分目录保存到 figures/same_gloss_cross_signer_after_norm/。
```

top overlap pairs 默认定义：

```text
1. 在 N1 embedding 或标准化后的 flattened feature 上计算距离。
2. 输出 same_gloss_different_signer 的最近样本对，用于观察同类跨 signer 是否更接近。
3. 输出 different_gloss_nearest_pairs，用于排查不同 gloss 仍然重叠的样本对。
4. 表格至少保存 sequence_id、participant_id、sign、distance、pair_type。
```

对 same gloss cross-signer trajectory，至少选取：

```text
awake
balloon
bee
blow
brother
brown
bye
```

如果有 S2a 前后的同名图，必须做 before / after 对比。

---

## 17. 定量指标要求

输出：

```text
./data/S2b_normalization/tables/comparison_metrics.csv
```

至少包含 N0 和 N1 的以下指标：

```text
gloss_silhouette
signer_silhouette
nn_same_gloss_ratio
nn_same_signer_ratio
intra_gloss_distance
inter_gloss_distance
intra_signer_distance
inter_signer_distance
pc1_corr_ref_width
pc2_corr_ref_width
pc1_corr_shoulder_outlier_ratio
pc2_corr_shoulder_outlier_ratio
```

指标计算要求：

```text
1. N0 和 N1 必须使用相同的样本集合和相同的采样 seed。
2. silhouette / nearest-neighbor 指标优先在 PCA 后的低维特征上计算，避免原始高维距离被噪声主导。
3. N0 的 ref_width、shoulder_outlier_ratio 来自对 S2a sequence 的 anchor 估计，不应用 normalization。
4. N1 的 ref_width、shoulder_outlier_ratio 来自实际用于 normalization 的 anchor 估计。
5. 如果某个样本 anchor_valid=False，相关性指标中可保留 NaN，并在报告中说明过滤策略。
```

核心判断：

1. 如果 N1 后 `nn_same_signer_ratio` 下降，说明 signer 结构被削弱。
2. 如果 N1 后 `nn_same_gloss_ratio` 上升，说明 gloss 局部邻近结构改善。
3. 如果 N1 后 signer silhouette 减弱，同时 gloss silhouette 改善，说明 normalization 有效。
4. 如果 N1 后 signer 仍然明显，说明还有其他 geometry / style / missingness 因素需要继续处理。

---

## 18. 验收标准

任务完成后必须满足：

1. 所有 S2a 样本均被处理或明确标记失败原因。
2. 所有 S2b 输出序列 shape 与 S2a 保持一致：

```text
[target_len, 124, 3]
```

3. 所有 S2b 输出序列不存在 NaN / Inf。
4. S2a 的 `valid_mask`、`observed_support_mask`、`gap_interpolated_mask` 被完整保留。
5. 每个样本新增 `shoulder_keep_mask`。
6. 每个样本在 `normalization_quality_report.csv` 中有记录。
7. 生成 N0 vs N1 的 PCA / t-SNE 可视化对比。
8. 生成 N0 vs N1 的定量指标对比。
9. 所有 `valid_mask == 0` 的输出坐标仍为 `[0, 0, 0]`。
10. 报告中必须明确说明：

```text
S2b 是在 S2a duration 统一后的 fixed-length sequence 上继续进行的 geometry normalization。
```

---

## 19. 阶段性报告写法

完成后在：

```text
./data/S2b_normalization/reports/S2b_normalization_report.md
```

写入以下结构：

```text
# S2b Geometry Normalization Report

## 1. 输入数据
说明本阶段输入来自 S2a processed selected_signs_T64。

## 2. 方法
说明 Robust Shoulder Anchor Normalization：
- 使用 left/right shoulder 计算 shoulder center 和 shoulder width；
- 使用 median + MAD 去除离群肩点帧；
- 使用剩余可靠帧估计 ref_center 和 ref_width；
- 将同一组 ref_center/ref_width 应用于整段序列所有帧。

## 3. 输出文件
列出 processed 数据、quality report、figures、metrics。

## 4. 质量统计
报告 anchor_valid、fallback_used、shoulder_outlier_ratio、ref_width 分布。

## 5. 可视化结果
对比 N0 和 N1 的 PCA / t-SNE by gloss / signer。

## 6. 定量结果
对比 signer_silhouette、gloss_silhouette、nn_same_gloss_ratio、nn_same_signer_ratio。

## 7. 阶段性结论
说明 geometry normalization 是否削弱 signer 结构，以及是否改善 gloss 邻近关系。

## 8. 后续任务
如果 signer 结构仍明显，建议进入 S2c missingness / mask analysis 或进一步 relative geometry feature 构造。
```

---

## 20. 推荐阶段性结论模板

```text
本阶段在 S2a duration 统一后的 fixed-length sequence 基础上，实现了 Robust Shoulder Anchor Normalization。该方法首先从每个样本中提取左右肩点，计算每帧 shoulder center 和 shoulder width，并使用 median + MAD 对 shoulder width、shoulder center 位置以及 shoulder center jump 进行离群检测。离群肩点帧仅不参与 normalization 参数估计，但仍保留在最终序列中。随后使用可靠肩点帧的 median shoulder center 和 median shoulder width 作为序列级 ref_center 与 ref_width，对整段序列的所有帧和所有点执行统一平移与尺度归一化。

该处理用于削弱人物在画面中的位置差异、相机远近差异和身体尺度差异。后续通过 PCA / t-SNE 可视化及 nn_same_gloss_ratio、nn_same_signer_ratio、gloss_silhouette、signer_silhouette 等指标，对比 S2a-only 与 S2b-normalized 数据，评估 geometry normalization 是否削弱 signer 结构并改善 gloss 局部邻近关系。
```
