# task_S1_NANsupple.md

# S1 Supplement - Landmark Missing Value / NaN Handling Strategy

## Objective

在进行 S1 数据分布分析时，必须显式处理 landmark 检测缺失问题。

当前数据来自 MediaPipe / landmark detector，部分帧可能存在：

- 单手缺失
- 双手缺失
- 局部 landmark 缺失
- face / pose anchor 缺失
- tracking 跳变
- detector 短时失效

这些缺失不是普通数值噪声。

核心问题：

> "未检测到" 与 "动作静止/低运动" 在数值空间中可能被错误地映射为相近特征。

因此 S1 分析阶段必须：

- 显式保留 missing 信息
- 避免 NaN 被压缩成普通低值
- 避免 gloss overlap / signer clustering 被 detector artifact 污染
- 在所有报告中说明 missingness 对结论的影响

---

# Scope

本补充文件适用于：

```text
./data/selected-signs
```

所有 missingness 相关工程文件和输出都必须放到：

```text
./data/S1_data_analyse
```

每帧理论上应包含 124 个 landmark：

- left_hand: 21
- right_hand: 21
- pose shoulder/elbow/wrist: 6
- face lips/eyes/nose: 76

任意一帧如果不满足 124 个点，或存在非有限坐标，都必须进入 missingness 统计。

---

# Missing Types

需要区分两类缺失。

## Type A - Coordinate NaN

行存在，但坐标不是有限值：

```text
x/y/z = NaN or Inf
```

处理：

- 该 coordinate 记为 missing
- 该 landmark 的有效性由 x/y/z 是否全部有限决定
- 不允许直接 fill 0 后进入统计或距离计算

---

## Type B - Structural Missing Row

某帧缺少预期的：

```text
type + landmark_index
```

例如某一帧缺少 `left_hand` 的若干点，或整只手没有对应行。

处理：

- 先按 124 点 canonical schema reindex
- 缺失行补为 NaN
- 同时记录 structural_missing_flag

---

# Required Missingness Report

S1 分析前必须先输出：

```text
./data/S1_data_analyse/tables/missingness_report.csv
```

每个 sample 至少包含：

```text
path
participant_id
sequence_id
sign
num_frames
expected_points_per_frame
total_expected_values
finite_value_count
missing_value_count
missing_value_rate
valid_landmark_rate
full_missing_frame_count
max_consecutive_missing_frames
left_hand_missing_rate
right_hand_missing_rate
pose_missing_rate
face_missing_rate
structural_missing_row_count
coordinate_nan_count
quality_bucket
```

还需要输出聚合表：

```text
./data/S1_data_analyse/tables/missingness_by_gloss.csv
./data/S1_data_analyse/tables/missingness_by_signer.csv
```

---

# Quality Buckets

每个 sample 按 missing rate 分级：

```text
good:   missing_value_rate <= 0.05
usable: 0.05 < missing_value_rate <= 0.20
risky:  0.20 < missing_value_rate <= 0.50
bad:    missing_value_rate > 0.50
```

主分析默认使用：

```text
good + usable
```

`risky` 和 `bad` 样本：

- 不直接进入核心距离、聚类、overlap 结论
- 必须进入 missingness report
- 可单独可视化，检查是否集中在特定 gloss 或 signer

如果某个 gloss 或 signer 的 `risky/bad` 比例很高，最终报告必须单独说明。

---

# Safe Statistics Rule

当前错误写法：

```python
def _safe_stats(vals):
    finite = vals[np.isfinite(vals)]

    if len(finite) == 0:
        return [0.0, 0.0, 0.0, 0.0]

    return [
        finite.mean(),
        finite.std(),
        finite.min(),
        finite.max()
    ]
```

问题：

全 NaN 被编码为：

```text
[0, 0, 0, 0]
```

这会让缺失样本在 feature space 中靠近：

- 手静止
- motion 极小
- trajectory 很短
- low-energy sample

---

## Required Replacement

统计函数必须返回数值统计和 missing metadata：

```python
def safe_stats_with_missing(vals):
    vals = np.asarray(vals, dtype=float)
    finite_mask = np.isfinite(vals)
    finite = vals[finite_mask]

    valid_count = int(finite_mask.sum())
    total_count = int(vals.size)
    missing_count = total_count - valid_count
    valid_ratio = valid_count / total_count if total_count else 0.0
    missing_ratio = missing_count / total_count if total_count else 1.0
    all_missing = int(valid_count == 0)

    if valid_count == 0:
        return {
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "valid_count": valid_count,
            "missing_count": missing_count,
            "valid_ratio": valid_ratio,
            "missing_ratio": missing_ratio,
            "all_missing": all_missing,
        }

    return {
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "valid_count": valid_count,
        "missing_count": missing_count,
        "valid_ratio": valid_ratio,
        "missing_ratio": missing_ratio,
        "all_missing": all_missing,
    }
```

原则：

- 全 missing 的统计值保留为 NaN
- missing metadata 必须进入 feature table
- 不允许在 feature 构建阶段把 NaN 静默转成 0

---

# Feature Construction Rule

构建 raw feature 时，每个 feature group 都要同时输出：

- numeric statistics
- valid ratio
- missing ratio
- all missing flag

例如：

```text
left_hand_x_mean
left_hand_x_std
left_hand_x_valid_ratio
left_hand_x_missing_ratio
left_hand_x_all_missing
```

对以下 feature group 必须分别统计 missing：

- left_hand
- right_hand
- pose shoulder/elbow/wrist
- face lips
- face eyes
- face nose
- hand center trajectory
- wrist trajectory
- hand-to-face relationship
- velocity / acceleration
- motion energy

---

# Interpolation Rule

插值只允许用于可视化辅助或明确标记的 sensitivity analysis。

默认规则：

```text
consecutive missing <= 3 frames: optional linear interpolation
consecutive missing > 3 frames: keep missing
```

要求：

- 插值后的值不得覆盖原始数据
- 插值结果必须带 interpolated_flag
- 主统计表必须保留原始 missing rate
- 长缺失段不补

---

# Mask-aware Distance Rule

距离计算必须使用 mask-aware 逻辑。

两个 feature vector `a` 和 `b` 的距离只在双方共同有效维度上计算：

```text
valid_dims = finite(a) & finite(b)
```

如果：

```text
valid_dims_ratio < 0.70
```

则该 pair distance 记为 invalid，不进入核心距离统计。

禁止：

- NaN fill 0 后直接算 euclidean distance
- NaN fill 0 后直接算 cosine distance
- 把 missing sample 强行投进 PCA / UMAP / clustering 而不记录 valid ratio

允许：

- 使用 nan-aware statistics
- 使用共同有效维度距离
- 将 missingness features 作为单独维度分析
- 对 low-quality sample 单独画图，不混入主结论

---

# Visualization Rule

可视化必须让缺失显式可见。

## Skeleton / Landmark Animation

- 缺失点不画
- 缺失骨架边不连
- 整只手缺失时，用 timeline 标记
- 不允许把缺失点画到 `(0,0,0)`

## Trajectory Plot

- 短缺失段可用浅色虚线连接
- 长缺失段必须断开
- 缺失前后的点不能直接实线连接

## Motion Energy / Timeline

必须标记：

- full missing frame
- left hand missing
- right hand missing
- pose anchor missing
- face anchor missing

## Scatter / Clustering Plot

建议用以下方式显示质量：

- alpha 表示 missing rate
- marker size 表示 valid landmark rate
- 单独 subplot 展示 good / usable / risky / bad

---

# Normalization Anchor Rule

Motion normalization sensitivity 中的部分 normalization 依赖 anchor。

## Shoulder-centered / Shoulder-scale

依赖：

- left shoulder
- right shoulder

如果任一 shoulder anchor 缺失：

- 当前帧 normalization invalid
- 不允许 fallback 到 0
- sample-level feature 记录 anchor_missing_rate

## Wrist / Hand Relative

依赖：

- wrist
- hand center

如果 hand anchor 缺失：

- 对应 hand-relative feature invalid
- 不允许用另一只手替代

## Face-relative Motion

依赖：

- nose
- mouth
- eyes

如果 face anchor 缺失：

- hand-to-face feature invalid
- 记录 face_anchor_missing_rate

---

# Required Final Report Notes

S1 final report 必须包含 missingness 章节：

```text
## Missingness and Data Quality
```

至少回答：

- 总体 missing rate 是多少
- 哪些 gloss 缺失最严重
- 哪些 signer 缺失最严重
- 缺失是否集中在 left_hand / right_hand / pose / face
- risky/bad 样本占比多少
- 核心结论是否在排除 risky/bad 后仍然成立
- normalization 结论是否受 anchor missing 影响

---

# Key Principle

一句话总结：

```text
分析阶段：
保留 missing 事实。

统计阶段：
NaN 不等于 0。

距离计算阶段：
使用 mask。

可视化阶段：
显式显示缺失。

训练阶段：
再决定是否插值或修复。
```
