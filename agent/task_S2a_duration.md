# task_S2a_duration_v2：Duration / 时序统一与空帧处理任务

## 1. 任务背景

当前数据可视化显示，样本存在明显的 duration 差异：大多数样本集中在较短帧数范围内，但存在大量长尾样本，部分样本超过 200 帧甚至更长。同时，不同 signer 的 duration 分布存在差异，说明视频长度可能受到 signer 动作速度、视频裁剪方式、静止帧保留、关键点检测质量等非语义因素影响。

模型此前表现出更倾向于学习时序信息，而 geometry-only 或 geometry stream 表现较弱。结合 raw data 可视化结果，当前需要对时序维度进行统一处理，降低 duration、裁剪长度、前后静止帧、空帧和缺失模式对模型的干扰。

本任务目标是实现一套稳定、可复现的时序预处理流程，使每个样本在进入模型前具有统一的时间长度，并生成质量报告用于后续分析。

---

## 2. 任务目标

实现一个独立的时序统一预处理模块，完成以下功能：

1. 读取原始关键点序列。
2. 统计每个样本的原始帧数、有效帧比例、空帧比例、连续空帧长度等质量指标。
3. 对前后无效帧 / 静止帧进行裁剪。
4. 对中间短缺失片段进行插值补全。
5. 对连续缺失过长或手部有效率过低的样本标记为 low_quality。
6. 基于 motion energy 裁剪有效动作区间。
7. 将每个样本统一重采样到固定长度 `target_len`。
8. 重采样后再次检查空帧、NaN、Inf 和坐标范围。
9. 输出预处理后的序列文件和 quality report。

---

## 2.1 输入与输出目录

输入数据固定为：

```text
./data/selected-signs
```

输出工程目录和所有产物固定为：

```text
./data/S2a_duration
```

建议目录结构：

```text
S2a_duration/
  src/
  configs/
    S2a_duration.yaml
  logs/
  tables/
    quality_report.csv
    duration_stats.csv
    duration_by_gloss.csv
    duration_by_signer.csv
    duration_by_gloss_signer.csv
    long_sequence_samples.csv
  figures/
  reports/
    S2a_duration_report.md
  processed/
    selected_signs_T64/
      train.csv
      sequences/
```

要求：

- 任务说明文件仍保留在 `./agent`，不要移动。
- S2a 脚本、配置、日志、统计表、图像、报告和处理后的数据都必须写入 `./data/S2a_duration`。
- 不要修改 `./data/selected-signs` 原始输入数据。

---

## 2.2 Canonical 124 点顺序

`selected-signs` 的 parquet 字段为：

```text
frame
row_id
type
landmark_index
x
y
z
```

组装 `[T, V, C]` 时固定：

```text
V = 124
C = 3
```

`V` 的顺序必须固定为：

```text
left_hand:  landmark_index 0-20
right_hand: landmark_index 0-20
pose:       landmark_index 11,12,13,14,15,16
face:       selected face indices, sorted ascending
```

注意：

- `landmark_index` 是按 `type` 局部编号，不要把 hand / pose 转成 MediaPipe 全局编号。
- 读取或 pivot 时必须同时使用 `type + landmark_index` 定位点。
- `train.csv` 中的 `path` 结构需要在输出数据集中保持可追踪。

---

## 3. 推荐预处理流程

整体流程如下：

```text
raw sequence
    ↓
检查原始 NaN / Inf / 空帧情况
    ↓
计算每帧 valid_keypoint_ratio
    ↓
裁掉前后连续空帧
    ↓
中间短空洞插值补全
    ↓
统计 hand_valid_ratio / pose_valid_ratio / max_empty_run
    ↓
基于 hand / wrist / pose 关键点计算 motion energy
    ↓
裁剪动作有效区间
    ↓
重采样到固定 target_len
    ↓
重采样后再次检查空帧与异常值
    ↓
保存 processed sequence + valid_mask + quality_report
```

建议顺序：

```text
先处理 NaN / 空帧，再计算 motion energy。
```

原因是如果 NaN 未处理，motion energy 很容易为空或整段变为 NaN，导致动作区间裁剪失效。

---

## 4. 固定时序长度设置

初始建议：

```python
target_len = 64
```

后续可做 ablation：

```text
T = 32
T = 64
T = 96
```

比较不同固定长度下的验证集表现、过拟合程度和 embedding 分布。

不建议一开始使用过长序列，例如 128 或 160，因为当前数据存在 duration 长尾，过长的统一长度可能保留过多无效时序细节，使模型继续学习裁剪习惯和静止帧模式。

---

## 5. 空帧定义

不要仅用“整帧是否全 0”判断空帧，因为部分预处理可能已经把 NaN 填成 0。

推荐保留并使用 `valid_mask`。

对于每一帧，计算：

```text
valid_keypoint_ratio = 有效关键点数量 / 总关键点数量
hand_valid_keypoint_ratio = 有效手部关键点数量 / 42
pose_valid_keypoint_ratio = 有效 pose 关键点数量 / 6
face_valid_keypoint_ratio = 有效 face 关键点数量 / 76
```

若：

```text
valid_keypoint_ratio < empty_frame_threshold
```

则该帧视为 empty frame。

初始阈值建议：

```python
empty_frame_threshold = 0.2
```

即一帧中有效关键点比例低于 20% 时，该帧视为空帧或低质量帧。

注意：

- 由于 face 和 pose 通常更完整，双手缺失时 `valid_keypoint_ratio` 仍可能较高。
- 动作裁剪和手语质量判断必须同时参考 `hand_valid_keypoint_ratio`。
- 建议额外标记 `hand_empty_frame = hand_valid_keypoint_ratio < 0.2`。

---

## 6. 空帧处理规则

### 6.1 开头或结尾的连续空帧

对于序列开头或结尾的连续空帧，直接裁剪。

示例：

```text
NaN NaN NaN valid valid valid NaN NaN
```

处理为：

```text
valid valid valid
```

原因：开头或结尾的空帧通常不包含动作信息，强行插值会制造虚假的起止轨迹。

---

### 6.2 中间少量空帧

对于中间短空洞，使用时间线性插值补全。

示例：

```text
valid valid NaN valid valid
```

处理为：

```text
valid valid interpolated valid valid
```

初始允许插值的最大连续空帧长度：

```python
max_interp_gap = 5
```

即连续空帧不超过 5 帧时，可以插值补齐。

---

### 6.3 中间连续大量空帧

如果中间连续空帧长度超过阈值：

```python
max_empty_run > 5
```

不要直接强行插值制造长段假轨迹。该样本需要标记为：

```text
low_quality = True
```

可以保留样本用于后续对比实验，但必须在 quality report 中记录。

---

### 6.4 整段关键部位几乎缺失

对于手语识别，手部关键点是核心信息。如果某个样本手部有效率过低，需要标记低质量。

初始建议：

```python
min_hand_valid_ratio = 0.3
```

若：

```text
hand_valid_ratio < 0.3
```

则：

```text
low_quality = True
low_quality_reason += "hand_valid_ratio_below_threshold"
```

若：

```text
hand_valid_ratio < 0.1
```

则建议在主训练集中剔除，或单独作为 ablation 实验处理。

必须分别统计并输出：

```text
left_hand_valid_ratio
right_hand_valid_ratio
either_hand_valid_ratio
both_hands_valid_ratio
```

---

## 7. 重采样后空帧处理

重采样到固定 `target_len` 后，必须再次检查空帧。

### 7.1 少量空帧

如果重采样后只有少量孤立空帧，则再次使用时间线性插值补齐。

### 7.2 连续空帧

如果重采样后仍存在连续空帧，且超过 `max_interp_gap`，则标记：

```text
low_quality = True
low_quality_reason += "empty_frames_after_resample"
```

### 7.3 全空通道

如果某个关键点通道全空，不要把它当成真实 0 坐标。

推荐做法：

```text
坐标填 0
对应 valid_mask = 0
```

这样模型或后续分析可以知道该点是缺失值，而不是实际坐标为 0。

---

## 8. mask 输出要求

输出坐标序列时，必须同时保存 mask。

例如：

```text
sequence:          [T, V, C]
valid_mask:        [T, V]
observed_support_mask: [T, V]
gap_interpolated_mask: [T, V]
```

其中：

```text
observed_support_mask[t, v] = 1 表示该点在重采样后由原始 detector 的有效坐标支撑
gap_interpolated_mask[t, v] = 1 表示该点由短缺失段插值得来
valid_mask[t, v] = observed_support_mask[t, v] or gap_interpolated_mask[t, v]
```

如果某个点最终坐标被填 0，但没有原始有效检测或可靠插值：

```text
sequence[t, v, :] = 0
valid_mask[t, v] = 0
observed_support_mask[t, v] = 0
gap_interpolated_mask[t, v] = 0
```

如果后续模型支持，可以将 mask 作为额外通道输入：

```text
[x, y, z] → [x, y, z, valid]
```

但需要注意：mask 本身可能携带检测质量、signer 或视频条件差异，因此后续需要检查模型是否过度依赖缺失模式。

---

## 9. Motion Energy 计算

motion energy 用于定位有效动作区间，建议优先使用手腕、手部中心点、肘部等与手语动作相关的关键点。

注意：计算前应完成 NaN 插值或至少做 NaN-safe 计算。

参考实现：

```python
import numpy as np


def compute_motion_energy(seq, keypoint_indices=None):
    """
    seq: [L, V, C]
    keypoint_indices: 用于计算动作能量的关键点索引列表
    return: [L - 1]
    """
    x = np.asarray(seq, dtype=np.float32)

    if keypoint_indices is not None:
        x = x[:, keypoint_indices, :]

    diff = x[1:] - x[:-1]
    energy = np.nanmean(np.sqrt(np.nansum(diff ** 2, axis=-1)), axis=-1)
    energy = np.nan_to_num(energy, nan=0.0, posinf=0.0, neginf=0.0)

    return energy
```

动作区间裁剪：

```python

def trim_by_motion(seq, keypoint_indices=None, threshold_ratio=0.15, margin=3):
    """
    根据 motion energy 裁掉前后低运动区域。
    seq: [L, V, C]
    """
    L = seq.shape[0]

    if L <= 2:
        return seq, 0, L, np.zeros(max(L - 1, 0), dtype=np.float32)

    energy = compute_motion_energy(seq, keypoint_indices)

    if energy.max() <= 1e-8:
        return seq, 0, L, energy

    threshold = energy.max() * threshold_ratio
    active = np.where(energy > threshold)[0]

    if len(active) == 0:
        return seq, 0, L, energy

    start = max(0, active[0] - margin)
    end = min(L, active[-1] + 1 + margin)

    return seq[start:end], start, end, energy
```

初始参数建议：

```python
motion_threshold_ratio = 0.15
motion_margin = 3
```

---

## 10. 时间重采样

统一重采样到固定长度 `target_len`。

参考实现：

```python

def temporal_resample(seq, target_len=64):
    """
    seq: [L, D] 或 [L, V, C]
    return: [target_len, D] 或 [target_len, V, C]
    """
    seq = np.asarray(seq, dtype=np.float32)
    L = seq.shape[0]

    if L == target_len:
        return seq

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
            out[:, d] = y[valid][0]
        else:
            out[:, d] = np.interp(new_t, old_t[valid], y[valid])

    return out.reshape((target_len,) + seq.shape[1:])
```

最终输出前不得包含 NaN / Inf。如果仍存在 NaN：

```text
坐标填 0
valid_mask 对应位置置 0
quality_report 中记录
```

---

## 11. 推荐实现的主函数

```python

def preprocess_sequence_temporal(
    seq,
    target_len=64,
    keypoint_indices_for_motion=None,
    empty_frame_threshold=0.2,
    max_interp_gap=5,
    min_hand_valid_ratio=0.3,
):
    """
    输入：
        seq: [L, V, C] 原始关键点序列

    输出：
        processed_seq: [target_len, V, C]
        valid_mask: [target_len, V]
        quality_info: dict
    """
    pass
```

该函数至少需要返回以下质量信息：

```python
quality_info = {
    "num_frames_raw": int,
    "num_frames_after_empty_trim": int,
    "num_frames_after_motion_trim": int,
    "empty_frame_ratio_raw": float,
    "empty_frame_ratio_after_resample": float,
    "max_empty_run_raw": int,
    "max_empty_run_after_resample": int,
    "left_hand_valid_ratio": float,
    "right_hand_valid_ratio": float,
    "either_hand_valid_ratio": float,
    "both_hands_valid_ratio": float,
    "pose_valid_ratio": float,
    "has_nan_final": bool,
    "has_inf_final": bool,
    "low_quality": bool,
    "low_quality_reason": list,
}
```

`min_hand_valid_ratio` 默认基于：

```text
either_hand_valid_ratio
```

不要用双手同时有效作为唯一判断标准，否则会误伤大量单手动作或单手检测缺失样本。

---

## 12. Quality Report 输出要求

需要生成一个 CSV 或 parquet 格式的质量报告，至少包含以下字段：

```text
sequence_id
gloss
signer
file_path
num_frames_raw
num_frames_after_empty_trim
num_frames_after_motion_trim
target_len
empty_frame_ratio_raw
empty_frame_ratio_after_resample
max_empty_run_raw
max_empty_run_after_resample
left_hand_valid_ratio
right_hand_valid_ratio
either_hand_valid_ratio
both_hands_valid_ratio
pose_valid_ratio
face_valid_ratio
motion_energy_mean
motion_energy_max
motion_trim_start
motion_trim_end
coord_min
coord_max
has_nan_final
has_inf_final
low_quality
low_quality_reason
```

该报告用于后续分析：

1. PCA / t-SNE 长尾样本是否来自低质量样本。
2. hard pairs 是否与 low_quality 样本相关。
3. 不同 signer 的 hand_valid_ratio、duration、empty_frame_ratio 是否存在系统差异。
4. 模型错误样本是否集中在低质量样本中。

---

## 12.1 Processed 数据格式

处理后的样本建议保存为 `.npz`：

```text
./data/S2a_duration/processed/selected_signs_T64/sequences/<participant_id>/<sequence_id>.npz
```

每个 `.npz` 至少包含：

```text
sequence:          [target_len, 124, 3] float32
valid_mask:        [target_len, 124] uint8
observed_support_mask: [target_len, 124] uint8
gap_interpolated_mask: [target_len, 124] uint8
```

同时输出新的索引文件：

```text
./data/S2a_duration/processed/selected_signs_T64/train.csv
```

`train.csv` 至少包含：

```text
path
participant_id
sequence_id
sign
processed_path
low_quality
low_quality_reason
```

要求：

- `sequence` 最终不得包含 NaN / Inf。
- 缺失后填 0 的位置必须在 `valid_mask` 中标为 0。
- 原始输入文件不得被覆盖。

---

## 13. 训练阶段建议

在完成确定性时序统一后，可以在训练阶段加入轻量 temporal augmentation。

可选增强：

```text
1. random temporal crop
2. random temporal scaling
3. frame dropout
```

初始建议不要过强，避免破坏动作语义。

建议参数：

```python
temporal_crop_ratio_range = (0.85, 1.0)
frame_dropout_ratio = 0.05 ~ 0.10
```

注意：验证集和测试集不做随机增强，只使用确定性预处理。

---

## 14. 验收标准

任务完成后需要满足以下条件：

1. 所有输出样本具有统一长度：

```text
processed_seq.shape[0] == target_len
```

2. 最终输出坐标中不存在 NaN 或 Inf：

```text
has_nan_final == False
has_inf_final == False
```

3. 每个样本均有对应 quality report 记录。

4. low_quality 样本被明确标记，并记录原因。

5. 生成 duration 处理前后的对比图：

```text
raw num_frames distribution
processed target_len distribution
num_frames_after_motion_trim distribution
empty_frame_ratio distribution
hand_valid_ratio distribution
max_empty_run distribution
```

6. 重新绘制 PCA / t-SNE，并至少按以下变量上色：

```text
gloss
signer
num_frames_raw
num_frames_after_motion_trim
hand_valid_ratio
empty_frame_ratio
low_quality
```

7. 对比处理前后 PC1 / PC2 与非语义因素的相关性：

```text
corr(PC1, num_frames_raw)
corr(PC1, hand_valid_ratio)
corr(PC1, empty_frame_ratio)
corr(PC1, motion_energy_mean)
```

---

## 15. 阶段性结论写法

完成该任务后，可以在实验报告中使用如下结构总结：

```text
本阶段针对数据集中 duration 长尾、前后静止帧、空帧和关键点缺失问题，实现了时序统一预处理流程。该流程首先统计每帧有效关键点比例，裁剪前后连续空帧，对中间短缺失片段进行插值，并对连续缺失过长或手部有效率过低的样本标记 low_quality。随后基于 motion energy 裁剪有效动作区间，并将所有样本重采样到固定长度 target_len。处理后生成 quality report，用于追踪 duration、empty_frame_ratio、hand_valid_ratio 和 low_quality 状态。后续将基于处理后的数据重新绘制 PCA、t-SNE 和 hard pair 可视化，以评估 duration 与缺失模式等非语义因素是否被削弱。
```
