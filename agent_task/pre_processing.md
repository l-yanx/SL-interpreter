# task_WLASL300_pre_processing.md

## 任务名称

对 WLASL300 的 MediaPipe Holistic 原始 landmarks 进行数据预处理。

## 任务目标

本任务接在 `MediaPipe_Holistic` 原始骨架点提取之后，输入为 MediaPipe 已保存的 raw landmarks：

```text
data_WLASL300/landmarks_raw/
```

输出为可供后续训练使用的预处理后 landmarks：

```text
data_WLASL300/pre_landmarks/
```

本任务需要实现一个独立的数据预处理程序，并放在项目根目录下：

```text
pre_processing/
```

不要把本任务程序写到 `MediaPipe_Holistic/`。`MediaPipe_Holistic/` 只负责从视频提取原始 MediaPipe landmarks。

---

## 输入数据

默认输入目录：

```text
data_WLASL300/landmarks_raw/
```

每个输入 `.npz` 来自 MediaPipe Holistic raw extraction，至少包含：

```text
sequence_raw          [L, 75, 3]
observed_mask_raw     [L, 75]
num_frames            int
video_path            str
```

可能额外包含：

```text
fps
width
height
pose_valid_ratio
left_hand_valid_ratio
right_hand_valid_ratio
either_hand_valid_ratio
```

原始 landmark 顺序固定为：

```text
0-32    pose 0-32
33-53   left_hand 0-20
54-74   right_hand 0-20
```

本阶段不读取视频文件，只读取 `landmarks_raw` 下的 `.npz`。

---

## 输出数据

默认输出目录：

```text
data_WLASL300/pre_landmarks/
```

每个输入 `.npz` 输出一个预处理后的 `.npz`，并保持与 `landmarks_raw/` 相同的相对路径结构。例如：

```text
data_WLASL300/landmarks_raw/train/book/001.npz
```

对应输出：

```text
data_WLASL300/pre_landmarks/train/book/001.npz
```

每个输出 `.npz` 至少包含：

```text
sequence                 [64, 75, 3]
valid_mask               [64, 75]
observed_support_mask    [64, 75]
gap_interpolated_mask    [64, 75]
shoulder_keep_mask       [64]
num_frames_raw           int
num_frames_after_trim    int
source_npz_path          str
video_path               str
```

建议额外保存：

```text
low_quality              bool
low_quality_reason       str or array
pose_valid_ratio         float
left_hand_valid_ratio    float
right_hand_valid_ratio   float
either_hand_valid_ratio  float
normalization_applied    bool
anchor_valid             bool
fallback_used            bool
ref_center_x             float
ref_center_y             float
ref_width                float
scale_factor             float
```

---

## 脚本位置要求

必须新增目录：

```text
pre_processing/
```

建议文件结构：

```text
pre_processing/
  preprocess_wlasl300_landmarks.py   # 主预处理程序
  run_preprocess_wlasl300.sh         # 启动脚本
  README.md                          # 记录输入、输出、运行方式
```

推荐命令行：

```bash
python pre_processing/preprocess_wlasl300_landmarks.py \
  --input-root data_WLASL300/landmarks_raw \
  --output-root data_WLASL300/pre_landmarks \
  --table-root data_WLASL300/tables
```

启动脚本至少需要封装上述默认命令：

```bash
bash pre_processing/run_preprocess_wlasl300.sh
```

可选参数：

```text
--overwrite          覆盖已有输出
--max-files N        只处理前 N 个 .npz，用于 debug
--target-len 64      输出固定帧数，默认 64
--num-workers N      如实现多进程，可指定 worker 数
```

默认行为：

```text
如果输出 .npz 已存在，则跳过该样本。
```

---

## 预处理流程要求

本任务需要把 `[L, 75, 3]` 的 raw landmarks 处理成固定长度 `[64, 75, 3]`。

### 1. 读取 raw landmarks

读取：

```text
sequence_raw       [L, 75, 3]
observed_mask_raw  [L, 75]
```

如果 `observed_mask_raw` 不存在，则用以下规则重建：

```text
observed_mask_raw[t, v] = isfinite(x) and isfinite(y) and isfinite(z)
```

不要在读取阶段把 NaN 填 0。

### 2. 有效比例统计

按 group 统计有效比例：

```text
pose_valid_ratio       = observed_mask_raw[:, 0:33].mean()
left_hand_valid_ratio  = observed_mask_raw[:, 33:54].mean()
right_hand_valid_ratio = observed_mask_raw[:, 54:75].mean()
either_hand_valid_ratio = max(left_hand_valid_ratio, right_hand_valid_ratio)
all_points_valid_ratio = observed_mask_raw.mean()
```

这些统计需要写入 quality report。

### 3. 空帧判断与首尾裁剪

每帧有效比例：

```text
frame_valid_ratio[t] = observed_mask_raw[t].mean()
```

空帧定义：

```text
frame_valid_ratio < 0.2
```

只裁掉开头和结尾连续空帧，不删除中间空帧。

如果所有帧都是空帧：

```text
输出全 0 sequence [64,75,3]
valid_mask 全 False
low_quality=True
low_quality_reason 包含 all_frames_empty
```

### 4. 短 NaN gap 插值

对每个 landmark、每个坐标维度独立插值。

规则：

```text
连续 NaN gap 长度 <= 5：线性插值
连续 NaN gap 长度 > 5：不插值
gap 左右两侧都必须有 finite 值才插值
```

生成：

```text
gap_interpolated_mask
```

插值后的点计入 valid：

```text
valid_mask = observed_support_mask | gap_interpolated_mask
```

注意：`gap_interpolated_mask` 只表示原始时间轴短 gap 补点，不表示后面的 64 帧重采样。

### 5. 低质量样本标记

如果插值后 hand 有效比例过低：

```text
either_hand_valid_ratio < 0.3
```

标记：

```text
low_quality=True
low_quality_reason 包含 hand_valid_ratio_below_threshold
```

不要删除该样本。

### 6. Motion energy 裁剪

motion energy 使用：

```text
pose + left_hand + right_hand
即全部 75 个点
```

计算相邻帧平均位移：

```text
energy[t] = mean_v sqrt(sum_c((seq[t+1,v,c] - seq[t,v,c])^2))
```

NaN 在计算中忽略；不可计算的 displacement 记为 0。

active motion 阈值：

```text
threshold = max(energy) * 0.15
```

裁剪规则：

```text
找到 energy > threshold 的首尾 active 区间
前后各保留 margin=3 帧
裁掉首尾低运动区域
```

如果无法找到 active 区间，则保留原序列。

### 7. 重采样到 64 帧

坐标：

```text
sequence -> [64, 75, 3]
```

使用线性插值。

mask：

```text
valid_mask
observed_support_mask
gap_interpolated_mask
```

同步重采样到：

```text
[64, 75]
```

mask 可使用线性插值后 `>= 0.5` 转 bool，或使用最近邻策略，但需要在 README 中说明。

### 8. NaN / Inf 最终处理

重采样后：

```text
任何 x/y/z 非 finite 的点 -> valid_mask=False
NaN / Inf 坐标 -> 0
valid_mask == False 的点 -> [0,0,0]
```

最终输出必须满足：

```text
sequence 不含 NaN
sequence 不含 Inf
valid_mask == False 的位置坐标为 [0,0,0]
```

### 9. Shoulder-anchor normalization

使用 MediaPipe pose 的左右肩：

```text
left_shoulder  = pose 11 -> V index 11
right_shoulder = pose 12 -> V index 12
```

每帧计算：

```text
shoulder_center = (left_shoulder_xy + right_shoulder_xy) / 2
shoulder_width = ||left_shoulder_xy - right_shoulder_xy||
```

有效 shoulder frame 条件：

```text
left_shoulder valid
right_shoulder valid
shoulder_width finite
shoulder_width > eps
```

用 median + MAD 过滤离群帧：

```text
shoulder width
shoulder center x
shoulder center y
shoulder center jump
```

默认：

```text
mad_threshold = 3.5
min_kept_frames = 3
eps = 1e-6
```

如果可靠 shoulder frames 少于 3，fallback 到所有 finite shoulder frames。

如果仍没有有效 shoulder frame：

```text
anchor_valid=False
normalization_applied=False
sequence 保持未归一化但已完成时间处理和 NaN 清理
```

如果 anchor 有效，使用序列级 median：

```text
ref_center = median(shoulder_center[keep_mask])
ref_width = median(shoulder_width[keep_mask])
```

归一化公式：

```text
x/y: (point_xy - ref_center) / ref_width
z:   point_z / ref_width
```

只对 `valid_mask == True` 的点执行归一化；invalid 点保持 `[0,0,0]`。

---

## 质量表与失败表

完成后必须生成：

```text
data_WLASL300/tables/preprocess_quality_report.csv
data_WLASL300/tables/preprocess_failed.csv
```

`preprocess_quality_report.csv` 至少包含：

```text
source_npz_path
output_path
video_path
num_frames_raw
num_frames_after_empty_trim
num_frames_after_motion_trim
target_len
pose_valid_ratio
left_hand_valid_ratio
right_hand_valid_ratio
either_hand_valid_ratio
all_points_valid_ratio
empty_frame_ratio_raw
empty_frame_ratio_after_resample
max_empty_run_raw
max_empty_run_after_resample
motion_energy_mean
motion_energy_max
motion_trim_start
motion_trim_end
anchor_valid
normalization_applied
fallback_used
shoulder_outlier_ratio
ref_center_x
ref_center_y
ref_width
scale_factor
has_nan_final
has_inf_final
low_quality
low_quality_reason
success
error_message
```

如果能从路径或 metadata 中解析，也需要加入：

```text
video_id
gloss
split
```

`preprocess_failed.csv` 至少包含：

```text
source_npz_path
error_type
error_message
```

单个样本失败不能中断整个批处理。

---

## 本任务禁止内容

本任务不要做：

```text
不要读取原始视频
不要重新运行 MediaPipe
不要训练模型
不要删除低质量样本
不要改变 train/val/test split
不要覆盖 data_WLASL300/landmarks_raw
不要把程序写入 MediaPipe_Holistic
```

---

## 验收标准

完成实现后至少需要验证：

```text
python pre_processing/preprocess_wlasl300_landmarks.py --max-files 5 --overwrite
bash pre_processing/run_preprocess_wlasl300.sh --max-files 5 --overwrite
```

并检查：

```text
data_WLASL300/pre_landmarks/ 下生成对应 .npz
输出 sequence shape == [64,75,3]
输出 valid_mask shape == [64,75]
sequence 无 NaN / Inf
valid_mask == False 的位置为 [0,0,0]
quality report 和 failed report 正常生成
```
